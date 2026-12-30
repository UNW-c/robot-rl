#include "robot_cmd.h"
#include <string.h>
#include "usart.h"
#include "can.h"
#include "robot_def.h"
#include "message_center.h"
#include "master_process.h"
#include "can_comm.h"
#include "bsp_log.h"
#include "bsp_dwt.h"

#define ROBOT_TARGET_VEL_MIN_DT_S     0.0005f /* [s] 过小时间间隔视为无效 */
#define ROBOT_TARGET_VEL_TIMEOUT_S    0.05f   /* [s] 指令帧超时后速度前馈清零 */

static Publisher_t *chassis_cmd_pub = NULL;
static Subscriber_t *chassis_feed_sub = NULL;

static Chassis_Ctrl_Cmd_s chassis_cmd_send;
static Chassis_Upload_Data_s chassis_feed_recv;

static Master_Recv_Data_t *master_recv_data = NULL;
static CANCommInstance *board_can_comm = NULL;

/* 目标角速度前馈: 仅在收到新指令帧时按实际帧间隔差分, 帧间保持 */
static float target_vel_ff[ROBOT_LOCAL_MOTOR_CNT];
static float prev_target_angle[ROBOT_LOCAL_MOTOR_CNT];
static uint32_t prev_target_us;
static uint8_t have_prev_target;

#if defined(ROBOT_BOARD_MASTER)
static const attitude_t *master_imu_data = NULL;
static Slave_CAN_Feedback_s slave_can_feedback;
#endif

#if defined(ROBOT_BOARD_MASTER)
void RobotCMDSetIMUDataPtr(const attitude_t *imu_data)
{
    master_imu_data = imu_data;
}
#endif

void RobotCMDInit(void)
{
    memset(&chassis_cmd_send, 0, sizeof(chassis_cmd_send));
    memset(&chassis_feed_recv, 0, sizeof(chassis_feed_recv));
    chassis_cmd_send.mode = CHASSIS_STOP;

    chassis_cmd_pub = PubRegister(TOPIC_CHASSIS_CMD, sizeof(Chassis_Ctrl_Cmd_s));
    chassis_feed_sub = SubRegister(TOPIC_CHASSIS_FEED, sizeof(Chassis_Upload_Data_s));

    /* 主从两块MCU同时监听上位机下发的8路目标角度帧(从机物理上仅接RX,不调用Send) */
    master_recv_data = MasterCommInit(&huart2, ROBOT_MASTER_UART_OFFLINE_CNT);
    if (master_recv_data == NULL)
    {
        LOGERROR("[cmd] MasterCommInit failed");
    }

#if defined(ROBOT_BOARD_MASTER)
    memset(&slave_can_feedback, 0, sizeof(slave_can_feedback));

    /* 主机侧仅接收从机通过CAN上报的4路电机角度 */
    CANComm_Init_Config_s can_comm_cfg = {
        .can_config = {
            .can_handle = &hcan,
            .tx_id = ROBOT_CAN_ID_MASTER_CTRL,
            .rx_id = ROBOT_CAN_ID_SLAVE_FEEDBACK,
        },
        .send_data_len = 0U,
        .recv_data_len = sizeof(Slave_CAN_Feedback_s),
        .daemon_count = ROBOT_SLAVE_CAN_OFFLINE_CNT,
    };
    board_can_comm = CANCommInit(&can_comm_cfg);
    if (board_can_comm == NULL)
    {
        LOGERROR("[cmd] MASTER CANCommInit failed");
    }
    LOGINFO("[cmd] MASTER cmd init done");
#elif defined(ROBOT_BOARD_SLAVE)
    /* 从机侧仅通过CAN向主机发送本板4路电机角度 */
    CANComm_Init_Config_s can_comm_cfg = {
        .can_config = {
            .can_handle = &hcan,
            .tx_id = ROBOT_CAN_ID_SLAVE_FEEDBACK,
            .rx_id = ROBOT_CAN_ID_MASTER_CTRL,
        },
        .send_data_len = sizeof(Slave_CAN_Feedback_s),
        .recv_data_len = 0U,
        .daemon_count = 0U,
    };
    board_can_comm = CANCommInit(&can_comm_cfg);
    if (board_can_comm == NULL)
    {
        LOGERROR("[cmd] SLAVE CANCommInit failed");
    }
    LOGINFO("[cmd] SLAVE cmd init done");
#endif
}

void RobotCMDTask(void)
{
    /* 1. 处理上位机下行8路目标角度, 按主/从板型偏移切片下发给本板chassis */
#if ROBOT_MASTER_DIAGNOSTIC || ROBOT_SLAVE_DIAGNOSTIC || ROBOT_ENCODER_DIAGNOSTIC || ROBOT_MG310_FIXED || ROBOT_MG310_TUNE
    chassis_cmd_send.mode = CHASSIS_STOP;
    have_prev_target = 0U;
    for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
    {
        target_vel_ff[i] = 0.0f;
        chassis_cmd_send.target_velocity[i] = 0.0f;
    }
#else
    if (master_recv_data != NULL && MasterCommIsOnline() && master_recv_data->rx_ok_cnt > 0U
#if defined(ROBOT_BOARD_MASTER)
        && master_imu_data != NULL
#endif
    )
    {
        const uint8_t fresh = master_recv_data->updated;
        const uint32_t now_us = (uint32_t)DWT_GetTimeline_us();
        float dt = 0.0f;
        if (have_prev_target)
            dt = (float)(now_us - prev_target_us) * 1e-6f;

        chassis_cmd_send.mode = CHASSIS_ENABLE;
        for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
        {
            const float target = master_recv_data->motor_target_pos[ROBOT_MOTOR_CMD_OFFSET + i];
            chassis_cmd_send.target_angle[i] = target;
            if (fresh)
            {
                float vel = 0.0f;
                if (have_prev_target && dt >= ROBOT_TARGET_VEL_MIN_DT_S && dt <= ROBOT_TARGET_VEL_TIMEOUT_S)
                {
                    vel = (target - prev_target_angle[i]) / dt;
                    if (vel > ROBOT_TARGET_VEL_LIMIT_RAD_S)
                        vel = ROBOT_TARGET_VEL_LIMIT_RAD_S;
                    else if (vel < -ROBOT_TARGET_VEL_LIMIT_RAD_S)
                        vel = -ROBOT_TARGET_VEL_LIMIT_RAD_S;
                }
                target_vel_ff[i] = vel;
                prev_target_angle[i] = target;
            }
            chassis_cmd_send.target_velocity[i] = target_vel_ff[i];
        }
        if (fresh)
        {
            prev_target_us = now_us;
            have_prev_target = 1U;
            master_recv_data->updated = 0U;
        }
        else if (have_prev_target && dt > ROBOT_TARGET_VEL_TIMEOUT_S)
        {
            /* 指令帧中断: 清零前馈, 避免保持旧速度指令 */
            have_prev_target = 0U;
            for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
            {
                target_vel_ff[i] = 0.0f;
                chassis_cmd_send.target_velocity[i] = 0.0f;
            }
        }
    }
    else
    {
        /* 上位机未上线或掉线时切入安全停机模式 */
        chassis_cmd_send.mode = CHASSIS_STOP;
        have_prev_target = 0U;
        for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
        {
            target_vel_ff[i] = 0.0f;
            chassis_cmd_send.target_velocity[i] = 0.0f;
        }
    }

#endif
    (void)PubPushMessage(chassis_cmd_pub, &chassis_cmd_send);

    /* 2. 拉取本板4路电机编码器反馈并执行板间CAN汇聚 / 上位机回传 */
    (void)SubGetMessage(chassis_feed_sub, &chassis_feed_recv);

#if defined(ROBOT_BOARD_MASTER)
    float merged_angles[ROBOT_TOTAL_MOTOR_CNT];

    /* 0..3: 主机4路BM50角度 */
    for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
    {
        merged_angles[i] = chassis_feed_recv.motor_angle[i];
    }

    /* 4..7: 从机4路MG310角度(经CAN接收) */
    if (board_can_comm != NULL && CANCommIsOnline(board_can_comm))
    {
        if (CANCommIsUpdated(board_can_comm))
        {
            Slave_CAN_Feedback_s *fb = (Slave_CAN_Feedback_s *)CANCommGet(board_can_comm);
            if (fb != NULL)
            {
                memcpy(&slave_can_feedback, fb, sizeof(Slave_CAN_Feedback_s));
            }
        }
        for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
        {
            merged_angles[ROBOT_LOCAL_MOTOR_CNT + i] = slave_can_feedback.motor_angle[i];
        }
    }
    else
    {
        /* 从机离线时清零其角度反馈, 避免上位机使用陈旧数据 */
        for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
        {
            merged_angles[ROBOT_LOCAL_MOTOR_CNT + i] = 0.0f;
        }
    }

    MasterCommSetMotorAngles(merged_angles);

    float imu_angle[3] = {0.0f, 0.0f, 0.0f};
    float imu_gyro[3] = {0.0f, 0.0f, 0.0f};
    if (master_imu_data != NULL)
    {
        imu_angle[0] = master_imu_data->Roll;
        imu_angle[1] = master_imu_data->Pitch;
        imu_angle[2] = master_imu_data->Yaw;

        imu_gyro[0] = master_imu_data->Gyro[0];
        imu_gyro[1] = master_imu_data->Gyro[1];
        imu_gyro[2] = master_imu_data->Gyro[2];
    }
    MasterCommSetIMUData(imu_angle, imu_gyro);
    (void)MasterCommSend();

#elif defined(ROBOT_BOARD_SLAVE)
    if (board_can_comm != NULL)
    {
        Slave_CAN_Feedback_s tx_fb;
        for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
        {
            tx_fb.motor_angle[i] = chassis_feed_recv.motor_angle[i];
        }
        (void)CANCommSend(board_can_comm, (const uint8_t *)&tx_fb);
    }
#endif
}
