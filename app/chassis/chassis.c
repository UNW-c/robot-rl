#include "chassis.h"
#include <string.h>
#include "i2c.h"
#include "tim.h"
#include "robot_def.h"
#include "message_center.h"
#include "pca9685.h"
#include "bsp_log.h"

#if defined(ROBOT_BOARD_MASTER)
#include "bm50_motor.h"
#elif defined(ROBOT_BOARD_SLAVE)
#include "mg310_motor.h"
#endif

static Publisher_t *chassis_pub = NULL;
static Subscriber_t *chassis_sub = NULL;
static Chassis_Ctrl_Cmd_s chassis_cmd_recv;
static Chassis_Upload_Data_s chassis_feedback_data;

static PCA9685Instance *board_pca9685 = NULL;

#if defined(ROBOT_BOARD_MASTER)
static BM50MotorInstance *bm50_motors[ROBOT_LOCAL_MOTOR_CNT] = {NULL};
#elif defined(ROBOT_BOARD_SLAVE)
static MG310MotorInstance *mg310_motors[ROBOT_LOCAL_MOTOR_CNT] = {NULL};
#endif

/* 4路硬件编码器定时器映射表(TIM1~TIM4与本板4路电机一一对应) */
static TIM_HandleTypeDef *const local_encoder_tims[ROBOT_LOCAL_MOTOR_CNT] = {
    &htim1,
    &htim2,
    &htim3,
    &htim4,
};

#if defined(ROBOT_BOARD_MASTER)
/* 主机板 PCA9685 通道分配表(4x BM50, 每路占用 PWM/DIR/BRAKE 共 12 通道, 待按PCB核对) */
typedef struct
{
    uint8_t pwm_ch;
    uint8_t dir_ch;
    uint8_t brake_ch;
} BM50_Channel_Map_s;

static const BM50_Channel_Map_s bm50_ch_map[ROBOT_LOCAL_MOTOR_CNT] = {
    {.pwm_ch = 0U, .dir_ch = 1U,  .brake_ch = 2U},
    {.pwm_ch = 3U, .dir_ch = 4U,  .brake_ch = 5U},
    {.pwm_ch = 6U, .dir_ch = 7U,  .brake_ch = 8U},
    {.pwm_ch = 9U, .dir_ch = 10U, .brake_ch = 11U},
};
#elif defined(ROBOT_BOARD_SLAVE)
/* 从机板 PCA9685 通道分配表(4x MG310 DRV8701E模式, 每路占用 PWM/PH 共 8 通道, 待按PCB核对) */
typedef struct
{
    uint8_t pwm_ch;
    uint8_t ph_ch;
} MG310_Channel_Map_s;

static const MG310_Channel_Map_s mg310_ch_map[ROBOT_LOCAL_MOTOR_CNT] = {
    {.pwm_ch = 0U, .ph_ch = 1U},
    {.pwm_ch = 2U, .ph_ch = 3U},
    {.pwm_ch = 4U, .ph_ch = 5U},
    {.pwm_ch = 6U, .ph_ch = 7U},
};
#endif

void ChassisInit(void)
{
    memset(&chassis_cmd_recv, 0, sizeof(chassis_cmd_recv));
    memset(&chassis_feedback_data, 0, sizeof(chassis_feedback_data));
    chassis_cmd_recv.mode = CHASSIS_STOP;

    chassis_sub = SubRegister(TOPIC_CHASSIS_CMD, sizeof(Chassis_Ctrl_Cmd_s));
    chassis_pub = PubRegister(TOPIC_CHASSIS_FEED, sizeof(Chassis_Upload_Data_s));

    PCA9685_Init_Config_s pca_cfg = {
        .iic_config = {
            .handle = &hi2c1,
            .dev_address = ROBOT_PCA9685_I2C_ADDR_7BIT,
            .work_mode = IIC_BLOCK_MODE,
        },
#if defined(ROBOT_BOARD_MASTER)
        .pwm_freq_hz = ROBOT_BM50_PWM_FREQ_HZ,
#else
        .pwm_freq_hz = ROBOT_MG310_PWM_FREQ_HZ,
#endif
        .osc_clock_hz = PCA9685_INTERNAL_OSC_HZ,
        .use_ext_clk = 0U,
        .open_drain = 0U,
    };
    board_pca9685 = PCA9685Register(&pca_cfg);
    if (board_pca9685 == NULL)
    {
        LOGERROR("[chassis] PCA9685Register failed");
        return;
    }

    for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
    {
#if defined(ROBOT_BOARD_MASTER)
        BM50_Motor_Init_Config_s motor_cfg = {
            .controller_param_init_config = {
                .angle_PID = {
                    .Kp = ROBOT_BM50_ANGLE_KP,
                    .Ki = ROBOT_BM50_ANGLE_KI,
                    .Kd = ROBOT_BM50_ANGLE_KD,
                    .MaxOut = ROBOT_BM50_ANGLE_MAX_OUT,
                    .DeadBand = 0.0f,
                    .Improve = PID_Derivative_On_Measurement,
                },
                .speed_PID = {
                    .Kp = ROBOT_BM50_SPEED_KP,
                    .Ki = ROBOT_BM50_SPEED_KI,
                    .Kd = ROBOT_BM50_SPEED_KD,
                    .MaxOut = ROBOT_BM50_SPEED_MAX_OUT,
                    .DeadBand = 0.0f,
                    .Improve = (PID_Improvement_e)(PID_Integral_Limit | PID_Trapezoid_Intergral),
                    .IntegralLimit = ROBOT_BM50_SPEED_INT_LIMIT,
                },
            },
            .controller_setting_init_config = {
                .outer_loop_type = ANGLE_LOOP,
                .close_loop_type = ANGLE_AND_SPEED_LOOP,
                .motor_reverse_flag = MOTOR_DIRECTION_NORMAL,
                .feedback_reverse_flag = FEEDBACK_DIRECTION_NORMAL,
                .angle_feedback_source = MOTOR_FEED,
                .speed_feedback_source = MOTOR_FEED,
                .feedforward_flag = FEEDFORWARD_NONE,
            },
            .motor_type = BM50,
            .pca9685 = board_pca9685,
            .pwm_ch = bm50_ch_map[i].pwm_ch,
            .dir_ch = bm50_ch_map[i].dir_ch,
            .brake_ch = bm50_ch_map[i].brake_ch,
            .use_encoder = 1U,
            .encoder_config = {
                .bsp_config = {
                    .htim = local_encoder_tims[i],
                },
                .counts_per_rev = ROBOT_BM50_COUNTS_PER_REV,
                .reverse_flag = 0U,
                .speed_window_s = ROBOT_ENCODER_SPEED_WINDOW_S,
                .speed_lpf_rc_s = ROBOT_ENCODER_LPF_RC_S,
                .speed_deadband_rad_s = ROBOT_ENCODER_DEADBAND_RAD_S,
                .max_ticks_per_s = ROBOT_BM50_MAX_TICKS_PER_S,
            },
        };
        bm50_motors[i] = BM50MotorInit(&motor_cfg);
        if (bm50_motors[i] != NULL)
        {
            BM50MotorStop(bm50_motors[i]);
        }
        else
        {
            LOGERROR("[chassis] BM50[%u] init failed", (unsigned)i);
        }
#elif defined(ROBOT_BOARD_SLAVE)
        MG310_Motor_Init_Config_s motor_cfg = {
            .controller_param_init_config = {
                .angle_PID = {
                    .Kp = ROBOT_MG310_ANGLE_KP,
                    .Ki = ROBOT_MG310_ANGLE_KI,
                    .Kd = ROBOT_MG310_ANGLE_KD,
                    .MaxOut = ROBOT_MG310_ANGLE_MAX_OUT,
                    .DeadBand = 0.0f,
                    .Improve = PID_Derivative_On_Measurement,
                },
                .speed_PID = {
                    .Kp = ROBOT_MG310_SPEED_KP,
                    .Ki = ROBOT_MG310_SPEED_KI,
                    .Kd = ROBOT_MG310_SPEED_KD,
                    .MaxOut = ROBOT_MG310_SPEED_MAX_OUT,
                    .DeadBand = 0.0f,
                    .Improve = (PID_Improvement_e)(PID_Integral_Limit | PID_Trapezoid_Intergral),
                    .IntegralLimit = ROBOT_MG310_SPEED_INT_LIMIT,
                },
            },
            .controller_setting_init_config = {
                .outer_loop_type = ANGLE_LOOP,
                .close_loop_type = ANGLE_AND_SPEED_LOOP,
                .motor_reverse_flag = MOTOR_DIRECTION_NORMAL,
                .feedback_reverse_flag = FEEDBACK_DIRECTION_NORMAL,
                .angle_feedback_source = MOTOR_FEED,
                .speed_feedback_source = MOTOR_FEED,
                .feedforward_flag = FEEDFORWARD_NONE,
            },
            .motor_type = MG310,
            .pca9685 = board_pca9685,
            .driver_type = MG310_DRIVER_DRV8701,
            .pwm_ch = mg310_ch_map[i].pwm_ch,
            .ph_ch = mg310_ch_map[i].ph_ch,
            .in1_ch = PCA9685_CH_UNUSED,
            .in2_ch = PCA9685_CH_UNUSED,
            .ph_reverse = 0U,
            .use_encoder = 1U,
            .encoder_config = {
                .bsp_config = {
                    .htim = local_encoder_tims[i],
                },
                .counts_per_rev = ROBOT_MG310_COUNTS_PER_REV,
                .reverse_flag = 0U,
                .speed_window_s = ROBOT_ENCODER_SPEED_WINDOW_S,
                .speed_lpf_rc_s = ROBOT_ENCODER_LPF_RC_S,
                .speed_deadband_rad_s = ROBOT_ENCODER_DEADBAND_RAD_S,
                .max_ticks_per_s = ROBOT_MG310_MAX_TICKS_PER_S,
            },
        };
        mg310_motors[i] = MG310MotorInit(&motor_cfg);
        if (mg310_motors[i] != NULL)
        {
            MG310MotorStop(mg310_motors[i]);
        }
        else
        {
            LOGERROR("[chassis] MG310[%u] init failed", (unsigned)i);
        }
#endif
    }

#if defined(ROBOT_BOARD_MASTER)
    LOGINFO("[chassis] MASTER board init done (4x BM50)");
#else
    LOGINFO("[chassis] SLAVE board init done (4x MG310)");
#endif
}

void ChassisTask(void)
{
    (void)SubGetMessage(chassis_sub, &chassis_cmd_recv);

    for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
    {
#if defined(ROBOT_BOARD_MASTER)
        if (bm50_motors[i] == NULL)
        {
            chassis_feedback_data.motor_angle[i] = 0.0f;
            chassis_feedback_data.motor_speed[i] = 0.0f;
            continue;
        }

        if (chassis_cmd_recv.mode == CHASSIS_STOP)
        {
            if (bm50_motors[i]->stop_flag != MOTOR_STOP)
            {
                BM50MotorStop(bm50_motors[i]);
            }
        }
        else
        {
            if (bm50_motors[i]->stop_flag == MOTOR_STOP)
            {
                BM50MotorEnable(bm50_motors[i]);
            }
            BM50MotorSetRef(bm50_motors[i], chassis_cmd_recv.target_angle[i]);
        }

        chassis_feedback_data.motor_angle[i] = bm50_motors[i]->measure.total_angle;
        chassis_feedback_data.motor_speed[i] = bm50_motors[i]->measure.speed_rad_s;
#elif defined(ROBOT_BOARD_SLAVE)
        if (mg310_motors[i] == NULL)
        {
            chassis_feedback_data.motor_angle[i] = 0.0f;
            chassis_feedback_data.motor_speed[i] = 0.0f;
            continue;
        }

        if (chassis_cmd_recv.mode == CHASSIS_STOP)
        {
            if (mg310_motors[i]->stop_flag != MOTOR_STOP)
            {
                MG310MotorStop(mg310_motors[i]);
            }
        }
        else
        {
            if (mg310_motors[i]->stop_flag == MOTOR_STOP)
            {
                MG310MotorEnable(mg310_motors[i]);
            }
            MG310MotorSetRef(mg310_motors[i], chassis_cmd_recv.target_angle[i]);
        }

        chassis_feedback_data.motor_angle[i] = mg310_motors[i]->measure.total_angle;
        chassis_feedback_data.motor_speed[i] = mg310_motors[i]->measure.speed_rad_s;
#endif
    }

    (void)PubPushMessage(chassis_pub, &chassis_feedback_data);
}

void ChassisMotorControlTask(void)
{
#if defined(ROBOT_BOARD_MASTER)
    BM50MotorDecodeAll();
    BM50MotorControl();
#elif defined(ROBOT_BOARD_SLAVE)
    MG310MotorDecodeAll();
    MG310MotorControl();
#endif
}
