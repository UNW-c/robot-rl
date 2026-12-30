#ifndef ROBOT_DEF_H
#define ROBOT_DEF_H

#include <stdint.h>
#include "main.h"
#include "master_process.h"

/* ============================================================================
 * 开发板角色选择(可通过 CMake -DROBOT_BOARD=MASTER/SLAVE 传入, 只能二选一)
 *   - ROBOT_BOARD_MASTER: 主机MCU, 控制4个BM50 + BMI088 + 汇总从机CAN角度上报上位机
 *   - ROBOT_BOARD_SLAVE:  从机MCU, 控制4个MG310 + 通过CAN向主机上报4路电机角度
 * ============================================================================ */
#if !defined(ROBOT_BOARD_MASTER) && !defined(ROBOT_BOARD_SLAVE)
#define ROBOT_BOARD_SLAVE
#endif

#if defined(ROBOT_BOARD_MASTER) && defined(ROBOT_BOARD_SLAVE)
#error "Conflict board definition! Define only ROBOT_BOARD_MASTER or ROBOT_BOARD_SLAVE."
#endif

/* ============================================================================
 * 电机数量与上位机8路指令索引映射
 *   motor_target_pos[0..3] / motor_angle[0..3] -> 主机 4x BM50
 *   motor_target_pos[4..7] / motor_angle[4..7] -> 从机 4x MG310
 * ============================================================================ */
#define ROBOT_LOCAL_MOTOR_CNT       4U
#define ROBOT_TOTAL_MOTOR_CNT       MASTER_MOTOR_CNT /* 8U */

#if defined(ROBOT_BOARD_MASTER)
#define ROBOT_MOTOR_CMD_OFFSET      0U
#else
#define ROBOT_MOTOR_CMD_OFFSET      4U
#endif

/* ============================================================================
 * FreeRTOS 任务周期与栈空间配置(STM32F103C8Tx, 20 KB RAM, Heap = 6144 B)
 * ============================================================================ */
#define ROBOT_MOTOR_TASK_PERIOD_MS  5U   /* [ms] 200 Hz 编码器解码 + 串级PID + PCA9685刷新 */
#define ROBOT_CORE_TASK_PERIOD_MS   5U   /* [ms] 200 Hz 指令调度 + 主从CAN + 上位机回报 */
#if defined(ROBOT_BOARD_MASTER)
/* 正式主机走上位机控制逻辑。仅断开电机及动力电源后台架诊断才可置 1。 */
#define ROBOT_MASTER_DIAGNOSTIC 0
#if ROBOT_MASTER_DIAGNOSTIC
/* 诊断模式默认停止，可选 BENCH_PWM、BENCH_DIR_A 或 BENCH_DIR_B。 */
#define ROBOT_BENCH_START_MODE BENCH_OFF
#endif
#endif
#define ROBOT_DAEMON_TASK_PERIOD_MS 10U  /* [ms] 100 Hz 离线看门狗检测 */

#define ROBOT_INS_TASK_STACK_WORDS    320U /* 1280 B */
#define ROBOT_MOTOR_TASK_STACK_WORDS  256U /* 1024 B */
#define ROBOT_CORE_TASK_STACK_WORDS   256U /* 1024 B */
#define ROBOT_DAEMON_TASK_STACK_WORDS 128U /*  512 B */

/* 看门狗离线判定计数(基于 100 Hz DaemonTask 周期: 50 -> 500 ms) */
#define ROBOT_MASTER_UART_OFFLINE_CNT 50U /* [ticks @100Hz] 500 ms 上位机串口掉线阈值 */
#define ROBOT_SLAVE_CAN_OFFLINE_CNT   50U /* [ticks @100Hz] 500 ms 从机CAN掉线阈值 */

/* ============================================================================
 * 主从 CAN 通信标准帧 ID (bxCAN 1 Mbps)
 * ============================================================================ */
#define ROBOT_CAN_ID_SLAVE_FEEDBACK 0x301U /* 从机 -> 主机: 4路电机角度 */
#define ROBOT_CAN_ID_MASTER_CTRL    0x300U /* 主机 -> 从机: 预留控制ID */

/* ============================================================================
 * PCA9685 与电机通道映射(待按实板PCB接线核对)
 *   每板1片PCA9685挂在I2C1(400 kHz), 7位地址默认0x40
 *   - 主机 BM50: 每路占用 3 通道 (PWM, DIR, BRAKE)
 *   - 从机 MG310: 每路占用 2 通道(桥臂输入, 双低停止; 编码器正方向由 ph_ch 通道有效)
 * ============================================================================ */
#define ROBOT_PCA9685_I2C_ADDR_7BIT 0x40U    /* 7位地址(A0~A5全部接地), 来源: PCA9685手册 Section 7.1.1 */
#define ROBOT_BM50_PWM_FREQ_HZ      1000.0f  /* [Hz] BM50 PCA9685调速PWM频率(范围24~1526Hz, 待实测确认) */
#define ROBOT_MG310_PWM_FREQ_HZ     1000.0f  /* [Hz] MG310 PCA9685调速PWM频率(范围24~1526Hz, 待实测确认) */

/* ============================================================================
 * 编码器与串级PID参数(当前为初始保守值, 无实测依据, 待实板辨识标定)
 *   测量方案:
 *   1. 手动旋转输出轴一整圈, 通过调试器观察 total_ticks 标定 COUNTS_PER_REV
 *   2. 开环给定阶跃占空比测量稳态角速度, 辨识速度环 Kp/Ki
 *   3. 固定速度环后给小幅角度阶跃(0.5 rad), 整定位置环 Kp/Kd 保证无超调
 * ============================================================================ */
#define ROBOT_ENCODER_SPEED_WINDOW_S     0.01f   /* [s] 10 ms 窗口测速 */
#define ROBOT_ENCODER_LPF_RC_S           0.008f  /* [s] 速度一阶低通时间常数(fc ~= 20 Hz) */
#define ROBOT_ENCODER_DEADBAND_RAD_S     0.02f   /* [rad/s] 静止微抖死区 */

/* 主机 BM50 默认参数(待实测辨识确定) */
#define ROBOT_BM50_COUNTS_PER_REV        4096.0f  /* [ticks/rev] 输出轴每圈脉冲数, 待实测标定 */
#define ROBOT_BM50_MAX_TICKS_PER_S       200000.0f /* [ticks/s] 异常脉冲限幅基准 */
#define ROBOT_BM50_ANGLE_KP              6.0f     /* [(rad/s)/rad] 位置环Kp, 待实测辨识 */
#define ROBOT_BM50_ANGLE_KI              0.0f     /* [(rad/s)/(rad*s)] 位置环Ki */
#define ROBOT_BM50_ANGLE_KD              0.0f     /* [(rad/s)/(rad/s)] 位置环Kd */
#define ROBOT_BM50_ANGLE_MAX_OUT         15.0f    /* [rad/s] 位置环输出速度限幅 */
#define ROBOT_BM50_SPEED_KP              120.0f   /* [duty/(rad/s)] 速度环Kp, 待实测辨识 */
#define ROBOT_BM50_SPEED_KI              15.0f    /* [duty/rad] 速度环Ki, 待实测辨识 */
#define ROBOT_BM50_SPEED_KD              0.0f     /* [duty/(rad/s^2)] 速度环Kd */
#define ROBOT_BM50_SPEED_MAX_OUT         3600.0f  /* [duty] 12位PWM限幅(满量程4096) */
#define ROBOT_BM50_SPEED_INT_LIMIT       1500.0f  /* [duty] 速度环积分限幅 */

/* 从机 MG310 参数(2026-12-31 空载正弦辨识整定, 详见项目文档) */
#define ROBOT_MG310_MAX_TICKS_PER_S      100000.0f /* [ticks/s] 异常脉冲限幅基准 */
#define ROBOT_MG310_ANGLE_KP             28.0f    /* [(rad/s)/rad] 位置环Kp */
#define ROBOT_MG310_ANGLE_KI             0.0f     /* [(rad/s)/(rad*s)] 位置环Ki, 禁用 */
#define ROBOT_MG310_ANGLE_KD             0.0f     /* [(rad/s)/(rad/s)] 位置环Kd, 禁用 */
#define ROBOT_MG310_ANGLE_MAX_OUT        15.0f    /* [rad/s] 位置环输出速度限幅 */
#define ROBOT_MG310_ANGLE_DEADBAND       0.006f   /* [rad] 约1个编码器脉冲, 防静止积分爬升 */
#define ROBOT_MG310_SPEED_KP             250.0f   /* [duty/(rad/s)] 速度环Kp */
#define ROBOT_MG310_SPEED_KI             40.0f    /* [duty/rad] 速度环Ki, Ki/Kp=0.16 */
#define ROBOT_MG310_SPEED_KD             0.0f     /* [duty/(rad/s^2)] 速度环Kd, 禁用 */
#define ROBOT_MG310_SPEED_MAX_OUT        3200.0f  /* [duty] 12位PWM限幅(约78%满量程) */
#define ROBOT_MG310_SPEED_INT_LIMIT      320.0f   /* [duty] 速度环积分项输出限幅(=Ki*8) */
#define ROBOT_MG310_POS_VEL_FF           1.0f     /* 目标角速度前馈增益 */
#define ROBOT_MG310_SPEED_FF             20.0f    /* [duty/(rad/s)] 速度前馈斜率 */
#define ROBOT_MG310_FRIC_KINETIC         580.0f   /* [duty] 动摩擦前馈 */
#define ROBOT_MG310_FRIC_STATIC          750.0f   /* [duty] 静摩擦前馈(兼顾静止稳定) */
#define ROBOT_MG310_FRIC_BREAK_SPEED     0.6f     /* [rad/s] Stribeck过渡速度宽度 */
#define ROBOT_TARGET_VEL_LIMIT_RAD_S     15.0f    /* [rad/s] 目标角差分速度前馈限幅 */

/* ============================================================================
 * 应用层消息中心主题名称
 * ============================================================================ */
#define TOPIC_CHASSIS_CMD   "chassis_cmd"
#define TOPIC_CHASSIS_FEED  "chassis_feed"

/* ============================================================================
 * 应用层控制模式与数据结构定义
 * ============================================================================ */
typedef enum
{
    CHASSIS_STOP = 0,   /* 掉线或未就绪: 停止全部本地电机 */
    CHASSIS_ENABLE = 1, /* 正常闭环: 跟踪目标角度 */
} Chassis_Mode_e;

#pragma pack(1)
/* cmd -> chassis: 本板4个电机的目标角度与使能模式 */
typedef struct
{
    Chassis_Mode_e mode;
    float target_angle[ROBOT_LOCAL_MOTOR_CNT];    /* [rad]   本板4路目标角度 */
    float target_velocity[ROBOT_LOCAL_MOTOR_CNT]; /* [rad/s] 由目标角度帧差分得到的前馈速度 */
} Chassis_Ctrl_Cmd_s;

/* chassis -> cmd: 本板4个电机的编码器实时反馈 */
typedef struct
{
    float motor_angle[ROBOT_LOCAL_MOTOR_CNT]; /* [rad]   本板4路当前角度 */
    float motor_speed[ROBOT_LOCAL_MOTOR_CNT]; /* [rad/s] 本板4路当前角速度 */
} Chassis_Upload_Data_s;

/* 从机 -> 主机 CAN 反馈载荷(16字节, 经CANComm打包为20字节分3帧传输) */
typedef struct
{
    float motor_angle[ROBOT_LOCAL_MOTOR_CNT]; /* [rad] 从机4路电机当前角度(对应全局索引4..7) */
} Slave_CAN_Feedback_s;
#pragma pack()

#endif /* ROBOT_DEF_H */
