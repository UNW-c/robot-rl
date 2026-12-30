#ifndef MG310_MOTOR_H
#define MG310_MOTOR_H

#include <stdint.h>
#include "pca9685.h"
#include "encoder.h"
#include "motor_def.h"
#include "controller.h"

/* 驱动芯片类型选择 */
#define MG310_DRIVER_DRV8701   0U /* 本板两路桥臂输入: 双低停止/单路PWM+另一路低, 见 ApplyMG310Output */
#define MG310_DRIVER_TB6612    1U /* TB6612:   IN1/IN2(方向) + PWM */

#define MG310_MOTOR_CNT        4U
#define MG310_PWM_DUTY_MAX     PCA9685_PWM_FULL_SCALE /* 12位PCA9685满量程: 4096 */

/* 霍尔版：项目参考规格 13 PPR，TIM TI12 四倍频，厂家标注实际减速比 20.409:1。 */
#define MG310_HALL_PPR             13.0f
#define MG310_QUADRATURE_FACTOR    4.0f
#define MG310_GEAR_RATIO           20.409f
#define MG310_DEFAULT_CNT_PER_REV  (MG310_HALL_PPR * MG310_QUADRATURE_FACTOR * MG310_GEAR_RATIO)

/* MG310 反馈测量量(由modules/encoder更新,统一国际单位制弧度) */
typedef struct
{
    float speed_rad_s;      /* [rad/s] 滤波后输出轴角速度 */
    float total_angle;      /* [rad]   累计输出轴角度 */
    int32_t total_round;    /* [rev]   累计圈数 */
    uint8_t speed_updated;  /* 1: 本周期完成了一次窗口测速更新 */
} MG310_Motor_Measure_s;

/* MG310 电机实例(PWM / PH / IN1 / IN2 全部由PCA9685通道输出) */
typedef struct
{
    MG310_Motor_Measure_s measure;
    Motor_Control_Setting_s motor_settings;
    Motor_Controller_s motor_controller;

    PCA9685Instance *pca9685; /* 绑定的PCA9685设备(MG310组共用一片) */
    uint8_t pwm_ch;           /* 速度PWM通道(DRV8701:EN / TB6612:PWMA) */
    uint8_t ph_ch;            /* DRV8701: PH方向通道(TB6612填PCA9685_CH_UNUSED) */
    uint8_t in1_ch;           /* TB6612: IN1通道(DRV8701填PCA9685_CH_UNUSED) */
    uint8_t in2_ch;           /* TB6612: IN2通道(DRV8701填PCA9685_CH_UNUSED) */

    EncoderModuleInstance *encoder; /* 可选片上编码器实例 */

    Motor_Type_e motor_type;
    Motor_Working_Type_e stop_flag;

    uint8_t driver_type;      /* MG310_DRIVER_DRV8701 或 MG310_DRIVER_TB6612 */
    uint8_t ph_reverse;       /* 1: 反转PH极性或交换IN1/IN2 */

    float target_vel_ff;       /* [rad/s] 外部目标角速度前馈(由目标角帧差分得到) */
    float pos_vel_ff_gain;     /* 位置环速度前馈增益 */
    float speed_ff_gain;       /* [duty/(rad/s)] 速度环目标速度前馈斜率 */
    float fric_kinetic;        /* [duty] 动摩擦前馈 */
    float fric_static;         /* [duty] 静摩擦前馈 */
    float fric_break_speed;    /* [rad/s] Stribeck 过渡速度宽度 */
    float applied_pwm;         /* [-4096, 4096] 实际输出带符号控制量 */
} MG310MotorInstance;

/* MG310 电机初始化配置 */
typedef struct
{
    Motor_Controller_Init_s controller_param_init_config;
    Motor_Control_Setting_s controller_setting_init_config;
    Motor_Type_e motor_type;

    PCA9685Instance *pca9685;
    uint8_t driver_type;
    uint8_t pwm_ch;
    uint8_t ph_ch;
    uint8_t in1_ch;
    uint8_t in2_ch;
    uint8_t ph_reverse;

    float pos_vel_ff_gain;     /* 位置环速度前馈增益 */
    float speed_ff_gain;       /* [duty/(rad/s)] 速度前馈斜率 */
    float fric_kinetic;        /* [duty] 动摩擦前馈 */
    float fric_static;         /* [duty] 静摩擦前馈 */
    float fric_break_speed;    /* [rad/s] Stribeck 过渡速度宽度 */

    uint8_t use_encoder;                         /* 1: 注册片上编码器, 0: 不使用片上编码器 */
    Encoder_Module_Init_Config_s encoder_config; /* use_encoder=1时生效 */
} MG310_Motor_Init_Config_s;

/**
 * @brief 注册并初始化一个MG310电机实例
 */
MG310MotorInstance *MG310MotorInit(MG310_Motor_Init_Config_s *config);

/**
 * @brief 设定电机闭环参考值(或MOTOR_OPENLOOP模式下的直接PWM指令[-4096, 4096])
 */
void MG310MotorSetRef(MG310MotorInstance *motor, float ref);

/**
 * @brief 设定目标角速度前馈 [rad/s], 用于位置环速度前馈
 */
void MG310MotorSetVelFF(MG310MotorInstance *motor, float vel_ff);

/**
 * @brief 解码全部已注册MG310电机的编码器反馈
 */
void MG310MotorDecodeAll(void);

/**
 * @brief 执行全部MG310电机的串级PID计算并通过PCA9685批量刷新输出
 */
void MG310MotorControl(void);

/**
 * @brief 停止电机(立即清零PWM与方向引脚并刷新PCA9685)
 */
void MG310MotorStop(MG310MotorInstance *motor);

/**
 * @brief 使能电机(恢复响应参考值)
 */
void MG310MotorEnable(MG310MotorInstance *motor);

#endif /* MG310_MOTOR_H */
