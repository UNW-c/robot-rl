#ifndef MG310_MOTOR_H
#define MG310_MOTOR_H

#include <stdint.h>
#include "pca9685.h"
#include "encoder.h"
#include "motor_def.h"
#include "controller.h"

/* 驱动芯片类型选择 */
#define MG310_DRIVER_DRV8701   0U /* DRV8701E: PH(方向) + EN(PWM) */
#define MG310_DRIVER_TB6612    1U /* TB6612:   IN1/IN2(方向) + PWM */

#define MG310_MOTOR_CNT        4U
#define MG310_PWM_DUTY_MAX     PCA9685_PWM_FULL_SCALE /* 12位PCA9685满量程: 4096 */

/* 默认参考常量: 13线 * 4倍频 * 20减速比 = 1040 ticks/输出轴圈(按实车编码器配置覆盖) */
#define MG310_DEFAULT_CNT_PER_REV 1040.0f
#define MG310_FF_RPM_FULL_SCALE   400.0f /* [RPM] 库仑摩擦前馈换算满量程转速基准 */

/* MG310 反馈测量量(由modules/encoder更新) */
typedef struct
{
    float speed_rpm;        /* [RPM]   滤波后转速 */
    float speed_aps;        /* [RPM]   兼容原命名(与speed_rpm同值) */
    float speed_rad_s;      /* [rad/s] 角速度 */
    float total_angle;      /* [deg]   累计输出轴角度 */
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

    float feedforward_rpm;         /* [RPM] 库仑摩擦补偿等效转速 */
    float feedforward_trigger_rpm; /* [RPM] 前馈触发阈值 */
    float applied_pwm;             /* [-4096, 4096] 实际输出带符号控制量 */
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
