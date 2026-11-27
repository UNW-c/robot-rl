#ifndef BM50_MOTOR_H
#define BM50_MOTOR_H

#include <stdint.h>
#include "pca9685.h"
#include "encoder.h"
#include "motor_def.h"
#include "controller.h"

#define BM50_MOTOR_CNT       4U
#define BM50_PWM_DUTY_MAX    PCA9685_PWM_FULL_SCALE /* 12位PCA9685满量程: 4096 */

/* BM50 反馈测量量(由modules/encoder更新) */
typedef struct
{
    float speed_rpm;        /* [RPM]   滤波后转速 */
    float speed_aps;        /* [RPM]   兼容原命名(与speed_rpm同值) */
    float speed_rad_s;      /* [rad/s] 角速度 */
    float total_angle;      /* [deg]   累计输出轴角度 */
    int32_t total_round;    /* [rev]   累计圈数 */
    uint8_t speed_updated;  /* 1: 本周期完成了一次窗口测速更新 */
} BM50_Motor_Measure_s;

/* BM50 电机实例(PWM / DIR / BRAKE 全部由PCA9685通道输出) */
typedef struct
{
    BM50_Motor_Measure_s measure;
    Motor_Control_Setting_s motor_settings;
    Motor_Controller_s motor_controller;

    PCA9685Instance *pca9685; /* 绑定的PCA9685设备(BM50组共用一片) */
    uint8_t pwm_ch;           /* 速度PWM通道(0~15, BM50驱动板低电平有效) */
    uint8_t dir_ch;           /* 方向通道(0~15, H=正转, L=反转) */
    uint8_t brake_ch;         /* 刹车通道(0~15或PCA9685_CH_UNUSED, L=刹车, H=释放) */

    EncoderModuleInstance *encoder; /* 可选片上编码器实例(NULL表示未接片上编码器) */

    Motor_Type_e motor_type;
    Motor_Working_Type_e stop_flag;
    float applied_pwm;        /* [-4096, 4096] 实际输出带符号控制量 */
} BM50MotorInstance;

/* BM50 电机初始化配置 */
typedef struct
{
    Motor_Controller_Init_s controller_param_init_config;
    Motor_Control_Setting_s controller_setting_init_config;
    Motor_Type_e motor_type;

    PCA9685Instance *pca9685;
    uint8_t pwm_ch;
    uint8_t dir_ch;
    uint8_t brake_ch; /* 未使用时填 PCA9685_CH_UNUSED */

    uint8_t use_encoder;                          /* 1: 注册片上编码器, 0: 不使用片上编码器 */
    Encoder_Module_Init_Config_s encoder_config;  /* use_encoder=1时生效 */
} BM50_Motor_Init_Config_s;

/**
 * @brief 注册并初始化一个BM50电机实例
 */
BM50MotorInstance *BM50MotorInit(BM50_Motor_Init_Config_s *config);

/**
 * @brief 设定电机闭环参考值(或MOTOR_OPENLOOP模式下的直接PWM指令[-4096, 4096])
 */
void BM50MotorSetRef(BM50MotorInstance *motor, float ref);

/**
 * @brief 解码全部已注册BM50电机的编码器反馈
 */
void BM50MotorDecodeAll(void);

/**
 * @brief 执行全部BM50电机的串级PID计算并通过PCA9685批量刷新输出
 */
void BM50MotorControl(void);

/**
 * @brief 停止电机(刹车通道拉低并立即刷新PCA9685输出)
 */
void BM50MotorStop(BM50MotorInstance *motor);

/**
 * @brief 使能电机(释放刹车并恢复响应参考值)
 */
void BM50MotorEnable(BM50MotorInstance *motor);

#endif /* BM50_MOTOR_H */
