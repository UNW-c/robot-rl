#ifndef ENCODER_MODULE_H
#define ENCODER_MODULE_H

#include <stdint.h>
#include "bsp_encoder.h"

#define ENCODER_MODULE_MX_CNT ENCODER_DEVICE_CNT /* 与片上TIM编码器路数对齐(4路) */

/* 编码器物理量测量结果 */
typedef struct
{
    int64_t total_ticks;     /* [ticks] 累计有符号脉冲数(64位无溢出) */
    float total_angle_deg;   /* [deg]   累计输出轴角度 */
    float total_angle_rad;   /* [rad]   累计输出轴弧度 */
    int32_t total_round;     /* [rev]   累计整圈数 */

    float speed_rpm;         /* [RPM]   滤波后输出轴转速 */
    float speed_dps;         /* [deg/s] 滤波后输出轴角速度 */
    float speed_rad_s;       /* [rad/s] 滤波后输出轴角速度 */
    float raw_speed_rpm;     /* [RPM]   最近一次窗口未滤波转速 */
    uint8_t speed_updated;   /* 1: 本周期触发了速度窗口更新, 0: 保持上次滤波值 */
} Encoder_Measure_s;

/* 编码器模块初始化配置 */
typedef struct
{
    Encoder_Init_Config_s bsp_config; /* 底层TIM编码器配置 */
    float counts_per_rev;             /* [ticks/rev] 输出轴每转脉冲数 = PPR * 倍频 * 减速比 */
    uint8_t reverse_flag;             /* 0: 正常方向, 1: 反转方向 */
    float speed_window_s;             /* [s] 测速时间窗口(<=0时默认0.01s,即10ms) */
    float speed_lpf_rc_s;             /* [s] 速度一阶低通滤波时间常数RC(0表示不滤波) */
    float speed_deadband_rpm;         /* [RPM] 速度死区阈值(<=0表示无死区) */
    float max_ticks_per_s;            /* [ticks/s] 单周期异常脉冲限幅基准(<=0表示关闭限幅) */
} Encoder_Module_Init_Config_s;

/* 编码器模块实例 */
typedef struct
{
    EncoderInstance *bsp_encoder;
    Encoder_Measure_s measure;

    float counts_per_rev;
    uint8_t reverse_flag;
    float speed_window_s;
    float speed_lpf_rc_s;
    float speed_deadband_rpm;
    float max_ticks_per_s;

    uint32_t last_dwt_cnt;
    uint8_t first_update_done;
    int32_t window_ticks;
    float window_elapsed_s;
} EncoderModuleInstance;

/**
 * @brief 注册一个编码器模块实例(自动注册并启动底层bsp_encoder)
 */
EncoderModuleInstance *EncoderModuleRegister(Encoder_Module_Init_Config_s *config);

/**
 * @brief 更新单个编码器实例的位置与速度解算
 */
void EncoderModuleUpdate(EncoderModuleInstance *ins);

/**
 * @brief 更新全部已注册编码器实例
 */
void EncoderModuleUpdateAll(void);

/**
 * @brief 将编码器硬件计数与累计角度/速度状态归零
 */
void EncoderModuleReset(EncoderModuleInstance *ins);

#endif /* ENCODER_MODULE_H */
