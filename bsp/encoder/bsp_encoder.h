#ifndef BSP_ENCODER_H
#define BSP_ENCODER_H

#include <stdint.h>
#include "tim.h"

#define ENCODER_DEVICE_CNT 4U /* 来源: robot_mcu/Core/Src/tim.c 中 TIM1~TIM4 共4路编码器 */

typedef struct
{
    TIM_HandleTypeDef *htim; /* 对应的HAL TIM句柄 */
    uint32_t channel;        /* 编码器通道,默认TIM_CHANNEL_ALL */
    uint16_t last_cnt;       /* 上次采样时的16位原始CNT值 */
    void *id;                /* 所属module实例指针 */
} EncoderInstance;

typedef struct
{
    TIM_HandleTypeDef *htim; /* 对应的HAL TIM句柄 */
    void *id;                /* 所属module实例指针 */
} Encoder_Init_Config_s;

/**
 * @brief 注册并启动一路片上定时器编码器
 *
 * @param config 初始化配置指针
 * @return EncoderInstance* 编码器实例指针
 */
EncoderInstance *EncoderRegister(Encoder_Init_Config_s *config);

/**
 * @brief 读取当前16位硬件计数器原始值(0~65535)
 *
 * @param _instance 编码器实例指针
 * @return uint16_t 当前CNT值
 */
uint16_t EncoderGetRawCount(EncoderInstance *_instance);
#if ROBOT_ENCODER_DIAGNOSTIC
void EncoderDiagnosticTick(void);
#endif

/**
 * @brief 读取自上次调用以来的有符号脉冲增量(单位: ticks)
 * @note  利用16位无符号差值转int16_t自动处理0~65535正反转回绕
 *        适用条件: 单次采样周期内绝对脉冲变化量 < 32768
 *
 * @param _instance 编码器实例指针
 * @return int16_t 有符号脉冲增量
 */
int16_t EncoderGetDeltaCount(EncoderInstance *_instance);

/**
 * @brief 将硬件计数器与内部记录同步清零
 *
 * @param _instance 编码器实例指针
 */
void EncoderReset(EncoderInstance *_instance);

/**
 * @brief 停止该路编码器硬件计数
 *
 * @param _instance 编码器实例指针
 */
void EncoderStop(EncoderInstance *_instance);

#endif /* BSP_ENCODER_H */
