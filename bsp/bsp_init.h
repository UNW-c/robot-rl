#ifndef BSP_INIT_H
#define BSP_INIT_H

#include "bsp_log.h"
#include "bsp_dwt.h"

#define BSP_SYSCLK_MHZ 72U /* [MHz] 来源: robot_mcu/Core/Src/main.c HSE 8MHz * PLL_MUL9 = 72MHz */

/**
 * @brief bsp层初始化统一入口,仅初始化必须的bsp基础组件
 *        需在实时系统启动前调用
 * @note  实例型外设(CAN/USART/SPI/I2C/GPIO)在模块调用Register时自动初始化
 */
static inline void BSPInit(void)
{
    DWT_Init(BSP_SYSCLK_MHZ);
    BSPLogInit();
}

#endif /* BSP_INIT_H */
