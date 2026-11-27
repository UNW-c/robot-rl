#ifndef PCA9685_H
#define PCA9685_H

#include <stdint.h>
#include "bsp_iic.h"

/* PCA9685 物理常量(来源: NXP PCA9685 Product Data Sheet Rev.4, 2015-04-16) */
#define PCA9685_DEVICE_CNT        4U          /* 单MCU支持最多4片PCA9685 */
#define PCA9685_CHANNEL_CNT       16U         /* 每片16路独立12位PWM通道(0~15) */
#define PCA9685_PWM_FULL_SCALE    4096U       /* 12位计数器满量程(4096步) */
#define PCA9685_INTERNAL_OSC_HZ   25000000.0f /* [Hz] 内部默认25 MHz振荡器 */
#define PCA9685_DEFAULT_FREQ_HZ   1000.0f     /* [Hz] 默认PWM频率(若未指定) */
#define PCA9685_CH_UNUSED         0xFFU       /* 标记某辅助通道未使用 */

/* PCA9685 寄存器地址(手册 Section 7.3 Table 4) */
#define PCA9685_REG_MODE1         0x00U
#define PCA9685_REG_MODE2         0x01U
#define PCA9685_REG_SUBADR1       0x02U
#define PCA9685_REG_SUBADR2       0x03U
#define PCA9685_REG_SUBADR3       0x04U
#define PCA9685_REG_ALLCALLADR    0x05U
#define PCA9685_REG_LED0_ON_L     0x06U
#define PCA9685_REG_ALL_LED_ON_L  0xFAU
#define PCA9685_REG_ALL_LED_ON_H  0xFBU
#define PCA9685_REG_ALL_LED_OFF_L 0xFCU
#define PCA9685_REG_ALL_LED_OFF_H 0xFDU
#define PCA9685_REG_PRE_SCALE     0xFEU

/* MODE1 位定义(手册 Section 7.3.1 Table 5) */
#define PCA9685_MODE1_RESTART     (1U << 7)
#define PCA9685_MODE1_EXTCLK      (1U << 6)
#define PCA9685_MODE1_AI          (1U << 5) /* Auto-Increment: 支持多字节连续写 */
#define PCA9685_MODE1_SLEEP       (1U << 4)
#define PCA9685_MODE1_SUB1        (1U << 3)
#define PCA9685_MODE1_SUB2        (1U << 2)
#define PCA9685_MODE1_SUB3        (1U << 1)
#define PCA9685_MODE1_ALLCALL     (1U << 0)

/* MODE2 位定义(手册 Section 7.3.2 Table 6) */
#define PCA9685_MODE2_INVRT       (1U << 4)
#define PCA9685_MODE2_OCH         (1U << 3) /* 0: STOP后更新, 1: ACK后更新 */
#define PCA9685_MODE2_OUTDRV      (1U << 2) /* 1: 推挽(Totem pole), 0: 开漏 */
#define PCA9685_MODE2_OUTNE_1     (1U << 1)
#define PCA9685_MODE2_OUTNE_0     (1U << 0)

/* LEDn_ON_H / LEDn_OFF_H 满开/满关标志位(手册 Section 7.3.3) */
#define PCA9685_LED_FULL_BIT      (1U << 4)

/* PRE_SCALE 硬件有效边界(手册 Section 7.3.5: min=0x03 -> 1526Hz, max=0xFF -> 24Hz @25MHz) */
#define PCA9685_PRESCALE_MIN      0x03U
#define PCA9685_PRESCALE_MAX      0xFFU

typedef struct
{
    IIC_Init_Config_s iic_config; /* 底层I2C配置(dev_address填7位地址,如0x40/0x41) */
    float pwm_freq_hz;            /* [Hz] 目标PWM频率(<=0时默认1000Hz) */
    float osc_clock_hz;           /* [Hz] 振荡器频率(<=0时默认内部25MHz) */
    uint8_t use_ext_clk;          /* 0: 内部振荡器, 1: 外部时钟输入(EXTCLK) */
    uint8_t open_drain;           /* 0: 推挽输出(驱动电机板推荐), 1: 开漏输出 */
} PCA9685_Init_Config_s;

typedef struct
{
    IICInstance *iic;
    float pwm_freq_hz;
    float osc_clock_hz;
    uint8_t prescale;

    /* 16通道本地缓存(每通道4字节: ON_L, ON_H, OFF_L, OFF_H),配合AI=1批量刷写 */
    uint8_t ch_reg_cache[PCA9685_CHANNEL_CNT * 4U];
    uint16_t dirty_mask;
} PCA9685Instance;

/**
 * @brief 注册并初始化一片PCA9685(配置MODE1/MODE2/PWM频率并将16通道全部拉低)
 */
PCA9685Instance *PCA9685Register(PCA9685_Init_Config_s *config);

/**
 * @brief 动态调整PCA9685的PWM调制频率(内部自动执行SLEEP->写PRE_SCALE->延时->RESTART)
 */
void PCA9685SetFreq(PCA9685Instance *ins, float freq_hz);

/**
 * @brief 设置指定通道12位占空比(仅更新本地缓存,需调用PCA9685Flush下发)
 * @param ch   通道号 0..15
 * @param duty 0 -> FULL OFF(常低), 4096 -> FULL ON(常高), 1..4095 -> PWM脉宽
 */
void PCA9685SetDuty12Bit(PCA9685Instance *ins, uint8_t ch, uint16_t duty);

/**
 * @brief 设置指定通道归一化占空比(0.0f ~ 1.0f,仅更新本地缓存)
 */
void PCA9685SetDuty(PCA9685Instance *ins, uint8_t ch, float duty_ratio);

/**
 * @brief 将指定通道作为数字IO输出高低电平(FULL ON / FULL OFF,仅更新本地缓存)
 * @param level 0: 低电平(FULL OFF), 非0: 高电平(FULL ON)
 */
void PCA9685SetPinLevel(PCA9685Instance *ins, uint8_t ch, uint8_t level);

/**
 * @brief 立即将单个通道缓存写入PCA9685(用于Stop/Enable等立即生效场景)
 */
void PCA9685FlushChannel(PCA9685Instance *ins, uint8_t ch);

/**
 * @brief 将该片PCA9685所有已变更通道通过AI=1合并为单次连续I2C写事务下发
 */
void PCA9685Flush(PCA9685Instance *ins);

/**
 * @brief 刷新全部已注册PCA9685的变更通道
 */
void PCA9685FlushAll(void);

/**
 * @brief 立即关断该片PCA9685全部16路输出(写ALL_LED_OFF_H=FULL OFF)
 */
void PCA9685SetAllOff(PCA9685Instance *ins);

#endif /* PCA9685_H */
