#include "pca9685.h"
#include "bsp_dwt.h"
#include "bsp_log.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 退出SLEEP后内部振荡器稳定等待时间(手册要求>=500us,留2倍余量取1ms) */
#define PCA9685_OSC_STABILIZE_DELAY_S 0.001f

static PCA9685Instance *pca9685_instances[PCA9685_DEVICE_CNT] = {NULL};
static uint8_t pca9685_idx = 0;

static void PCA9685WriteReg(PCA9685Instance *ins, uint8_t reg, uint8_t val)
{
    IICAccessMem(ins->iic, reg, &val, 1U, IIC_WRITE_MEM, 1U);
}

static uint8_t PCA9685ReadReg(PCA9685Instance *ins, uint8_t reg)
{
    uint8_t val = 0;
    IICAccessMem(ins->iic, reg, &val, 1U, IIC_READ_MEM, 1U);
    return val;
}

static void PCA9685WriteChannelCache(PCA9685Instance *ins, uint8_t ch,
                                     uint8_t on_l, uint8_t on_h,
                                     uint8_t off_l, uint8_t off_h)
{
    uint8_t *slot = &ins->ch_reg_cache[(uint16_t)ch * 4U];
    if (slot[0] == on_l && slot[1] == on_h && slot[2] == off_l && slot[3] == off_h)
        return;

    slot[0] = on_l;
    slot[1] = on_h;
    slot[2] = off_l;
    slot[3] = off_h;
    ins->dirty_mask |= (uint16_t)(1U << ch);
}

PCA9685Instance *PCA9685Register(PCA9685_Init_Config_s *config)
{
    if (config == NULL || config->iic_config.handle == NULL)
    {
        while (1)
            LOGERROR("[pca9685] invalid init config");
    }

    if (pca9685_idx >= PCA9685_DEVICE_CNT)
    {
        while (1)
            LOGERROR("[pca9685] device count exceeded MAX (%u)", PCA9685_DEVICE_CNT);
    }

    PCA9685Instance *ins = (PCA9685Instance *)malloc(sizeof(PCA9685Instance));
    if (ins == NULL)
    {
        while (1)
            LOGERROR("[pca9685] malloc failed");
    }
    memset(ins, 0, sizeof(PCA9685Instance));

    config->iic_config.id = ins;
    ins->iic = IICRegister(&config->iic_config);
    ins->osc_clock_hz = (config->osc_clock_hz > 0.0f) ? config->osc_clock_hz : PCA9685_INTERNAL_OSC_HZ;
    float target_freq = (config->pwm_freq_hz > 0.0f) ? config->pwm_freq_hz : PCA9685_DEFAULT_FREQ_HZ;

    /* 1. 配置MODE2: 默认推挽输出(OUTDRV=1), STOP后同步更新(OCH=0) */
    uint8_t mode2 = config->open_drain ? 0x00U : PCA9685_MODE2_OUTDRV;
    PCA9685WriteReg(ins, PCA9685_REG_MODE2, mode2);

    /* 2. 配置MODE1: 开启自动地址递增(AI=1)并保持ALLCALL=0避免误响应总线广播 */
    uint8_t mode1 = PCA9685_MODE1_AI;
    if (config->use_ext_clk)
    {
        /* 手册7.3.1: 切换EXTCLK须先进入SLEEP再同时写SLEEP|EXTCLK */
        PCA9685WriteReg(ins, PCA9685_REG_MODE1, (uint8_t)(PCA9685_MODE1_AI | PCA9685_MODE1_SLEEP));
        mode1 |= PCA9685_MODE1_EXTCLK;
    }
    PCA9685WriteReg(ins, PCA9685_REG_MODE1, mode1);
    DWT_Delay(PCA9685_OSC_STABILIZE_DELAY_S);

    /* 3. 设置PWM调制频率并默认关断全部通道 */
    PCA9685SetFreq(ins, target_freq);
    PCA9685SetAllOff(ins);

    pca9685_instances[pca9685_idx++] = ins;
    /* SEGGER RTT 不支持 %f，按 0.1 Hz 拆分，避免后续可变参数错位。 */
    const unsigned freq_tenths = (unsigned)(ins->pwm_freq_hz * 10.0f + 0.5f);
    LOGINFO("[pca9685] registered addr=0x%02X freq=%u.%uHz prescale=%u",
            (unsigned)config->iic_config.dev_address, freq_tenths / 10U,
            freq_tenths % 10U, (unsigned)ins->prescale);
    (void)freq_tenths;
    return ins;
}

void PCA9685SetFreq(PCA9685Instance *ins, float freq_hz)
{
    if (ins == NULL || freq_hz <= 0.0f)
        return;

    /* 手册 Equation 1: prescale = round(osc_clock / (4096 * update_rate)) - 1 */
    float raw_prescale = roundf(ins->osc_clock_hz / ((float)PCA9685_PWM_FULL_SCALE * freq_hz)) - 1.0f;
    if (raw_prescale < (float)PCA9685_PRESCALE_MIN)
        raw_prescale = (float)PCA9685_PRESCALE_MIN;
    if (raw_prescale > (float)PCA9685_PRESCALE_MAX)
        raw_prescale = (float)PCA9685_PRESCALE_MAX;

    uint8_t prescale = (uint8_t)raw_prescale;

    uint8_t old_mode = PCA9685ReadReg(ins, PCA9685_REG_MODE1);
    /* 仅在SLEEP=1时允许修改PRE_SCALE(手册7.3.5) */
    uint8_t sleep_mode = (uint8_t)((old_mode & (uint8_t)(~PCA9685_MODE1_RESTART)) | PCA9685_MODE1_SLEEP | PCA9685_MODE1_AI);
    PCA9685WriteReg(ins, PCA9685_REG_MODE1, sleep_mode);
    PCA9685WriteReg(ins, PCA9685_REG_PRE_SCALE, prescale);

    /* 清除SLEEP唤醒振荡器,等待>=500us后置RESTART恢复PWM输出 */
    uint8_t wake_mode = (uint8_t)((old_mode & (uint8_t)(~PCA9685_MODE1_SLEEP)) | PCA9685_MODE1_AI);
    PCA9685WriteReg(ins, PCA9685_REG_MODE1, wake_mode);
    DWT_Delay(PCA9685_OSC_STABILIZE_DELAY_S);
    PCA9685WriteReg(ins, PCA9685_REG_MODE1, (uint8_t)(wake_mode | PCA9685_MODE1_RESTART));

    ins->prescale = prescale;
    ins->pwm_freq_hz = ins->osc_clock_hz / ((float)PCA9685_PWM_FULL_SCALE * ((float)prescale + 1.0f));
}

void PCA9685SetDuty12Bit(PCA9685Instance *ins, uint8_t ch, uint16_t duty)
{
    if (ins == NULL || ch >= PCA9685_CHANNEL_CNT)
        return;

    if (duty == 0U)
    {
        PCA9685WriteChannelCache(ins, ch, 0x00U, 0x00U, 0x00U, PCA9685_LED_FULL_BIT);
    }
    else if (duty >= PCA9685_PWM_FULL_SCALE)
    {
        PCA9685WriteChannelCache(ins, ch, 0x00U, PCA9685_LED_FULL_BIT, 0x00U, 0x00U);
    }
    else
    {
        /* ON=0, OFF=duty -> 占空比 = duty / 4096 */
        PCA9685WriteChannelCache(ins, ch, 0x00U, 0x00U,
                                 (uint8_t)(duty & 0xFFU),
                                 (uint8_t)((duty >> 8) & 0x0FU));
    }
}

void PCA9685SetDuty(PCA9685Instance *ins, uint8_t ch, float duty_ratio)
{
    if (duty_ratio <= 0.0f)
    {
        PCA9685SetDuty12Bit(ins, ch, 0U);
        return;
    }
    if (duty_ratio >= 1.0f)
    {
        PCA9685SetDuty12Bit(ins, ch, PCA9685_PWM_FULL_SCALE);
        return;
    }

    uint16_t duty = (uint16_t)roundf(duty_ratio * (float)PCA9685_PWM_FULL_SCALE);
    PCA9685SetDuty12Bit(ins, ch, duty);
}

void PCA9685SetPinLevel(PCA9685Instance *ins, uint8_t ch, uint8_t level)
{
    if (ins == NULL || ch >= PCA9685_CHANNEL_CNT)
        return;

    if (level)
        PCA9685WriteChannelCache(ins, ch, 0x00U, PCA9685_LED_FULL_BIT, 0x00U, 0x00U);
    else
        PCA9685WriteChannelCache(ins, ch, 0x00U, 0x00U, 0x00U, PCA9685_LED_FULL_BIT);
}

void PCA9685FlushChannel(PCA9685Instance *ins, uint8_t ch)
{
    if (ins == NULL || ch >= PCA9685_CHANNEL_CNT)
        return;

    uint8_t reg = (uint8_t)(PCA9685_REG_LED0_ON_L + ch * 4U);
    IICAccessMem(ins->iic, reg, &ins->ch_reg_cache[(uint16_t)ch * 4U], 4U, IIC_WRITE_MEM, 1U);
    ins->dirty_mask &= (uint16_t)(~(1U << ch));
}

void PCA9685Flush(PCA9685Instance *ins)
{
    if (ins == NULL || ins->dirty_mask == 0U)
        return;

    /* 利用AI=1将脏通道起止区间合并为一次连续I2C写,减少START/ADDR开销 */
    uint8_t first_ch = PCA9685_CHANNEL_CNT;
    uint8_t last_ch = 0U;
    for (uint8_t ch = 0U; ch < PCA9685_CHANNEL_CNT; ch++)
    {
        if (ins->dirty_mask & (uint16_t)(1U << ch))
        {
            if (first_ch == PCA9685_CHANNEL_CNT)
                first_ch = ch;
            last_ch = ch;
        }
    }

    uint8_t reg = (uint8_t)(PCA9685_REG_LED0_ON_L + first_ch * 4U);
    uint16_t len = (uint16_t)(last_ch - first_ch + 1U) * 4U;
    IICAccessMem(ins->iic, reg, &ins->ch_reg_cache[(uint16_t)first_ch * 4U], len, IIC_WRITE_MEM, 1U);
    ins->dirty_mask = 0U;
}

void PCA9685FlushAll(void)
{
    for (uint8_t i = 0U; i < pca9685_idx; i++)
    {
        PCA9685Flush(pca9685_instances[i]);
    }
}

void PCA9685SetAllOff(PCA9685Instance *ins)
{
    if (ins == NULL)
        return;

    uint8_t all_off[4] = {0x00U, 0x00U, 0x00U, PCA9685_LED_FULL_BIT};
    IICAccessMem(ins->iic, PCA9685_REG_ALL_LED_ON_L, all_off, 4U, IIC_WRITE_MEM, 1U);

    for (uint8_t ch = 0U; ch < PCA9685_CHANNEL_CNT; ch++)
    {
        uint8_t *slot = &ins->ch_reg_cache[(uint16_t)ch * 4U];
        slot[0] = 0x00U;
        slot[1] = 0x00U;
        slot[2] = 0x00U;
        slot[3] = PCA9685_LED_FULL_BIT;
    }
    ins->dirty_mask = 0U;
}
