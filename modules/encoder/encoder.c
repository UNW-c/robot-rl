#include "encoder.h"
#include "bsp_dwt.h"
#include "bsp_log.h"
#include "general_def.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define ENCODER_DEFAULT_WINDOW_S   0.010f /* [s] 默认10ms固定测速时间窗口 */
#define ENCODER_FALLBACK_DT_S      0.001f /* [s] DWT首次异常时的兜底步长 */
#define ENCODER_MAX_VALID_DT_S     0.200f /* [s] 防止长暂停后dt过大引起误判 */

static EncoderModuleInstance *encoder_modules[ENCODER_MODULE_MX_CNT] = {NULL};
static uint8_t idx = 0;
#if ROBOT_ENCODER_DIAGNOSTIC
static volatile uint32_t enc_rejected[ENCODER_MODULE_MX_CNT];
#endif

EncoderModuleInstance *EncoderModuleRegister(Encoder_Module_Init_Config_s *config)
{
    if (config == NULL || config->counts_per_rev <= 0.0f)
    {
        while (1)
            LOGERROR("[mod_encoder] invalid config or counts_per_rev <= 0");
    }

    if (idx >= ENCODER_MODULE_MX_CNT)
    {
        while (1)
            LOGERROR("[mod_encoder] encoder module exceeded MAX (%u)", ENCODER_MODULE_MX_CNT);
    }

    EncoderModuleInstance *ins = (EncoderModuleInstance *)malloc(sizeof(EncoderModuleInstance));
    if (ins == NULL)
    {
        while (1)
            LOGERROR("[mod_encoder] malloc failed");
    }
    memset(ins, 0, sizeof(EncoderModuleInstance));

    config->bsp_config.id = ins;
    ins->bsp_encoder = EncoderRegister(&config->bsp_config);
    if (ins->bsp_encoder == NULL)
    {
        free(ins);
        return NULL;
    }

    ins->counts_per_rev = config->counts_per_rev;
    ins->reverse_flag = config->reverse_flag;
    ins->speed_window_s = (config->speed_window_s > 0.0f) ? config->speed_window_s : ENCODER_DEFAULT_WINDOW_S;
    ins->speed_lpf_rc_s = (config->speed_lpf_rc_s > 0.0f) ? config->speed_lpf_rc_s : 0.0f;
    ins->speed_deadband_rad_s = (config->speed_deadband_rad_s > 0.0f) ? config->speed_deadband_rad_s : 0.0f;
    ins->max_ticks_per_s = (config->max_ticks_per_s > 0.0f) ? config->max_ticks_per_s : 0.0f;

    DWT_GetDeltaT(&ins->last_dwt_cnt);
    encoder_modules[idx++] = ins;
    return ins;
}

void EncoderModuleUpdate(EncoderModuleInstance *ins)
{
    if (ins == NULL || ins->bsp_encoder == NULL)
        return;

    ins->measure.speed_updated = 0U;

    float dt = DWT_GetDeltaT(&ins->last_dwt_cnt);
    if (dt <= 0.0f || dt > ENCODER_MAX_VALID_DT_S)
        dt = ENCODER_FALLBACK_DT_S;

    int16_t delta_ticks = EncoderGetDeltaCount(ins->bsp_encoder);

    /* 首次调用跳过历史积攒脉冲,对齐时间基准 */
    if (!ins->first_update_done)
    {
        ins->first_update_done = 1U;
        ins->window_ticks = 0;
        ins->window_elapsed_s = 0.0f;
        return;
    }

    if (ins->reverse_flag)
        delta_ticks = (int16_t)(-delta_ticks);

    /* 基于物理上限的自适应毛刺剔除,避免硬编码魔法数字误杀高速脉冲 */
    if (ins->max_ticks_per_s > 0.0f)
    {
        float max_delta = ins->max_ticks_per_s * dt;
        if (max_delta < 2.0f)
            max_delta = 2.0f;
        if (fabsf((float)delta_ticks) > max_delta)
        {
#if ROBOT_ENCODER_DIAGNOSTIC
            for (uint8_t i = 0; i < idx; ++i)
                if (encoder_modules[i] == ins)
                    ++enc_rejected[i];
#endif
            delta_ticks = 0;
        }
    }

    /* 整数无损累计总脉冲,消除float大数累加漂移 */
    ins->measure.total_ticks += (int64_t)delta_ticks;
    float total_rev = (float)ins->measure.total_ticks / ins->counts_per_rev;
    ins->measure.total_angle_rad = total_rev * PI2;
    ins->measure.total_round = (int32_t)total_rev;

    /* 固定时间窗整数脉冲测速 + 时间常数型一阶低通滤波 */
    ins->window_ticks += (int32_t)delta_ticks;
    ins->window_elapsed_s += dt;

    if (ins->window_elapsed_s >= ins->speed_window_s)
    {
        float rev_per_s = ((float)ins->window_ticks / ins->counts_per_rev) / ins->window_elapsed_s;
        float speed_rad_s = rev_per_s * PI2;

        if (ins->speed_deadband_rad_s > 0.0f && fabsf(speed_rad_s) < ins->speed_deadband_rad_s)
            speed_rad_s = 0.0f;

        ins->measure.raw_speed_rad_s = speed_rad_s;

        if (ins->speed_lpf_rc_s > 0.0f)
        {
            float alpha = ins->window_elapsed_s / (ins->speed_lpf_rc_s + ins->window_elapsed_s);
            ins->measure.speed_rad_s += alpha * (speed_rad_s - ins->measure.speed_rad_s);
        }
        else
        {
            ins->measure.speed_rad_s = speed_rad_s;
        }

        ins->measure.speed_updated = 1U;

        ins->window_ticks = 0;
        ins->window_elapsed_s = 0.0f;
    }
}

void EncoderModuleUpdateAll(void)
{
    for (uint8_t i = 0; i < idx; i++)
    {
        EncoderModuleUpdate(encoder_modules[i]);
    }
}

void EncoderModuleReset(EncoderModuleInstance *ins)
{
    if (ins == NULL || ins->bsp_encoder == NULL)
        return;

    EncoderReset(ins->bsp_encoder);
    memset(&ins->measure, 0, sizeof(Encoder_Measure_s));
    ins->window_ticks = 0;
    ins->window_elapsed_s = 0.0f;
    ins->first_update_done = 0U;
    DWT_GetDeltaT(&ins->last_dwt_cnt);
}
