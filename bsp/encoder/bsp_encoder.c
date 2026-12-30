#include "bsp_encoder.h"
#include "bsp_log.h"
#include <stdlib.h>
#include <string.h>

static EncoderInstance *encoder_instance[ENCODER_DEVICE_CNT] = {NULL};
static uint8_t idx = 0;

#if ROBOT_ENCODER_DIAGNOSTIC
typedef struct
{
    uint32_t cnt, ab, a_changes, b_changes, forward, reverse, peak;
} EncoderDiagnostic;

static volatile EncoderDiagnostic enc_diag[4];
static volatile uint32_t enc_samples;

/* Independent of the motor task. At 1 kHz these are sampled changes, not
 * exact edge counts. The hardware counters keep running between samples. */
void EncoderDiagnosticTick(void)
{
    if (idx != 4U)
        return;
    uint32_t pa = GPIOA->IDR, pb = GPIOB->IDR;
    const uint32_t pins[] = {pa >> 8, pa, pa >> 6, pb >> 6};
    const uint16_t counts[] = {TIM1->CNT, TIM2->CNT, TIM3->CNT, TIM4->CNT};
    for (unsigned i = 0; i < 4U; ++i)
    {
        volatile EncoderDiagnostic *d = &enc_diag[i];
        uint32_t ab = pins[i] & 3U;
        if (enc_samples != 0U)
        {
            uint32_t changed = ab ^ d->ab;
            d->a_changes += changed & 1U;
            d->b_changes += changed >> 1;
            int32_t delta = (int16_t)(counts[i] - d->cnt);
            uint32_t magnitude = (uint32_t)(delta < 0 ? -delta : delta);
            if (delta < 0)
                d->reverse += magnitude;
            else
                d->forward += magnitude;
            if (magnitude > d->peak)
                d->peak = magnitude;
        }
        d->cnt = counts[i];
        d->ab = ab;
    }
    ++enc_samples;
}
#endif

EncoderInstance *EncoderRegister(Encoder_Init_Config_s *config)
{
    if (config == NULL || config->htim == NULL)
    {
        while (1)
            LOGERROR("[bsp_encoder] invalid config or htim is NULL");
    }

    if (idx >= ENCODER_DEVICE_CNT)
    {
        while (1)
            LOGERROR("[bsp_encoder] encoder instance exceeded MAX (%u)", ENCODER_DEVICE_CNT);
    }

    for (uint8_t i = 0; i < idx; i++)
    {
        if (encoder_instance[i]->htim == config->htim)
        {
            while (1)
                LOGERROR("[bsp_encoder] TIM instance already registered");
        }
    }

    EncoderInstance *instance = (EncoderInstance *)malloc(sizeof(EncoderInstance));
    if (instance == NULL)
    {
        while (1)
            LOGERROR("[bsp_encoder] malloc failed");
    }
    memset(instance, 0, sizeof(EncoderInstance));

    instance->htim = config->htim;
    instance->channel = TIM_CHANNEL_ALL;
    instance->id = config->id;

    __HAL_TIM_SET_COUNTER(instance->htim, 0U);
    instance->last_cnt = 0U;

    if (HAL_TIM_Encoder_Start(instance->htim, instance->channel) != HAL_OK)
    {
        LOGERROR("[bsp_encoder] HAL_TIM_Encoder_Start failed");
        free(instance);
        return NULL;
    }

    encoder_instance[idx++] = instance;
    LOGINFO("[bsp_encoder] encoder registered, idx [%u]", idx - 1U);
    return instance;
}

uint16_t EncoderGetRawCount(EncoderInstance *_instance)
{
    if (_instance == NULL || _instance->htim == NULL)
        return 0U;
    return (uint16_t)__HAL_TIM_GET_COUNTER(_instance->htim);
}

int16_t EncoderGetDeltaCount(EncoderInstance *_instance)
{
    if (_instance == NULL || _instance->htim == NULL)
        return 0;

    uint16_t cnt_now = (uint16_t)__HAL_TIM_GET_COUNTER(_instance->htim);
    int16_t delta = (int16_t)(cnt_now - _instance->last_cnt);
    _instance->last_cnt = cnt_now;
    return delta;
}

void EncoderReset(EncoderInstance *_instance)
{
    if (_instance == NULL || _instance->htim == NULL)
        return;

    __HAL_TIM_SET_COUNTER(_instance->htim, 0U);
    _instance->last_cnt = 0U;
}

void EncoderStop(EncoderInstance *_instance)
{
    if (_instance == NULL || _instance->htim == NULL)
        return;

    if (HAL_TIM_Encoder_Stop(_instance->htim, _instance->channel) != HAL_OK)
    {
        LOGWARNING("[bsp_encoder] HAL_TIM_Encoder_Stop failed");
    }
}
