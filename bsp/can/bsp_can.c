#include "bsp_can.h"
#include "main.h"
#include <string.h>
#include <stdlib.h>
#include "bsp_dwt.h"
#include "bsp_log.h"

static CANInstance *can_instance[CAN_MX_REGISTER_CNT] = {NULL};
static uint8_t idx = 0;

/**
 * @brief 添加CAN过滤器(STM32F103xB单CAN共14组过滤器:0~13)
 *        奇数tx_id分配至FIFO0,偶数分配至FIFO1(can.c已同时开启RX0与RX1中断)
 */
static void CANAddFilter(CANInstance *_instance)
{
    CAN_FilterTypeDef can_filter_conf = {0};
    static uint8_t can_filter_idx = 0;

    if (can_filter_idx >= MX_CAN_FILTER_CNT)
    {
        while (1)
            LOGERROR("[bsp_can] CAN filter bank exceeded MAX (%u)", MX_CAN_FILTER_CNT);
    }

    can_filter_conf.FilterMode = CAN_FILTERMODE_IDLIST;
    can_filter_conf.FilterScale = CAN_FILTERSCALE_16BIT;
    can_filter_conf.FilterFIFOAssignment = (_instance->tx_id & 1U) ? CAN_RX_FIFO0 : CAN_RX_FIFO1;
    can_filter_conf.SlaveStartFilterBank = MX_CAN_FILTER_CNT;
    can_filter_conf.FilterIdLow = _instance->rx_id << 5;
    can_filter_conf.FilterBank = can_filter_idx++;
    can_filter_conf.FilterActivation = CAN_FILTER_ENABLE;

    HAL_CAN_ConfigFilter(_instance->can_handle, &can_filter_conf);
}

static void CANServiceInit(void)
{
    HAL_CAN_Start(&hcan);
    HAL_CAN_ActivateNotification(&hcan, CAN_IT_RX_FIFO0_MSG_PENDING);
    HAL_CAN_ActivateNotification(&hcan, CAN_IT_RX_FIFO1_MSG_PENDING);
}

CANInstance *CANRegister(CAN_Init_Config_s *config)
{
    if (!idx)
    {
        CANServiceInit();
        LOGINFO("[bsp_can] CAN Service Init");
    }
    if (idx >= CAN_MX_REGISTER_CNT)
    {
        while (1)
            LOGERROR("[bsp_can] CAN instance exceeded MAX num");
    }
    for (size_t i = 0; i < idx; i++)
    {
        if (can_instance[i]->rx_id == config->rx_id && can_instance[i]->can_handle == config->can_handle)
        {
            while (1)
                LOGERROR("[bsp_can] CAN id conflict, tx [%lu] rx [%lu] already registered",
                         (unsigned long)config->tx_id, (unsigned long)config->rx_id);
        }
    }

    CANInstance *instance = (CANInstance *)malloc(sizeof(CANInstance));
    memset(instance, 0, sizeof(CANInstance));

    instance->txconf.StdId = config->tx_id;
    instance->txconf.IDE = CAN_ID_STD;
    instance->txconf.RTR = CAN_RTR_DATA;
    instance->txconf.DLC = 0x08;

    instance->can_handle = config->can_handle;
    instance->tx_id = config->tx_id;
    instance->rx_id = config->rx_id;
    instance->can_module_callback = config->can_module_callback;
    instance->id = config->id;

    CANAddFilter(instance);
    can_instance[idx++] = instance;

    return instance;
}

uint8_t CANTransmit(CANInstance *_instance, float timeout)
{
    static uint32_t busy_count = 0;
    static volatile float wait_time __attribute__((unused));
    float dwt_start = DWT_GetTimeline_ms();
    while (HAL_CAN_GetTxMailboxesFreeLevel(_instance->can_handle) == 0U)
    {
        if (DWT_GetTimeline_ms() - dwt_start > timeout)
        {
            LOGWARNING("[bsp_can] CAN mailbox full! cnt [%lu]", (unsigned long)busy_count);
            busy_count++;
            return 0;
        }
    }
    wait_time = DWT_GetTimeline_ms() - dwt_start;
    if (HAL_CAN_AddTxMessage(_instance->can_handle, &_instance->txconf, _instance->tx_buff, &_instance->tx_mailbox) != HAL_OK)
    {
        LOGWARNING("[bsp_can] CAN bus busy! cnt:%lu", (unsigned long)busy_count);
        busy_count++;
        return 0;
    }
    return 1;
}

void CANSetDLC(CANInstance *_instance, uint8_t length)
{
    if (length > 8U || length == 0U)
    {
        while (1)
            LOGERROR("[bsp_can] CAN DLC error! check your code or wild pointer");
    }
    _instance->txconf.DLC = length;
}

static void CANFIFOxCallback(CAN_HandleTypeDef *_hcan, uint32_t fifox)
{
    static CAN_RxHeaderTypeDef rxconf;
    uint8_t can_rx_buff[8];
    while (HAL_CAN_GetRxFifoFillLevel(_hcan, fifox))
    {
        HAL_CAN_GetRxMessage(_hcan, fifox, &rxconf, can_rx_buff);
        for (size_t i = 0; i < idx; ++i)
        {
            if (_hcan == can_instance[i]->can_handle && rxconf.StdId == can_instance[i]->rx_id)
            {
                if (can_instance[i]->can_module_callback != NULL)
                {
                    can_instance[i]->rx_len = rxconf.DLC;
                    memcpy(can_instance[i]->rx_buff, can_rx_buff, rxconf.DLC);
                    can_instance[i]->can_module_callback(can_instance[i]);
                }
                return;
            }
        }
    }
}

void HAL_CAN_RxFifo0MsgPendingCallback(CAN_HandleTypeDef *hcan_ptr)
{
    CANFIFOxCallback(hcan_ptr, CAN_RX_FIFO0);
}

void HAL_CAN_RxFifo1MsgPendingCallback(CAN_HandleTypeDef *hcan_ptr)
{
    CANFIFOxCallback(hcan_ptr, CAN_RX_FIFO1);
}
