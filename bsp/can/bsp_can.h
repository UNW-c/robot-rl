#ifndef BSP_CAN_H
#define BSP_CAN_H

#include <stdint.h>
#include "can.h"
#include "stm32f1xx_hal_can.h"

/* STM32F103xB仅有1路bxCAN(CAN1),硬件共14组过滤器(0~13) */
#define DEVICE_CAN_CNT 1U
#define MX_CAN_FILTER_CNT 14U
#define CAN_MX_REGISTER_CNT 14U

#pragma pack(1)
typedef struct _CANInstance
{
    CAN_HandleTypeDef *can_handle;                  /* CAN句柄(&hcan) */
    CAN_TxHeaderTypeDef txconf;                     /* CAN报文发送配置 */
    uint32_t tx_id;                                 /* 发送ID */
    uint32_t tx_mailbox;                            /* CAN消息填入的邮箱号 */
    uint8_t tx_buff[8];                             /* 发送缓存,最大长度8字节 */
    uint8_t rx_buff[8];                             /* 接收缓存,最大长度8字节 */
    uint32_t rx_id;                                 /* 接收ID */
    uint8_t rx_len;                                 /* 接收长度(0~8) */
    void (*can_module_callback)(struct _CANInstance *); /* 接收回调函数 */
    void *id;                                       /* 所属模块实例指针 */
} CANInstance;
#pragma pack()

typedef struct
{
    CAN_HandleTypeDef *can_handle;              /* CAN句柄 */
    uint32_t tx_id;                             /* 发送ID */
    uint32_t rx_id;                             /* 接收ID */
    void (*can_module_callback)(CANInstance *); /* 接收回调函数 */
    void *id;                                   /* 所属模块实例指针 */
} CAN_Init_Config_s;

/**
 * @brief 注册一个CAN实例
 */
CANInstance *CANRegister(CAN_Init_Config_s *config);

/**
 * @brief 修改CAN发送报文的数据帧长度(1~8),默认为8
 */
void CANSetDLC(CANInstance *_instance, uint8_t length);

/**
 * @brief 通过CAN实例发送消息
 * @param _instance CAN实例指针
 * @param timeout 超时时间,单位ms
 * @return uint8_t 1成功, 0失败
 */
uint8_t CANTransmit(CANInstance *_instance, float timeout);

#endif /* BSP_CAN_H */
