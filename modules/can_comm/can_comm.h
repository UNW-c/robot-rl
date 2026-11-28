#ifndef CAN_COMM_H
#define CAN_COMM_H

#include <stdint.h>
#include "bsp_can.h"
#include "daemon.h"

#define MX_CAN_COMM_COUNT     4U  /* 单条CAN总线最多注册的CANComm实例数 */
#define CAN_COMM_MAX_BUFFSIZE 60U /* 单次收发有效载荷最大字节数 */
#define CAN_COMM_HEADER       's' /* 帧头标识 */
#define CAN_COMM_TAIL         'e' /* 帧尾标识 */
#define CAN_COMM_OFFSET_BYTES 4U  /* 协议开销: header(1) + datalen(1) + crc8(1) + tail(1) */
#define CAN_COMM_TX_TIMEOUT_MS 1.0f /* [ms] 单帧CAN发送等待邮箱超时 */

#pragma pack(1)
typedef struct
{
    CANInstance *can_ins;

    /* 发送缓存与长度(send_data_len==0表示纯接收实例) */
    uint8_t send_data_len;
    uint8_t send_buf_len;
    uint8_t raw_sendbuf[CAN_COMM_MAX_BUFFSIZE + CAN_COMM_OFFSET_BYTES];

    /* 接收缓存与长度(recv_data_len==0表示纯发送实例) */
    uint8_t recv_data_len;
    uint8_t recv_buf_len;
    uint8_t raw_recvbuf[CAN_COMM_MAX_BUFFSIZE + CAN_COMM_OFFSET_BYTES];
    uint8_t unpacked_recv_data[CAN_COMM_MAX_BUFFSIZE];

    /* 接收状态机 */
    uint8_t recv_state;
    uint8_t cur_recv_len;
    uint8_t update_flag;
    uint32_t rx_ok_cnt;
    uint32_t rx_err_cnt;

    DaemonInstance *comm_daemon;
} CANCommInstance;
#pragma pack()

typedef struct
{
    CAN_Init_Config_s can_config; /* 底层bsp_can配置(tx_id/rx_id/can_handle) */
    uint8_t send_data_len;        /* 发送有效载荷长度(0表示不发送) */
    uint8_t recv_data_len;        /* 接收有效载荷长度(0表示不接收) */
    uint16_t daemon_count;        /* 离线看门狗重载计数(recv_data_len>0时生效) */
} CANComm_Init_Config_s;

/**
 * @brief 注册并初始化一个多机CAN通信实例
 * @return CANCommInstance* 成功返回实例指针, 参数非法或内存不足返回NULL
 */
CANCommInstance *CANCommInit(CANComm_Init_Config_s *comm_config);

/**
 * @brief 通过CAN分包发送一帧带CRC8校验的业务数据
 * @param instance CANComm实例
 * @param data     待发送数据指针(长度需等于初始化时的send_data_len)
 * @return uint8_t 1: 全部分包发送成功, 0: 参数无效或发送超时
 */
uint8_t CANCommSend(CANCommInstance *instance, const uint8_t *data);

/**
 * @brief 获取最近一次校验通过的接收数据指针(内部清除update_flag)
 */
void *CANCommGet(CANCommInstance *instance);

/**
 * @brief 查询是否收到新的有效数据帧
 */
uint8_t CANCommIsUpdated(const CANCommInstance *instance);

/**
 * @brief 查询对端CAN通信是否在线
 */
uint8_t CANCommIsOnline(const CANCommInstance *instance);

#endif /* CAN_COMM_H */
