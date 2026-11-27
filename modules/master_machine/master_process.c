#include "master_process.h"
#include "daemon.h"
#include "crc16.h"
#include "bsp_log.h"
#include <string.h>

static Master_Recv_Data_t master_recv_data;
static Master_Send_Frame_t master_send_frame;
static USARTInstance *master_usart_instance = NULL;
static DaemonInstance *master_daemon_instance = NULL;

/**
 * @brief 串口掉线回调(由DaemonTask触发)
 * @note  HAL串口DMA收发并发时可能因__HAL_LOCK导致RX中断卡死,
 *        离线超时后重启ReceiveToIdle_DMA并标记掉线状态以供上层安全保护.
 */
static void MasterOfflineCallback(void *id)
{
    (void)id;
    master_recv_data.online = 0U;
    if (master_usart_instance != NULL)
    {
        USARTServiceInit(master_usart_instance);
    }
    LOGWARNING("[master_comm] host offline, restart USART DMA rx");
}

/**
 * @brief 串口接收回调(在HAL_UARTEx_RxEventCallback中调用)
 * @note  仅在帧头匹配且CRC16-Modbus校验通过后才更新指令并喂狗.
 */
static void MasterDecodeCallback(void)
{
    if (master_usart_instance == NULL)
        return;

    const uint8_t *buf = master_usart_instance->recv_buff;
    if (buf[0] != MASTER_RX_HEADER_0 || buf[1] != MASTER_RX_HEADER_1)
    {
        master_recv_data.rx_crc_err_cnt++;
        return;
    }

    const uint16_t payload_len = (uint16_t)(sizeof(Master_Recv_Frame_t) - sizeof(uint16_t));
    uint16_t calc_crc = crc_modbus(buf, payload_len);
    uint16_t recv_crc = 0U;
    memcpy(&recv_crc, buf + payload_len, sizeof(uint16_t));

    if (calc_crc != recv_crc)
    {
        master_recv_data.rx_crc_err_cnt++;
        return;
    }

    Master_Recv_Frame_t frame;
    memcpy(&frame, buf, sizeof(Master_Recv_Frame_t));
    memcpy(master_recv_data.motor_target_pos, frame.motor_target_pos, sizeof(frame.motor_target_pos));

    master_recv_data.online = 1U;
    master_recv_data.updated = 1U;
    master_recv_data.rx_ok_cnt++;

    DaemonReload(master_daemon_instance);
}

Master_Recv_Data_t *MasterCommInit(UART_HandleTypeDef *huart, uint16_t offline_reload_cnt)
{
    if (huart == NULL)
    {
        while (1)
            LOGERROR("[master_comm] huart is NULL");
    }

    memset(&master_recv_data, 0, sizeof(master_recv_data));
    memset(&master_send_frame, 0, sizeof(master_send_frame));
    master_send_frame.header[0] = MASTER_TX_HEADER_0;
    master_send_frame.header[1] = MASTER_TX_HEADER_1;

    USART_Init_Config_s usart_conf = {
        .recv_buff_size = (uint8_t)sizeof(Master_Recv_Frame_t),
        .usart_handle = huart,
        .module_callback = MasterDecodeCallback,
    };
    master_usart_instance = USARTRegister(&usart_conf);

    uint16_t reload = (offline_reload_cnt == 0U) ? MASTER_DEFAULT_RELOAD_CNT : offline_reload_cnt;
    Daemon_Init_Config_s daemon_conf = {
        .reload_count = reload,
        .init_count = reload,
        .callback = MasterOfflineCallback,
        .owner_id = master_usart_instance,
    };
    master_daemon_instance = DaemonRegister(&daemon_conf);

    LOGINFO("[master_comm] initialized rx=%uB tx=%uB",
            (unsigned)sizeof(Master_Recv_Frame_t), (unsigned)sizeof(Master_Send_Frame_t));
    return &master_recv_data;
}

void MasterCommSetMotorAngles(const float motor_angle[MASTER_MOTOR_CNT])
{
    if (motor_angle == NULL)
        return;
    memcpy(master_send_frame.motor_angle, motor_angle, sizeof(master_send_frame.motor_angle));
}

void MasterCommSetIMUData(const float imu_angle[3], const float imu_gyro[3])
{
    if (imu_angle != NULL)
        memcpy(master_send_frame.imu_angle, imu_angle, sizeof(master_send_frame.imu_angle));
    if (imu_gyro != NULL)
        memcpy(master_send_frame.imu_gyro, imu_gyro, sizeof(master_send_frame.imu_gyro));
}

uint8_t MasterCommSend(void)
{
    /* 静态DMA发送缓冲,确保异步传输期间内存有效 */
    static uint8_t tx_buf[sizeof(Master_Send_Frame_t)];

    if (master_usart_instance == NULL)
        return 0U;

    if (!USARTIsReady(master_usart_instance))
    {
        master_recv_data.tx_drop_cnt++;
        return 0U;
    }

    master_send_frame.header[0] = MASTER_TX_HEADER_0;
    master_send_frame.header[1] = MASTER_TX_HEADER_1;

    const uint16_t payload_len = (uint16_t)(sizeof(Master_Send_Frame_t) - sizeof(uint16_t));
    master_send_frame.crc16 = crc_modbus((const uint8_t *)&master_send_frame, payload_len);

    memcpy(tx_buf, &master_send_frame, sizeof(Master_Send_Frame_t));
    USARTSend(master_usart_instance, tx_buf, (uint16_t)sizeof(Master_Send_Frame_t), USART_TRANSFER_DMA);
    return 1U;
}

uint8_t MasterCommIsOnline(void)
{
    return (master_recv_data.online && DaemonIsOnline(master_daemon_instance)) ? 1U : 0U;
}
