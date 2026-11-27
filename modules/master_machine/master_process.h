#ifndef MASTER_PROCESS_H
#define MASTER_PROCESS_H

#include <stdint.h>
#include "bsp_usart.h"

#define MASTER_MOTOR_CNT          8U     /* 单MCU控制8个电机(4xBM50 + 4xMG310) */
#define MASTER_RX_HEADER_0        0xA5U  /* 下行帧头字节0 (上位机 -> MCU) */
#define MASTER_RX_HEADER_1        0x5AU  /* 下行帧头字节1 */
#define MASTER_TX_HEADER_0        0x5AU  /* 上行帧头字节0 (MCU -> 上位机) */
#define MASTER_TX_HEADER_1        0xA5U  /* 上行帧头字节1 */
#define MASTER_DEFAULT_RELOAD_CNT 100U   /* 默认离线看门狗重载计数(取决于DaemonTask周期) */

#pragma pack(1)
/* 下行协议帧: 上位机 -> MCU (共36字节, 小端IEEE-754 + 末位CRC16-Modbus) */
typedef struct
{
    uint8_t header[2];                       /* 固定 {0xA5, 0x5A} */
    float motor_target_pos[MASTER_MOTOR_CNT]; /* [rad] 8个电机目标位置 */
    uint16_t crc16;                          /* 前34字节CRC16-Modbus */
} Master_Recv_Frame_t;

/* 上行协议帧: MCU -> 上位机 (共60字节, 小端IEEE-754 + 末位CRC16-Modbus) */
typedef struct
{
    uint8_t header[2];                  /* 固定 {0x5A, 0xA5} */
    float motor_angle[MASTER_MOTOR_CNT]; /* [rad]   8个电机当前角度 */
    float imu_angle[3];                 /* [rad]   IMU欧拉角 [Roll, Pitch, Yaw] */
    float imu_gyro[3];                  /* [rad/s] IMU角速度 [gx, gy, gz] */
    uint16_t crc16;                     /* 前58字节CRC16-Modbus */
} Master_Send_Frame_t;
#pragma pack()

/* 解包后的上位机指令数据与通信诊断计数 */
typedef struct
{
    float motor_target_pos[MASTER_MOTOR_CNT]; /* [rad] 8个电机目标位置 */
    uint8_t online;                           /* 1: 通信在线, 0: 掉线 */
    uint8_t updated;                          /* 1: 收到新有效帧(上层读取后可清零) */
    uint32_t rx_ok_cnt;                       /* 校验通过帧计数 */
    uint32_t rx_crc_err_cnt;                  /* 帧头或CRC校验失败计数 */
    uint32_t tx_drop_cnt;                     /* 串口忙导致的发送丢帧计数 */
} Master_Recv_Data_t;

/**
 * @brief 初始化与上位机的串口通信及看门狗掉线保护
 * @param huart              HAL UART句柄(如 &huart2)
 * @param offline_reload_cnt 看门狗重载计数(0时使用默认值MASTER_DEFAULT_RELOAD_CNT)
 * @return Master_Recv_Data_t* 指向接收指令数据区的只读/共享指针
 */
Master_Recv_Data_t *MasterCommInit(UART_HandleTypeDef *huart, uint16_t offline_reload_cnt);

/**
 * @brief 更新待回传的8个电机当前角度 [rad]
 */
void MasterCommSetMotorAngles(const float motor_angle[MASTER_MOTOR_CNT]);

/**
 * @brief 更新待回传的IMU欧拉角 [rad] 与角速度 [rad/s]
 * @param imu_angle [Roll, Pitch, Yaw] [rad]
 * @param imu_gyro  [gx, gy, gz]       [rad/s]
 */
void MasterCommSetIMUData(const float imu_angle[3], const float imu_gyro[3]);

/**
 * @brief 打包CRC16并通过DMA发送一帧上行数据
 * @return uint8_t 1: 已发起发送, 0: 未初始化或上次DMA未完成(计入tx_drop_cnt)
 */
uint8_t MasterCommSend(void);

/**
 * @brief 查询上位机通信是否在线
 */
uint8_t MasterCommIsOnline(void);

#endif /* MASTER_PROCESS_H */
