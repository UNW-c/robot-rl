#ifndef __BMI088_H__
#define __BMI088_H__

#include <stdint.h>
#include "bsp_spi.h"
#include "bsp_gpio.h"

typedef enum
{
    BMI088_BLOCK_PERIODIC_MODE = 0, /* 阻塞周期读取模式 */
    BMI088_BLOCK_TRIGGER_MODE,      /* EXTI中断触发读取模式 */
} BMI088_Work_Mode_e;

typedef enum
{
    BMI088_CALIBRATE_ONLINE_MODE = 0, /* 上电在线静止标定 */
    BMI088_LOAD_PRE_CALI_MODE,        /* 加载预设标定参数 */
} BMI088_Calibrate_Mode_e;

#pragma pack(1)
typedef struct
{
    float gyro[3];     /* [rad/s] 三轴角速度 */
    float acc[3];      /* [m/s^2] 三轴加速度 */
    float temperature; /* [degC]  芯片温度 */
} BMI088_Data_t;
#pragma pack()

typedef struct
{
    BMI088_Work_Mode_e work_mode;
    BMI088_Calibrate_Mode_e cali_mode;

    SPIInstance *spi_gyro;
    SPIInstance *spi_acc;
    GPIOInstance *gyro_int;
    GPIOInstance *acc_int;

    float gyro[3];
    float acc[3];
    float temperature;

    float gyro_offset[3];
    float gNorm;
    float acc_coef;

    float BMI088_ACCEL_SEN;
    float BMI088_GYRO_SEN;

    uint32_t bias_dwt_cnt;

    struct
    {
        uint8_t gyro : 1;
        uint8_t acc : 1;
        uint8_t temp : 1;
        uint8_t gyro_overrun : 1;
        uint8_t acc_overrun : 1;
        uint8_t temp_overrun : 1;
        uint8_t imu_ready : 1;
    } update_flag;
} BMI088Instance;

/* F103无空闲加热PWM,仅保留SPI与可选EXTI配置 */
typedef struct
{
    BMI088_Work_Mode_e work_mode;
    BMI088_Calibrate_Mode_e cali_mode;
    SPI_Init_Config_s spi_gyro_config;
    SPI_Init_Config_s spi_acc_config;
    GPIO_Init_Config_s gyro_int_config;
    GPIO_Init_Config_s acc_int_config;
} BMI088_Init_Config_s;

BMI088Instance *BMI088Register(BMI088_Init_Config_s *config);
uint8_t BMI088Acquire(BMI088Instance *bmi088, BMI088_Data_t *data_store);
void BMI088CalibrateIMU(BMI088Instance *_bmi088);

#endif /* __BMI088_H__ */
