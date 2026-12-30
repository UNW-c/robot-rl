#include "bmi088_regNdef.h"
#include "bmi088.h"
#include "bsp_dwt.h"
#include "bsp_log.h"
#include "cmsis_os.h"
#include "user_lib.h"
#include <math.h>
#include <string.h>

#define BMI088REG 0
#define BMI088DATA 1
#define BMI088ERROR 2

#define BMI088_PRE_CALI_GYRO_X_OFFSET 0.0f
#define BMI088_PRE_CALI_GYRO_Y_OFFSET 0.0f
#define BMI088_PRE_CALI_GYRO_Z_OFFSET 0.0f
#define BMI088_PRE_CALI_G_NORM 9.805f

static uint8_t BMI088_Accel_Init_Table[BMI088_WRITE_ACCEL_REG_NUM][3] = {
    {BMI088_ACC_PWR_CTRL, BMI088_ACC_ENABLE_ACC_ON, BMI088_ACC_PWR_CTRL_ERROR},
    {BMI088_ACC_PWR_CONF, BMI088_ACC_PWR_ACTIVE_MODE, BMI088_ACC_PWR_CONF_ERROR},
    {BMI088_ACC_CONF, BMI088_ACC_NORMAL | BMI088_ACC_800_HZ | BMI088_ACC_CONF_MUST_Set, BMI088_ACC_CONF_ERROR},
    {BMI088_ACC_RANGE, BMI088_ACC_RANGE_6G, BMI088_ACC_RANGE_ERROR},
    {BMI088_INT1_IO_CTRL, BMI088_ACC_INT1_IO_ENABLE | BMI088_ACC_INT1_GPIO_PP | BMI088_ACC_INT1_GPIO_LOW, BMI088_INT1_IO_CTRL_ERROR},
    {BMI088_INT_MAP_DATA, BMI088_ACC_INT1_DRDY_INTERRUPT, BMI088_INT_MAP_DATA_ERROR},
};

static uint8_t BMI088_Gyro_Init_Table[BMI088_WRITE_GYRO_REG_NUM][3] = {
    {BMI088_GYRO_RANGE, BMI088_GYRO_2000, BMI088_GYRO_RANGE_ERROR},
    {BMI088_GYRO_BANDWIDTH, BMI088_GYRO_1000_116_HZ | BMI088_GYRO_BANDWIDTH_MUST_Set, BMI088_GYRO_BANDWIDTH_ERROR},
    {BMI088_GYRO_LPM1, BMI088_GYRO_NORMAL_MODE, BMI088_GYRO_LPM1_ERROR},
    {BMI088_GYRO_CTRL, BMI088_DRDY_ON, BMI088_GYRO_CTRL_ERROR},
    {BMI088_GYRO_INT3_INT4_IO_CONF, BMI088_GYRO_INT3_GPIO_PP | BMI088_GYRO_INT3_GPIO_LOW, BMI088_GYRO_INT3_INT4_IO_CONF_ERROR},
    {BMI088_GYRO_INT3_INT4_IO_MAP, BMI088_GYRO_DRDY_IO_INT3, BMI088_GYRO_INT3_INT4_IO_MAP_ERROR},
};

static void BMI088AccelRead(BMI088Instance *bmi088, uint8_t reg, uint8_t *dataptr, uint8_t len)
{
    if (len > 6U)
        while (1)
            ;

    uint8_t tx[8] = {0};
    uint8_t rx[8] = {0};
    tx[0] = (uint8_t)(0x80U | reg);
    SPITransRecv(bmi088->spi_acc, rx, tx, (uint8_t)(len + 2U));
    memcpy(dataptr, rx + 2, len);
}

static void BMI088GyroRead(BMI088Instance *bmi088, uint8_t reg, uint8_t *dataptr, uint8_t len)
{
    if (len > 6U)
        while (1)
            ;

    uint8_t tx[7] = {0};
    uint8_t rx[7] = {0};
    tx[0] = (uint8_t)(0x80U | reg);
    SPITransRecv(bmi088->spi_gyro, rx, tx, (uint8_t)(len + 1U));
    memcpy(dataptr, rx + 1, len);
}

static void BMI088AccelWriteSingleReg(BMI088Instance *bmi088, uint8_t reg, uint8_t data)
{
    uint8_t tx[2] = {reg, data};
    SPITransmit(bmi088->spi_acc, tx, 2U);
}

static void BMI088GyroWriteSingleReg(BMI088Instance *bmi088, uint8_t reg, uint8_t data)
{
    uint8_t tx[2] = {reg, data};
    SPITransmit(bmi088->spi_gyro, tx, 2U);
}

typedef struct
{
    uint8_t id, error, reg, expected, actual;
} BMI088InitDiag;

static volatile BMI088InitDiag acc_diag, gyro_diag;
static volatile uint32_t imu_attempts;
static volatile uint8_t acc_first_id;
static volatile uint8_t gyro_before_reset, gyro_after_reset, gyro_cs_low, gyro_cs_high;

static void LogInitDiag(const char *name, const volatile BMI088InitDiag *diag)
{
    LOGINFO("[bmi088] %s id=0x%02X err=0x%02X reg=0x%02X expect=0x%02X got=0x%02X",
            name, (unsigned)diag->id, (unsigned)diag->error, (unsigned)diag->reg,
            (unsigned)diag->expected, (unsigned)diag->actual);
}

static uint8_t BMI088AccelInit(BMI088Instance *bmi088)
{
    uint8_t whoami_check = 0;

    /* 加速度计上电默认I2C模式,需要CS上升沿切换到SPI模式 */
    BMI088AccelRead(bmi088, BMI088_ACC_CHIP_ID, &whoami_check, 1U);
    DWT_Delay(0.001f);

    BMI088AccelWriteSingleReg(bmi088, BMI088_ACC_SOFTRESET, BMI088_ACC_SOFTRESET_VALUE);
    DWT_Delay((float)BMI088_LONG_DELAY_TIME / 1000.0f);

    BMI088AccelRead(bmi088, BMI088_ACC_CHIP_ID, &whoami_check, 1U);
    /* 软复位后先用独立的片选上升沿选中 SPI，再读取有效 ID。 */
    acc_first_id = whoami_check;
    DWT_Delay(0.001f);
    BMI088AccelRead(bmi088, BMI088_ACC_CHIP_ID, &whoami_check, 1U);
    acc_diag = (BMI088InitDiag){whoami_check, 0, BMI088_ACC_CHIP_ID, BMI088_ACC_CHIP_ID_VALUE, whoami_check};
    if (whoami_check != BMI088_ACC_CHIP_ID_VALUE)
        return BMI088_NO_SENSOR;
    DWT_Delay(0.001f);

    uint8_t error = BMI088_NO_ERROR;
    for (uint8_t i = 0; i < (uint8_t)(sizeof(BMI088_Accel_Init_Table) / sizeof(BMI088_Accel_Init_Table[0])); i++)
    {
        uint8_t reg = BMI088_Accel_Init_Table[i][BMI088REG];
        uint8_t data = BMI088_Accel_Init_Table[i][BMI088DATA];
        BMI088AccelWriteSingleReg(bmi088, reg, data);
        DWT_Delay(0.010f);
        BMI088AccelRead(bmi088, reg, &data, 1U);
        DWT_Delay(0.010f);
        if (data != BMI088_Accel_Init_Table[i][BMI088DATA])
        {
            if (!error)
                acc_diag = (BMI088InitDiag){whoami_check, 0, reg, BMI088_Accel_Init_Table[i][BMI088DATA], data};
            error |= BMI088_Accel_Init_Table[i][BMI088ERROR];
        }
    }
    return error;
}

static uint8_t BMI088GyroInit(BMI088Instance *bmi088)
{
    uint8_t whoami_check = 0;
    SPIInstance *gyro = bmi088->spi_gyro;
    /* Probe the chip-select levels at the MCU before the blocking ID reads. */
    HAL_GPIO_WritePin(gyro->GPIOx, gyro->cs_pin, GPIO_PIN_RESET);
    DWT_Delay(0.00001f);
    gyro_cs_low = HAL_GPIO_ReadPin(gyro->GPIOx, gyro->cs_pin);
    HAL_GPIO_WritePin(gyro->GPIOx, gyro->cs_pin, GPIO_PIN_SET);
    DWT_Delay(0.00001f);
    gyro_cs_high = HAL_GPIO_ReadPin(gyro->GPIOx, gyro->cs_pin);
    BMI088GyroRead(bmi088, BMI088_GYRO_CHIP_ID, &whoami_check, 1U);
    gyro_before_reset = whoami_check;
    BMI088GyroWriteSingleReg(bmi088, BMI088_GYRO_SOFTRESET, BMI088_GYRO_SOFTRESET_VALUE);
    DWT_Delay((float)BMI088_LONG_DELAY_TIME / 1000.0f);

    BMI088GyroRead(bmi088, BMI088_GYRO_CHIP_ID, &whoami_check, 1U);
    gyro_after_reset = whoami_check;
    DWT_Delay(0.001f);
    BMI088GyroRead(bmi088, BMI088_GYRO_CHIP_ID, &whoami_check, 1U);
    gyro_diag = (BMI088InitDiag){whoami_check, 0, BMI088_GYRO_CHIP_ID, BMI088_GYRO_CHIP_ID_VALUE, whoami_check};
    if (whoami_check != BMI088_GYRO_CHIP_ID_VALUE)
        return BMI088_NO_SENSOR;
    DWT_Delay(0.001f);

    uint8_t error = BMI088_NO_ERROR;
    for (uint8_t i = 0; i < (uint8_t)(sizeof(BMI088_Gyro_Init_Table) / sizeof(BMI088_Gyro_Init_Table[0])); i++)
    {
        uint8_t reg = BMI088_Gyro_Init_Table[i][BMI088REG];
        uint8_t data = BMI088_Gyro_Init_Table[i][BMI088DATA];
        BMI088GyroWriteSingleReg(bmi088, reg, data);
        DWT_Delay(0.001f);
        BMI088GyroRead(bmi088, reg, &data, 1U);
        DWT_Delay(0.001f);
        if (data != BMI088_Gyro_Init_Table[i][BMI088DATA])
        {
            if (!error)
                gyro_diag = (BMI088InitDiag){whoami_check, 0, reg, BMI088_Gyro_Init_Table[i][BMI088DATA], data};
            error |= BMI088_Gyro_Init_Table[i][BMI088ERROR];
        }
    }
    return error;
}

static void BMI088AccSPIFinishCallback(SPIInstance *spi)
{
    (void)spi;
}

static void BMI088GyroSPIFinishCallback(SPIInstance *spi)
{
    (void)spi;
}

static void BMI088AccINTCallback(GPIOInstance *gpio)
{
    BMI088Instance *bmi088 = (BMI088Instance *)(gpio->id);
    uint8_t buf[6] = {0};
    bmi088->update_flag.imu_ready = 1U;
    bmi088->update_flag.acc = 1U;
    BMI088AccelRead(bmi088, BMI088_ACCEL_XOUT_L, buf, 6U);
    for (uint8_t i = 0; i < 3U; i++)
        bmi088->acc[i] = bmi088->acc_coef * (float)(int16_t)(((uint16_t)buf[2U * i + 1U] << 8) | buf[2U * i]);
}

static void BMI088GyroINTCallback(GPIOInstance *gpio)
{
    BMI088Instance *bmi088 = (BMI088Instance *)(gpio->id);
    uint8_t buf[6] = {0};
    bmi088->update_flag.imu_ready = 1U;
    bmi088->update_flag.gyro = 1U;
    BMI088GyroRead(bmi088, BMI088_GYRO_X_L, buf, 6U);
    for (uint8_t i = 0; i < 3U; i++)
        bmi088->gyro[i] = bmi088->BMI088_GYRO_SEN * (float)(int16_t)(((uint16_t)buf[2U * i + 1U] << 8) | buf[2U * i]) - bmi088->gyro_offset[i];
}

uint8_t BMI088Acquire(BMI088Instance *bmi088, BMI088_Data_t *data_store)
{
    if (bmi088 == NULL || data_store == NULL)
        return 0U;

    if (bmi088->work_mode == BMI088_BLOCK_PERIODIC_MODE)
    {
        uint8_t buf[6] = {0};
        BMI088AccelRead(bmi088, BMI088_ACCEL_XOUT_L, buf, 6U);
        for (uint8_t i = 0; i < 3U; i++)
            data_store->acc[i] = bmi088->acc_coef * (float)(int16_t)(((uint16_t)buf[2U * i + 1U] << 8) | buf[2U * i]);

        BMI088GyroRead(bmi088, BMI088_GYRO_X_L, buf, 6U);
        for (uint8_t i = 0; i < 3U; i++)
            data_store->gyro[i] = bmi088->BMI088_GYRO_SEN * (float)(int16_t)(((uint16_t)buf[2U * i + 1U] << 8) | buf[2U * i]) - bmi088->gyro_offset[i];

        BMI088AccelRead(bmi088, BMI088_TEMP_M, buf, 2U);
        int16_t raw_temp = (int16_t)(((uint16_t)buf[0] << 3) | ((uint16_t)buf[1] >> 5));
        if (raw_temp > 1023)
            raw_temp -= 2048;
        data_store->temperature = (float)raw_temp * BMI088_TEMP_FACTOR + BMI088_TEMP_OFFSET;

        return 1U;
    }

    if (bmi088->work_mode == BMI088_BLOCK_TRIGGER_MODE && bmi088->update_flag.imu_ready == 1U)
    {
        if (bmi088->update_flag.acc == 1U)
        {
            memcpy(data_store->acc, bmi088->acc, 3U * sizeof(float));
            bmi088->update_flag.acc = 0U;
            bmi088->update_flag.imu_ready = 0U;
        }
        if (bmi088->update_flag.gyro == 1U)
        {
            memcpy(data_store->gyro, bmi088->gyro, 3U * sizeof(float));
            bmi088->update_flag.gyro = 0U;
            bmi088->update_flag.imu_ready = 0U;
        }
        return 1U;
    }

    return 0U;
}

void BMI088CalibrateIMU(BMI088Instance *_bmi088)
{
    _bmi088->BMI088_ACCEL_SEN = BMI088_ACCEL_6G_SEN;
    _bmi088->BMI088_GYRO_SEN = BMI088_GYRO_2000_SEN;
    _bmi088->acc_coef = BMI088_ACCEL_6G_SEN;

    if (_bmi088->cali_mode == BMI088_CALIBRATE_ONLINE_MODE)
    {
        float startTime = DWT_GetTimeline_s();
        uint16_t cali_times = 6000U;
        float gyroMax[3] = {0}, gyroMin[3] = {0};
        float gNormTemp = 0.0f, gNormMax = 0.0f, gNormMin = 0.0f;
        float gyroDiff[3] = {0}, gNormDiff = 0.0f;
        BMI088_Data_t raw_data = {0};

        do
        {
            if (DWT_GetTimeline_s() - startTime > 12.01f)
            {
                LOGWARNING("[bmi088] online calibrate timeout, fallback to pre-cali");
                _bmi088->cali_mode = BMI088_LOAD_PRE_CALI_MODE;
                break;
            }

            DWT_Delay(0.0005f);
            _bmi088->gNorm = 0.0f;
            /* BMI088Acquire subtracts gyro_offset; publish only the final mean. */
            float gyro_sum[3] = {0};
            for (uint8_t i = 0; i < 3U; i++)
                _bmi088->gyro_offset[i] = 0.0f;

            for (uint16_t i = 0; i < cali_times; ++i)
            {
                BMI088Acquire(_bmi088, &raw_data);
                gNormTemp = NormOf3d(raw_data.acc);
                _bmi088->gNorm += gNormTemp;
                for (uint8_t ii = 0; ii < 3U; ii++)
                    gyro_sum[ii] += raw_data.gyro[ii];

                if (i == 0U)
                {
                    gNormMax = gNormMin = gNormTemp;
                    for (uint8_t j = 0; j < 3U; ++j)
                    {
                        gyroMax[j] = raw_data.gyro[j];
                        gyroMin[j] = raw_data.gyro[j];
                    }
                }
                else
                {
                    if (gNormTemp > gNormMax)
                        gNormMax = gNormTemp;
                    if (gNormTemp < gNormMin)
                        gNormMin = gNormTemp;
                    for (uint8_t j = 0; j < 3U; ++j)
                    {
                        if (raw_data.gyro[j] > gyroMax[j])
                            gyroMax[j] = raw_data.gyro[j];
                        if (raw_data.gyro[j] < gyroMin[j])
                            gyroMin[j] = raw_data.gyro[j];
                    }
                }

                gNormDiff = gNormMax - gNormMin;
                for (uint8_t j = 0; j < 3U; ++j)
                    gyroDiff[j] = gyroMax[j] - gyroMin[j];

                if (gNormDiff > 0.5f ||
                    gyroDiff[0] > 0.15f ||
                    gyroDiff[1] > 0.15f ||
                    gyroDiff[2] > 0.15f)
                    break;

                DWT_Delay(0.0005f);
            }

            _bmi088->gNorm /= (float)cali_times;
            for (uint8_t i = 0; i < 3U; ++i)
                _bmi088->gyro_offset[i] = gyro_sum[i] / (float)cali_times;
            _bmi088->temperature = raw_data.temperature;
        } while (gNormDiff > 0.5f ||
                 fabsf(_bmi088->gNorm - 9.8f) > 0.5f ||
                 gyroDiff[0] > 0.15f ||
                 gyroDiff[1] > 0.15f ||
                 gyroDiff[2] > 0.15f ||
                 fabsf(_bmi088->gyro_offset[0]) > 0.01f ||
                 fabsf(_bmi088->gyro_offset[1]) > 0.01f ||
                 fabsf(_bmi088->gyro_offset[2]) > 0.01f);
    }

    if (_bmi088->cali_mode == BMI088_LOAD_PRE_CALI_MODE)
    {
        _bmi088->gyro_offset[0] = BMI088_PRE_CALI_GYRO_X_OFFSET;
        _bmi088->gyro_offset[1] = BMI088_PRE_CALI_GYRO_Y_OFFSET;
        _bmi088->gyro_offset[2] = BMI088_PRE_CALI_GYRO_Z_OFFSET;
        _bmi088->gNorm = BMI088_PRE_CALI_G_NORM;
    }

    if (_bmi088->gNorm > 1e-3f)
        _bmi088->acc_coef *= 9.805f / _bmi088->gNorm;
}

BMI088Instance *BMI088Register(BMI088_Init_Config_s *config)
{
    if (config == NULL)
        return NULL;

    BMI088Instance *bmi088_instance = (BMI088Instance *)zmalloc(sizeof(BMI088Instance));
    if (bmi088_instance == NULL)
        return NULL;

    config->acc_int_config.id =
        config->gyro_int_config.id =
            config->spi_acc_config.id =
                config->spi_gyro_config.id = bmi088_instance;

    config->spi_acc_config.spi_work_mode = SPI_BLOCK_MODE;
    config->spi_gyro_config.spi_work_mode = SPI_BLOCK_MODE;

    bmi088_instance->spi_acc = SPIRegister(&config->spi_acc_config);
    bmi088_instance->spi_gyro = SPIRegister(&config->spi_gyro_config);
    bmi088_instance->cali_mode = config->cali_mode;

    const uint32_t retry_ms = 1000U;
    for (;;)
    {
        acc_diag.error = BMI088AccelInit(bmi088_instance);
        gyro_diag.error = BMI088GyroInit(bmi088_instance);
        ++imu_attempts;
        LogInitDiag("acc", &acc_diag);
        LogInitDiag("gyro", &gyro_diag);
        if (acc_diag.error == BMI088_NO_ERROR && gyro_diag.error == BMI088_NO_ERROR)
            break;
        osDelay(retry_ms);
    }

    bmi088_instance->work_mode = BMI088_BLOCK_PERIODIC_MODE;
    BMI088CalibrateIMU(bmi088_instance);
    bmi088_instance->work_mode = config->work_mode;

    if (config->work_mode == BMI088_BLOCK_TRIGGER_MODE)
    {
        bmi088_instance->spi_acc->spi_work_mode = SPI_DMA_MODE;
        bmi088_instance->spi_gyro->spi_work_mode = SPI_DMA_MODE;
        bmi088_instance->spi_acc->callback = BMI088AccSPIFinishCallback;
        bmi088_instance->spi_gyro->callback = BMI088GyroSPIFinishCallback;

        bmi088_instance->acc_int = GPIORegister(&config->acc_int_config);
        bmi088_instance->gyro_int = GPIORegister(&config->gyro_int_config);
        bmi088_instance->acc_int->gpio_model_callback = BMI088AccINTCallback;
        bmi088_instance->gyro_int->gpio_model_callback = BMI088GyroINTCallback;
    }

    LOGINFO("[bmi088] BMI088 registered");
    return bmi088_instance;
}
