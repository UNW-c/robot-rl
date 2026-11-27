#ifndef BSP_IIC_H
#define BSP_IIC_H

#include "i2c.h"
#include "stdint.h"

#define IIC_DEVICE_CNT 2U   /* robot_mcu开启I2C1与I2C2 */
#define MX_IIC_SLAVE_CNT 8U /* 最大从机实例数 */

typedef enum
{
    IIC_BLOCK_MODE = 0,
    IIC_IT_MODE,
    IIC_DMA_MODE,
} IIC_Work_Mode_e;

typedef enum
{
    IIC_READ_MEM = 0,
    IIC_WRITE_MEM,
} IIC_Mem_Mode_e;

typedef enum
{
    IIC_SEQ_RELEASE,
    IIC_SEQ_HOLDON = 0,
} IIC_Seq_Mode_e;

typedef struct iic_temp_s
{
    I2C_HandleTypeDef *handle;
    uint8_t dev_address;

    IIC_Work_Mode_e work_mode;
    uint8_t *rx_buffer;
    uint8_t rx_len;
    void (*callback)(struct iic_temp_s *);

    void *id;
} IICInstance;

typedef struct
{
    I2C_HandleTypeDef *handle;
    uint8_t dev_address; /* 7位地址,无需预先左移 */
    IIC_Work_Mode_e work_mode;
    void (*callback)(IICInstance *);
    void *id;
} IIC_Init_Config_s;

IICInstance *IICRegister(IIC_Init_Config_s *conf);
void IICSetMode(IICInstance *iic, IIC_Work_Mode_e mode);
void IICTransmit(IICInstance *iic, uint8_t *data, uint16_t size, IIC_Seq_Mode_e mode);
void IICReceive(IICInstance *iic, uint8_t *data, uint16_t size, IIC_Seq_Mode_e mode);
void IICAccessMem(IICInstance *iic, uint16_t mem_addr, uint8_t *data, uint16_t size, IIC_Mem_Mode_e mode, uint8_t mem8bit_flag);

#endif /* BSP_IIC_H */
