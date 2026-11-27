#ifndef BSP_USART_H
#define BSP_USART_H

#include <stdint.h>
#include "main.h"

#define DEVICE_USART_CNT 1U    /* robot_mcu开启1路USART2 */
#define USART_RXBUFF_LIMIT 256 /* 接收缓冲区上限,单位字节 */

typedef void (*usart_module_callback)(void);

typedef enum
{
    USART_TRANSFER_NONE = 0,
    USART_TRANSFER_BLOCKING,
    USART_TRANSFER_IT,
    USART_TRANSFER_DMA,
} USART_TRANSFER_MODE;

typedef struct
{
    uint8_t recv_buff[USART_RXBUFF_LIMIT]; /* 接收缓存 */
    uint8_t recv_buff_size;                /* 模块接收一包数据的大小 */
    UART_HandleTypeDef *usart_handle;      /* 对应HAL UART句柄 */
    usart_module_callback module_callback; /* 接收解析回调 */
} USARTInstance;

typedef struct
{
    uint8_t recv_buff_size;                /* 模块接收一包数据的大小 */
    UART_HandleTypeDef *usart_handle;      /* 对应HAL UART句柄 */
    usart_module_callback module_callback; /* 接收解析回调 */
} USART_Init_Config_s;

USARTInstance *USARTRegister(USART_Init_Config_s *init_config);
void USARTServiceInit(USARTInstance *_instance);
void USARTSend(USARTInstance *_instance, uint8_t *send_buf, uint16_t send_size, USART_TRANSFER_MODE mode);
uint8_t USARTIsReady(USARTInstance *_instance);

#endif /* BSP_USART_H */
