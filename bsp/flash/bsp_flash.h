#ifndef _BSP_FLASH_H
#define _BSP_FLASH_H

#include "main.h"

/* STM32F103C8Tx Medium-Density Flash: 64KB = 64 Pages * 1KB (来源: STM32F103XX_FLASH.ld) */
#define FLASH_START_ADDR ((uint32_t)0x08000000U)
#define FLASH_END_ADDR   ((uint32_t)0x08010000U)
#define BSP_FLASH_PAGE_SIZE ((uint32_t)FLASH_PAGE_SIZE) /* 1024 bytes */

/* 常用末尾用户数据页基址(第60~63页,用于参数存储) */
#define ADDR_FLASH_PAGE_60 ((uint32_t)0x0800F000U)
#define ADDR_FLASH_PAGE_61 ((uint32_t)0x0800F400U)
#define ADDR_FLASH_PAGE_62 ((uint32_t)0x0800F800U)
#define ADDR_FLASH_PAGE_63 ((uint32_t)0x0800FC00U)

/**
 * @brief 擦除指定地址起的若干Flash页(按1KB页对齐)
 * @param address 起始Flash地址
 * @param len     擦除页数
 */
void flash_erase_address(uint32_t address, uint16_t len);

/**
 * @brief 向单页Flash写入32位字数据
 * @param start_address 起始Flash地址
 * @param buf           数据指针
 * @param len           32位字个数
 * @return int8_t       0成功, -1失败
 */
int8_t flash_write_single_address(uint32_t start_address, uint32_t *buf, uint32_t len);

/**
 * @brief 向多页Flash区间写入32位字数据
 * @param start_address 起始Flash地址
 * @param end_address   结束Flash地址(不含)
 * @param buf           数据指针
 * @param len           32位字个数
 * @return int8_t       0成功, -1失败
 */
int8_t flash_write_muli_address(uint32_t start_address, uint32_t end_address, uint32_t *buf, uint32_t len);

/**
 * @brief 从Flash读取32位字数据
 * @param address Flash起始地址
 * @param buf     输出缓冲区
 * @param len     32位字个数
 */
void flash_read(uint32_t address, uint32_t *buf, uint32_t len);

/**
 * @brief 获取给定地址所在页的下一页起始地址
 * @param address Flash地址
 * @return uint32_t 下一页起始地址(不超过FLASH_END_ADDR)
 */
uint32_t get_next_flash_address(uint32_t address);

#endif /* _BSP_FLASH_H */
