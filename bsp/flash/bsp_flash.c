#include "bsp_flash.h"
#include "main.h"
#include <string.h>

static uint32_t get_page_base_address(uint32_t address)
{
    if (address < FLASH_START_ADDR)
        return FLASH_START_ADDR;
    if (address >= FLASH_END_ADDR)
        return FLASH_END_ADDR - BSP_FLASH_PAGE_SIZE;
    return address & ~(BSP_FLASH_PAGE_SIZE - 1U);
}

void flash_erase_address(uint32_t address, uint16_t len)
{
    FLASH_EraseInitTypeDef flash_erase = {0};
    uint32_t page_error = 0;

    flash_erase.TypeErase = FLASH_TYPEERASE_PAGES;
    flash_erase.Banks = FLASH_BANK_1;
    flash_erase.PageAddress = get_page_base_address(address);
    flash_erase.NbPages = len;

    HAL_FLASH_Unlock();
    HAL_FLASHEx_Erase(&flash_erase, &page_error);
    HAL_FLASH_Lock();
}

int8_t flash_write_single_address(uint32_t start_address, uint32_t *buf, uint32_t len)
{
    uint32_t uw_address = start_address;
    uint32_t end_address = get_next_flash_address(start_address);
    uint32_t *data_buf = buf;
    uint32_t data_len = 0;

    HAL_FLASH_Unlock();

    while ((uw_address + 4U) <= end_address && data_len < len)
    {
        if (HAL_FLASH_Program(FLASH_TYPEPROGRAM_WORD, uw_address, *data_buf) == HAL_OK)
        {
            uw_address += 4U;
            data_buf++;
            data_len++;
        }
        else
        {
            HAL_FLASH_Lock();
            return -1;
        }
    }

    HAL_FLASH_Lock();
    return (data_len == len) ? 0 : -1;
}

int8_t flash_write_muli_address(uint32_t start_address, uint32_t end_address, uint32_t *buf, uint32_t len)
{
    uint32_t uw_address = start_address;
    uint32_t *data_buf = buf;
    uint32_t data_len = 0;

    if (end_address > FLASH_END_ADDR)
        end_address = FLASH_END_ADDR;

    HAL_FLASH_Unlock();

    while ((uw_address + 4U) <= end_address && data_len < len)
    {
        if (HAL_FLASH_Program(FLASH_TYPEPROGRAM_WORD, uw_address, *data_buf) == HAL_OK)
        {
            uw_address += 4U;
            data_buf++;
            data_len++;
        }
        else
        {
            HAL_FLASH_Lock();
            return -1;
        }
    }

    HAL_FLASH_Lock();
    return (data_len == len) ? 0 : -1;
}

void flash_read(uint32_t address, uint32_t *buf, uint32_t len)
{
    memcpy(buf, (const void *)address, len * 4U);
}

uint32_t get_next_flash_address(uint32_t address)
{
    uint32_t page_base = get_page_base_address(address);
    uint32_t next_addr = page_base + BSP_FLASH_PAGE_SIZE;
    if (next_addr > FLASH_END_ADDR)
        next_addr = FLASH_END_ADDR;
    return next_addr;
}
