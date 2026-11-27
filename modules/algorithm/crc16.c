#include "crc16.h"

static uint8_t crc_tab16_init = 0;
static uint16_t crc_tab16[256];

uint16_t crc_16(const uint8_t *input_str, uint16_t num_bytes)
{
    if (!crc_tab16_init)
        init_crc16_tab();

    uint16_t crc = CRC_START_16;
    const uint8_t *ptr = input_str;
    if (ptr != NULL)
    {
        for (uint16_t a = 0; a < num_bytes; a++)
            crc = (crc >> 8) ^ crc_tab16[(crc ^ (uint16_t)*ptr++) & 0x00FFU];
    }
    return crc;
}

uint16_t crc_modbus(const uint8_t *input_str, uint16_t num_bytes)
{
    if (!crc_tab16_init)
        init_crc16_tab();

    uint16_t crc = CRC_START_MODBUS;
    const uint8_t *ptr = input_str;
    if (ptr != NULL)
    {
        for (uint16_t a = 0; a < num_bytes; a++)
            crc = (crc >> 8) ^ crc_tab16[(crc ^ (uint16_t)*ptr++) & 0x00FFU];
    }
    return crc;
}

uint16_t update_crc_16(uint16_t crc, uint8_t c)
{
    if (!crc_tab16_init)
        init_crc16_tab();
    return (crc >> 8) ^ crc_tab16[(crc ^ (uint16_t)c) & 0x00FFU];
}

void init_crc16_tab(void)
{
    for (uint16_t i = 0; i < 256U; i++)
    {
        uint16_t crc = 0;
        uint16_t c = i;
        for (uint16_t j = 0; j < 8U; j++)
        {
            if ((crc ^ c) & 0x0001U)
                crc = (crc >> 1) ^ CRC_POLY_16;
            else
                crc = crc >> 1;
            c = c >> 1;
        }
        crc_tab16[i] = crc;
    }
    crc_tab16_init = 1;
}
