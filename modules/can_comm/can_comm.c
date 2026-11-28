#include "can_comm.h"
#include <stdlib.h>
#include <string.h>
#include "crc8.h"
#include "bsp_log.h"

static uint8_t can_comm_idx = 0U;

static void CANCommResetRx(CANCommInstance *ins)
{
    if (ins == NULL)
    {
        return;
    }
    if (ins->cur_recv_len > 0U && ins->cur_recv_len <= sizeof(ins->raw_recvbuf))
    {
        memset(ins->raw_recvbuf, 0, ins->cur_recv_len);
    }
    ins->recv_state = 0U;
    ins->cur_recv_len = 0U;
}

static void CANCommRxCallback(CANInstance *_instance)
{
    if (_instance == NULL || _instance->id == NULL)
    {
        return;
    }

    CANCommInstance *comm = (CANCommInstance *)_instance->id;
    if (comm->recv_data_len == 0U || _instance->rx_len == 0U)
    {
        return;
    }

    /* 首包检测: 匹配帧头与固定载荷长度 */
    if (comm->recv_state == 0U && _instance->rx_len >= 2U &&
        _instance->rx_buff[0] == CAN_COMM_HEADER)
    {
        if (_instance->rx_buff[1] == comm->recv_data_len)
        {
            comm->recv_state = 1U;
        }
        else
        {
            comm->rx_err_cnt++;
            return;
        }
    }

    if (comm->recv_state == 0U)
    {
        return;
    }

    if ((uint16_t)comm->cur_recv_len + (uint16_t)_instance->rx_len > (uint16_t)comm->recv_buf_len)
    {
        comm->rx_err_cnt++;
        CANCommResetRx(comm);
        return;
    }

    memcpy(comm->raw_recvbuf + comm->cur_recv_len, _instance->rx_buff, _instance->rx_len);
    comm->cur_recv_len = (uint8_t)(comm->cur_recv_len + _instance->rx_len);

    if (comm->cur_recv_len == comm->recv_buf_len)
    {
        uint8_t tail_byte = comm->raw_recvbuf[comm->recv_buf_len - 1U];
        uint8_t crc_byte = comm->raw_recvbuf[comm->recv_buf_len - 2U];
        uint8_t calc_crc = crc_8(comm->raw_recvbuf + 2U, comm->recv_data_len);

        if (tail_byte == CAN_COMM_TAIL && crc_byte == calc_crc)
        {
            memcpy(comm->unpacked_recv_data, comm->raw_recvbuf + 2U, comm->recv_data_len);
            comm->update_flag = 1U;
            comm->rx_ok_cnt++;
            if (comm->comm_daemon != NULL)
            {
                DaemonReload(comm->comm_daemon);
            }
        }
        else
        {
            comm->rx_err_cnt++;
        }

        CANCommResetRx(comm);
    }
}

static void CANCommLostCallback(void *cancomm)
{
    CANCommInstance *comm = (CANCommInstance *)cancomm;
    if (comm == NULL)
    {
        return;
    }

    CANCommResetRx(comm);
    if (comm->can_ins != NULL)
    {
        LOGWARNING("[can_comm] rx_id=0x%03lX offline, rx state reset",
                   (unsigned long)comm->can_ins->rx_id);
    }
}

CANCommInstance *CANCommInit(CANComm_Init_Config_s *comm_config)
{
    if (comm_config == NULL || comm_config->can_config.can_handle == NULL)
    {
        LOGERROR("[can_comm] invalid init config");
        return NULL;
    }

    if (can_comm_idx >= MX_CAN_COMM_COUNT)
    {
        LOGERROR("[can_comm] instance count exceeded max (%u)", (unsigned)MX_CAN_COMM_COUNT);
        return NULL;
    }

    if (comm_config->send_data_len > CAN_COMM_MAX_BUFFSIZE ||
        comm_config->recv_data_len > CAN_COMM_MAX_BUFFSIZE ||
        (comm_config->send_data_len == 0U && comm_config->recv_data_len == 0U))
    {
        LOGERROR("[can_comm] invalid data len (tx=%u, rx=%u)",
                 (unsigned)comm_config->send_data_len, (unsigned)comm_config->recv_data_len);
        return NULL;
    }

    CANCommInstance *ins = (CANCommInstance *)malloc(sizeof(CANCommInstance));
    if (ins == NULL)
    {
        LOGERROR("[can_comm] malloc failed");
        return NULL;
    }
    memset(ins, 0, sizeof(CANCommInstance));

    ins->recv_data_len = comm_config->recv_data_len;
    ins->recv_buf_len = (comm_config->recv_data_len > 0U)
                            ? (uint8_t)(comm_config->recv_data_len + CAN_COMM_OFFSET_BYTES)
                            : 0U;

    ins->send_data_len = comm_config->send_data_len;
    ins->send_buf_len = (comm_config->send_data_len > 0U)
                            ? (uint8_t)(comm_config->send_data_len + CAN_COMM_OFFSET_BYTES)
                            : 0U;

    if (ins->send_data_len > 0U)
    {
        ins->raw_sendbuf[0] = CAN_COMM_HEADER;
        ins->raw_sendbuf[1] = ins->send_data_len;
        ins->raw_sendbuf[ins->send_buf_len - 1U] = CAN_COMM_TAIL;
    }

    CAN_Init_Config_s can_cfg = comm_config->can_config;
    can_cfg.id = ins;
    can_cfg.can_module_callback = (ins->recv_data_len > 0U) ? CANCommRxCallback : NULL;

    ins->can_ins = CANRegister(&can_cfg);
    if (ins->can_ins == NULL)
    {
        LOGERROR("[can_comm] CANRegister failed");
        free(ins);
        return NULL;
    }

    if (ins->recv_data_len > 0U && comm_config->daemon_count > 0U)
    {
        Daemon_Init_Config_s daemon_config = {
            .callback = CANCommLostCallback,
            .owner_id = (void *)ins,
            .reload_count = comm_config->daemon_count,
            .init_count = comm_config->daemon_count,
        };
        ins->comm_daemon = DaemonRegister(&daemon_config);
    }

    can_comm_idx++;
    return ins;
}

uint8_t CANCommSend(CANCommInstance *instance, const uint8_t *data)
{
    if (instance == NULL || data == NULL || instance->can_ins == NULL || instance->send_data_len == 0U)
    {
        return 0U;
    }

    memcpy(instance->raw_sendbuf + 2U, data, instance->send_data_len);
    instance->raw_sendbuf[2U + instance->send_data_len] = crc_8(data, instance->send_data_len);

    for (uint8_t offset = 0U; offset < instance->send_buf_len; offset = (uint8_t)(offset + 8U))
    {
        uint8_t remain = (uint8_t)(instance->send_buf_len - offset);
        uint8_t send_len = (remain >= 8U) ? 8U : remain;

        CANSetDLC(instance->can_ins, send_len);
        memcpy(instance->can_ins->tx_buff, instance->raw_sendbuf + offset, send_len);
        if (!CANTransmit(instance->can_ins, CAN_COMM_TX_TIMEOUT_MS))
        {
            return 0U;
        }
    }

    return 1U;
}

void *CANCommGet(CANCommInstance *instance)
{
    if (instance == NULL)
    {
        return NULL;
    }
    instance->update_flag = 0U;
    return instance->unpacked_recv_data;
}

uint8_t CANCommIsUpdated(const CANCommInstance *instance)
{
    if (instance == NULL)
    {
        return 0U;
    }
    return instance->update_flag;
}

uint8_t CANCommIsOnline(const CANCommInstance *instance)
{
    if (instance == NULL || instance->comm_daemon == NULL)
    {
        return 0U;
    }
    return DaemonIsOnline(instance->comm_daemon);
}
