#include "daemon.h"
#include "bsp_log.h"
#include <stdlib.h>

static DaemonInstance *daemon_instances[DAEMON_MX_CNT] = {NULL};
static uint8_t idx = 0;

DaemonInstance *DaemonRegister(Daemon_Init_Config_s *config)
{
    if (config == NULL)
        return NULL;

    if (idx >= DAEMON_MX_CNT)
    {
        while (1)
            LOGERROR("[daemon] instance exceeded MAX (%u)", DAEMON_MX_CNT);
    }

    DaemonInstance *instance = (DaemonInstance *)malloc(sizeof(DaemonInstance));
    if (instance == NULL)
        return NULL;
    memset(instance, 0, sizeof(DaemonInstance));

    instance->owner_id = config->owner_id;
    instance->reload_count = (config->reload_count == 0U) ? 100U : config->reload_count;
    instance->callback = config->callback;
    instance->temp_count = (config->init_count == 0U) ? instance->reload_count : config->init_count;

    daemon_instances[idx++] = instance;
    return instance;
}

void DaemonReload(DaemonInstance *instance)
{
    if (instance != NULL)
        instance->temp_count = instance->reload_count;
}

uint8_t DaemonIsOnline(DaemonInstance *instance)
{
    if (instance == NULL)
        return 0U;
    return (instance->temp_count > 0U) ? 1U : 0U;
}

void DaemonTask(void)
{
    for (size_t i = 0; i < idx; ++i)
    {
        DaemonInstance *dins = daemon_instances[i];
        if (dins->temp_count > 0U)
            dins->temp_count--;
        else if (dins->callback != NULL)
            dins->callback(dins->owner_id);
    }
}
