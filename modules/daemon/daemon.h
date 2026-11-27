#ifndef MONITOR_H
#define MONITOR_H

#include <stdint.h>
#include <string.h>

#define DAEMON_MX_CNT 32U

typedef void (*offline_callback)(void *);

typedef struct daemon_ins
{
    uint16_t reload_count;
    offline_callback callback;
    uint16_t temp_count;
    void *owner_id;
} DaemonInstance;

typedef struct
{
    uint16_t reload_count;
    uint16_t init_count;
    offline_callback callback;
    void *owner_id;
} Daemon_Init_Config_s;

DaemonInstance *DaemonRegister(Daemon_Init_Config_s *config);
void DaemonReload(DaemonInstance *instance);
uint8_t DaemonIsOnline(DaemonInstance *instance);
void DaemonTask(void);

#endif /* MONITOR_H */
