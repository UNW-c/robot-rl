/* 本文件仅用于 FreeRTOS 任务定义与初始化, 只能被 app/robot.c 包含 */
#ifndef ROBOT_TASK_H
#define ROBOT_TASK_H

#include "FreeRTOS.h"
#include "task.h"
#include "cmsis_os.h"
#include "main.h"
#include "spi.h"

#include "robot.h"
#include "robot_def.h"
#include "robot_cmd.h"
#include "chassis.h"
#include "daemon.h"
#include "bsp_dwt.h"
#include "bsp_log.h"

#if defined(ROBOT_BOARD_MASTER)
#include "ins_task.h"
#define ROBOT_INS_TASK_PERIOD_MS INS_TASK_PERIOD
static volatile uint32_t ins_cost_us, ins_peak_us, ins_overruns, ins_cycles;
static osThreadId insTaskHandle = NULL;
static void StartINSTASK(void const *argument);
#endif

static osThreadId motorTaskHandle = NULL;
static osThreadId robotTaskHandle = NULL;
static osThreadId daemonTaskHandle = NULL;

static void StartMOTORTASK(void const *argument);
static void StartROBOTTASK(void const *argument);
static void StartDAEMONTASK(void const *argument);

/**
 * @brief 创建并启动机器人应用层 FreeRTOS 任务
 */
static void OSTaskInit(void)
{
#if defined(ROBOT_BOARD_MASTER)
    osThreadDef(instask, StartINSTASK, osPriorityAboveNormal, 0, ROBOT_INS_TASK_STACK_WORDS);
    insTaskHandle = osThreadCreate(osThread(instask), NULL);
    if (insTaskHandle == NULL)
    {
        LOGERROR("[rtos] create instask failed (check configTOTAL_HEAP_SIZE)");
    }
#endif

    osThreadDef(motortask, StartMOTORTASK, osPriorityAboveNormal, 0, ROBOT_MOTOR_TASK_STACK_WORDS);
    motorTaskHandle = osThreadCreate(osThread(motortask), NULL);
    if (motorTaskHandle == NULL)
    {
        LOGERROR("[rtos] create motortask failed (check configTOTAL_HEAP_SIZE)");
    }

    osThreadDef(robottask, StartROBOTTASK, osPriorityNormal, 0, ROBOT_CORE_TASK_STACK_WORDS);
    robotTaskHandle = osThreadCreate(osThread(robottask), NULL);
    if (robotTaskHandle == NULL)
    {
        LOGERROR("[rtos] create robottask failed (check configTOTAL_HEAP_SIZE)");
    }

    osThreadDef(daemontask, StartDAEMONTASK, osPriorityBelowNormal, 0, ROBOT_DAEMON_TASK_STACK_WORDS);
    daemonTaskHandle = osThreadCreate(osThread(daemontask), NULL);
    if (daemonTaskHandle == NULL)
    {
        LOGERROR("[rtos] create daemontask failed (check configTOTAL_HEAP_SIZE)");
    }
}

#if defined(ROBOT_BOARD_MASTER)
__attribute__((noreturn)) static void StartINSTASK(void const *argument)
{
    (void)argument;

    BMI088_Init_Config_s bmi088_cfg = {
        .work_mode = BMI088_BLOCK_PERIODIC_MODE,
        .cali_mode = BMI088_CALIBRATE_ONLINE_MODE,
        .spi_acc_config = {
            .spi_handle = &hspi2,
            .GPIOx = acc_cs_GPIO_Port,
            .cs_pin = acc_cs_Pin,
            .spi_work_mode = SPI_BLOCK_MODE,
        },
        .spi_gyro_config = {
            .spi_handle = &hspi2,
            .GPIOx = gry_cs_GPIO_Port,
            .cs_pin = gry_cs_Pin,
            .spi_work_mode = SPI_BLOCK_MODE,
        },
    };

    attitude_t *imu_ptr = INS_Init(&bmi088_cfg);
    RobotCMDSetIMUDataPtr(imu_ptr);
    LOGINFO("[rtos] INS task start (period=%u ms)", (unsigned)ROBOT_INS_TASK_PERIOD_MS);

    uint32_t last_wake = osKernelSysTick();
    for (;;)
    {
        uint32_t start_us = (uint32_t)(DWT_GetTimeline_us());
        INS_Task();
        uint32_t cost_us = (uint32_t)(DWT_GetTimeline_us()) - start_us;
        ins_cost_us = cost_us;
        if (cost_us > ins_peak_us)
            ins_peak_us = cost_us;
        ++ins_cycles;
        if (cost_us >= (uint32_t)ROBOT_INS_TASK_PERIOD_MS * 1000U)
        {
            ++ins_overruns;
            LOGWARNING("[rtos] INS task overrun: %lu us", (unsigned long)cost_us);
            /* 超时后跳过积压周期，给低优先级任务留出执行时间。 */
            osDelay(1U);
            last_wake = osKernelSysTick();
            continue;
        }
        osDelayUntil(&last_wake, ROBOT_INS_TASK_PERIOD_MS);
    }
}
#endif

__attribute__((noreturn)) static void StartMOTORTASK(void const *argument)
{
    (void)argument;
    LOGINFO("[rtos] MOTOR task start (period=%u ms)", (unsigned)ROBOT_MOTOR_TASK_PERIOD_MS);

    uint32_t last_wake = osKernelSysTick();
    for (;;)
    {
        uint32_t start_us = (uint32_t)(DWT_GetTimeline_us());
        ChassisMotorControlTask();
        uint32_t cost_us = (uint32_t)(DWT_GetTimeline_us()) - start_us;
        if (cost_us > (uint32_t)ROBOT_MOTOR_TASK_PERIOD_MS * 1000U)
        {
            LOGWARNING("[rtos] MOTOR task overrun: %lu us", (unsigned long)cost_us);
        }
        osDelayUntil(&last_wake, ROBOT_MOTOR_TASK_PERIOD_MS);
    }
}

__attribute__((noreturn)) static void StartROBOTTASK(void const *argument)
{
    (void)argument;
    LOGINFO("[rtos] ROBOT core task start (period=%u ms)", (unsigned)ROBOT_CORE_TASK_PERIOD_MS);

    uint32_t last_wake = osKernelSysTick();
    for (;;)
    {
        uint32_t start_us = (uint32_t)(DWT_GetTimeline_us());
        RobotTask();
        uint32_t cost_us = (uint32_t)(DWT_GetTimeline_us()) - start_us;
        if (cost_us > (uint32_t)ROBOT_CORE_TASK_PERIOD_MS * 1000U)
        {
            LOGWARNING("[rtos] ROBOT task overrun: %lu us", (unsigned long)cost_us);
        }
        osDelayUntil(&last_wake, ROBOT_CORE_TASK_PERIOD_MS);
    }
}

#if ROBOT_MASTER_DIAGNOSTIC
static volatile uint32_t daemon_cycles;
static volatile uint8_t led_readback;
#endif
__attribute__((noreturn)) static void StartDAEMONTASK(void const *argument)
{
    (void)argument;
    LOGINFO("[rtos] DAEMON task start (period=%u ms)", (unsigned)ROBOT_DAEMON_TASK_PERIOD_MS);

    uint32_t last_wake = osKernelSysTick();
#if defined(ROBOT_BOARD_MASTER) && !ROBOT_MASTER_DIAGNOSTIC
    uint8_t led_div = 0U;
#endif
    for (;;)
    {
        DaemonTask();

#if ROBOT_MASTER_DIAGNOSTIC
        led_readback = HAL_GPIO_ReadPin(led_GPIO_Port, led_Pin);
        daemon_cycles++;
#elif defined(ROBOT_BOARD_MASTER)
        /* 主机保留 1 Hz 心跳灯，从机 PA10 常亮。 */
        led_div++;
        if (led_div >= 50U)
        {
            led_div = 0U;
            HAL_GPIO_TogglePin(led_GPIO_Port, led_Pin);
        }
#endif

        osDelayUntil(&last_wake, ROBOT_DAEMON_TASK_PERIOD_MS);
    }
}

#endif /* ROBOT_TASK_H */
