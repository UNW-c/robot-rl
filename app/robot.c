#include "robot.h"
#include "bsp_init.h"
#include "robot_def.h"
#include "robot_cmd.h"
#include "chassis.h"
#include "robot_task.h"

void RobotInit(void)
{
#if defined(ROBOT_BOARD_SLAVE) || ROBOT_MASTER_DIAGNOSTIC
    HAL_GPIO_WritePin(led_GPIO_Port, led_Pin, GPIO_PIN_SET);
#endif
    /*
     * 注意: ChassisInit() 内部会通过阻塞 I2C 初始化 PCA9685, 依赖 HAL_GetTick() 超时计数,
     * 因此此处不可全程 __disable_irq() 锁死 SysTick; 调度器尚未启动, 无并发任务竞争.
     */
    BSPInit();
    RobotCMDInit();
    ChassisInit();
    OSTaskInit();
}

void RobotTask(void)
{
    RobotCMDTask();
    ChassisTask();
}
