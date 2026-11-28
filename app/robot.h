#ifndef ROBOT_H
#define ROBOT_H

/**
 * @brief 机器人系统初始化入口(在 main.c 外设初始化完成之后、osKernelStart() 之前调用)
 */
void RobotInit(void);

/**
 * @brief 机器人核心业务调度入口(由 FreeRTOS robottask 周期调用)
 */
void RobotTask(void);

#endif /* ROBOT_H */
