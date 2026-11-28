#ifndef ROBOT_CMD_H
#define ROBOT_CMD_H

#include "ins_task.h"

/**
 * @brief 指令与通信调度应用初始化(上位机串口 + 主从CAN + 消息中心)
 */
void RobotCMDInit(void);

/**
 * @brief 指令与通信调度任务(下发目标角度切片, 汇聚/上报反馈数据)
 */
void RobotCMDTask(void);

#if defined(ROBOT_BOARD_MASTER)
/**
 * @brief 注入惯导姿态指针(由INS任务完成BMI088初始化后调用, 实现与IMU解耦)
 */
void RobotCMDSetIMUDataPtr(const attitude_t *imu_data);
#endif

#endif /* ROBOT_CMD_H */
