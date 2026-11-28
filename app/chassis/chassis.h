#ifndef CHASSIS_H
#define CHASSIS_H

/**
 * @brief 底盘应用初始化(初始化本板PCA9685、4路电机与编码器、消息中心订阅/发布)
 */
void ChassisInit(void);

/**
 * @brief 底盘应用逻辑任务(订阅目标角度指令, 更新电机参考值并发布编码器反馈)
 */
void ChassisTask(void);

/**
 * @brief 底盘电机底层闭环任务(高频执行编码器解码、位置-速度串级PID计算与PCA9685批量刷新)
 */
void ChassisMotorControlTask(void);

#endif /* CHASSIS_H */
