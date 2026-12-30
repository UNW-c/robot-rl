#ifndef __INS_TASK_H
#define __INS_TASK_H

#include <stdint.h>
#include "bmi088.h"

#ifdef ROBOT_USE_VQF
#define INS_TASK_PERIOD 2U
#else
#define INS_TASK_PERIOD 5U
#endif

typedef struct
{
    float Gyro[3];       /* [rad/s] 角速度 */
    float Accel[3];      /* [m/s^2] 加速度 */
    float Roll;          /* [rad]   横滚角 */
    float Pitch;         /* [rad]   俯仰角 */
    float Yaw;           /* [rad]   偏航角 */
    float YawTotalAngle; /* [rad]   偏航累计角度 */
    float projected_gravity[3]; /* body-frame unit down, not part of UART frame */
} attitude_t;

typedef struct
{
    float q[4];

    float MotionAccel_b[3];
    float MotionAccel_n[3];
    float AccelLPF;

    float xn[3];
    float yn[3];
    float zn[3];

    attitude_t attitude;
    uint8_t init;
} INS_t;

typedef struct
{
    uint8_t flag;
    float scale[3];
    float Yaw;
    float Pitch;
    float Roll;
} IMU_Param_t;

/**
 * @brief 初始化惯导解算系统(需在RTOS启动前或任务开始前调用)
 * @param bmi088_cfg BMI088硬件与标定配置(由上层注入SPI句柄与CS引脚)
 * @return attitude_t* 指向姿态输出结构体的指针
 */
attitude_t *INS_Init(BMI088_Init_Config_s *bmi088_cfg);

/**
 * @brief 周期性惯导解算任务(需在RTOS任务中周期调用)
 */
void INS_Task(void);

void QuaternionUpdate(float *q, float gx, float gy, float gz, float dt);
void QuaternionToEularAngle(float *q, float *Yaw, float *Pitch, float *Roll);
void EularAngleToQuaternion(float Yaw, float Pitch, float Roll, float *q);
void BodyFrameToEarthFrame(const float *vecBF, float *vecEF, float *q);
void EarthFrameToBodyFrame(const float *vecEF, float *vecBF, float *q);

#endif /* __INS_TASK_H */
