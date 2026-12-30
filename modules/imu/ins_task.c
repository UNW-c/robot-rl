#include "ins_task.h"
#include "bsp_dwt.h"
#include "user_lib.h"
#include "general_def.h"
#include <math.h>
#include <string.h>
#ifdef ROBOT_USE_VQF
#include "vqf_lite.h"
static VQFLite fusion;
#else
#include "QuaternionEKF.h"
#endif

enum { X, Y, Z };
static INS_t INS;
static IMU_Param_t IMU_Param;
static BMI088Instance *bmi088_ins = NULL;

static const float xb[3] = {1.0f, 0.0f, 0.0f};
static const float yb[3] = {0.0f, 1.0f, 0.0f};
static const float zb[3] = {0.0f, 0.0f, 1.0f};

static uint32_t INS_DWT_Count = 0;
static float dt = 0.0f;
static float t = 0.0f;

static void IMU_Param_Correction(IMU_Param_t *param, float gyro[3], float accel[3]);

#ifndef ROBOT_USE_VQF
static void InitQuaternion(float *init_q4)
{
    float acc_init[3] = {0};
    float gravity_norm[3] = {0.0f, 0.0f, 1.0f};
    float axis_rot[3] = {0};
    BMI088_Data_t raw_data = {0};

    for (uint8_t i = 0; i < 100U; ++i)
    {
        BMI088Acquire(bmi088_ins, &raw_data);
        acc_init[X] += raw_data.acc[X];
        acc_init[Y] += raw_data.acc[Y];
        acc_init[Z] += raw_data.acc[Z];
        DWT_Delay(0.001f);
    }
    for (uint8_t i = 0; i < 3U; ++i)
        acc_init[i] /= 100.0f;
    Norm3d(acc_init);

    float dot = float_constrain(Dot3d(acc_init, gravity_norm), -1.0f, 1.0f);
    if (fabsf(dot) > 0.9999f)
    {
        init_q4[0] = 1.0f;
        init_q4[1] = 0.0f;
        init_q4[2] = 0.0f;
        init_q4[3] = 0.0f;
        return;
    }

    float angle = acosf(dot);
    Cross3d(acc_init, gravity_norm, axis_rot);
    Norm3d(axis_rot);
    float half_sin = sinf(angle * 0.5f);
    init_q4[0] = cosf(angle * 0.5f);
    init_q4[1] = axis_rot[0] * half_sin;
    init_q4[2] = axis_rot[1] * half_sin;
    init_q4[3] = axis_rot[2] * half_sin;
}

#endif

attitude_t *INS_Init(BMI088_Init_Config_s *bmi088_cfg)
{
    if (INS.init)
        return &INS.attitude;

    if (bmi088_cfg == NULL)
        return NULL;

    bmi088_ins = BMI088Register(bmi088_cfg);
    if (bmi088_ins == NULL)
        return NULL;

    IMU_Param.scale[X] = 1.0f;
    IMU_Param.scale[Y] = 1.0f;
    IMU_Param.scale[Z] = 1.0f;
    IMU_Param.Yaw = 0.0f;
    IMU_Param.Pitch = 0.0f;
    IMU_Param.Roll = 0.0f;
    IMU_Param.flag = 1U;

#ifdef ROBOT_USE_VQF
    const float acc_tau_s = 3.0f;
    VQFInit(&fusion, INS_TASK_PERIOD * 0.001f, acc_tau_s);
#else
    float init_quaternion[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    InitQuaternion(init_quaternion);
    IMU_QuaternionEKF_Init(init_quaternion, 10.0f, 0.001f, 1000000.0f, 1.0f, 0.0f);
#endif

    INS.AccelLPF = 0.0085f;
    INS.init = 1U;
    DWT_GetDeltaT(&INS_DWT_Count);
    return &INS.attitude;
}

void INS_Task(void)
{
    if (!INS.init || bmi088_ins == NULL)
        return;

    const float gravity[3] = {0.0f, 0.0f, 9.81f};
    BMI088_Data_t raw_data = {0};

    dt = DWT_GetDeltaT(&INS_DWT_Count);
    if (dt <= 0.0f || dt > 0.1f)
        dt = INS_TASK_PERIOD * 0.001f;
    t += dt;

    if (!BMI088Acquire(bmi088_ins, &raw_data))
        return;

    INS.attitude.Accel[X] = raw_data.acc[X];
    INS.attitude.Accel[Y] = raw_data.acc[Y];
    INS.attitude.Accel[Z] = raw_data.acc[Z];
    INS.attitude.Gyro[X] = raw_data.gyro[X];
    INS.attitude.Gyro[Y] = raw_data.gyro[Y];
    INS.attitude.Gyro[Z] = raw_data.gyro[Z];

    IMU_Param_Correction(&IMU_Param, INS.attitude.Gyro, INS.attitude.Accel);

#ifdef ROBOT_USE_VQF
    VQFUpdate(&fusion, INS.attitude.Gyro, INS.attitude.Accel, dt);
    memcpy(INS.q, fusion.q, sizeof(INS.q));
    for (int i = 0; i < 3; ++i)
        INS.attitude.Gyro[i] -= fusion.bias[i];
#else
    IMU_QuaternionEKF_Update(INS.attitude.Gyro[X], INS.attitude.Gyro[Y], INS.attitude.Gyro[Z],
                             INS.attitude.Accel[X], INS.attitude.Accel[Y], INS.attitude.Accel[Z], dt);

    memcpy(INS.q, QEKF_INS.q, sizeof(QEKF_INS.q));
#endif

    BodyFrameToEarthFrame(xb, INS.xn, INS.q);
    BodyFrameToEarthFrame(yb, INS.yn, INS.q);
    BodyFrameToEarthFrame(zb, INS.zn, INS.q);

    float gravity_b[3];
    EarthFrameToBodyFrame(gravity, gravity_b, INS.q);
    for (uint8_t i = 0; i < 3U; ++i)
    {
        INS.attitude.projected_gravity[i] = -gravity_b[i] / gravity[2];
        INS.MotionAccel_b[i] = (INS.attitude.Accel[i] - gravity_b[i]) * dt / (INS.AccelLPF + dt) +
                               INS.MotionAccel_b[i] * INS.AccelLPF / (INS.AccelLPF + dt);
    }
    BodyFrameToEarthFrame(INS.MotionAccel_b, INS.MotionAccel_n, INS.q);

#ifdef ROBOT_USE_VQF
    /* Publish Euler angles at 100 Hz, preserving the existing axis convention. */
    static unsigned angle_countdown;
    if (!angle_countdown)
    {
        const float pi = 3.14159265f;
        float prev = INS.attitude.Yaw;
        QuaternionToEularAngle(INS.q, &INS.attitude.Yaw, &INS.attitude.Pitch, &INS.attitude.Roll);
        float delta = INS.attitude.Yaw - prev;
        if (delta > pi) delta -= 2*pi;
        if (delta < -pi) delta += 2*pi;
        INS.attitude.YawTotalAngle += delta;
        angle_countdown = 10U / INS_TASK_PERIOD;
    }
    --angle_countdown;
#else
    INS.attitude.Yaw = QEKF_INS.Yaw;
    INS.attitude.Pitch = QEKF_INS.Pitch;
    INS.attitude.Roll = QEKF_INS.Roll;
    INS.attitude.YawTotalAngle = QEKF_INS.YawTotalAngle;
#endif
}

void BodyFrameToEarthFrame(const float *vecBF, float *vecEF, float *q)
{
    vecEF[0] = 2.0f * ((0.5f - q[2] * q[2] - q[3] * q[3]) * vecBF[0] +
                       (q[1] * q[2] - q[0] * q[3]) * vecBF[1] +
                       (q[1] * q[3] + q[0] * q[2]) * vecBF[2]);

    vecEF[1] = 2.0f * ((q[1] * q[2] + q[0] * q[3]) * vecBF[0] +
                       (0.5f - q[1] * q[1] - q[3] * q[3]) * vecBF[1] +
                       (q[2] * q[3] - q[0] * q[1]) * vecBF[2]);

    vecEF[2] = 2.0f * ((q[1] * q[3] - q[0] * q[2]) * vecBF[0] +
                       (q[2] * q[3] + q[0] * q[1]) * vecBF[1] +
                       (0.5f - q[1] * q[1] - q[2] * q[2]) * vecBF[2]);
}

void EarthFrameToBodyFrame(const float *vecEF, float *vecBF, float *q)
{
    vecBF[0] = 2.0f * ((0.5f - q[2] * q[2] - q[3] * q[3]) * vecEF[0] +
                       (q[1] * q[2] + q[0] * q[3]) * vecEF[1] +
                       (q[1] * q[3] - q[0] * q[2]) * vecEF[2]);

    vecBF[1] = 2.0f * ((q[1] * q[2] - q[0] * q[3]) * vecEF[0] +
                       (0.5f - q[1] * q[1] - q[3] * q[3]) * vecEF[1] +
                       (q[2] * q[3] + q[0] * q[1]) * vecEF[2]);

    vecBF[2] = 2.0f * ((q[1] * q[3] + q[0] * q[2]) * vecEF[0] +
                       (q[2] * q[3] - q[0] * q[1]) * vecEF[1] +
                       (0.5f - q[1] * q[1] - q[2] * q[2]) * vecEF[2]);
}

static void IMU_Param_Correction(IMU_Param_t *param, float gyro[3], float accel[3])
{
    static float lastYawOffset, lastPitchOffset, lastRollOffset;
    static float c_11, c_12, c_13, c_21, c_22, c_23, c_31, c_32, c_33;

    if (fabsf(param->Yaw - lastYawOffset) > 0.001f ||
        fabsf(param->Pitch - lastPitchOffset) > 0.001f ||
        fabsf(param->Roll - lastRollOffset) > 0.001f || param->flag)
    {
        float cosYaw = arm_cos_f32(param->Yaw);
        float cosPitch = arm_cos_f32(param->Pitch);
        float cosRoll = arm_cos_f32(param->Roll);
        float sinYaw = arm_sin_f32(param->Yaw);
        float sinPitch = arm_sin_f32(param->Pitch);
        float sinRoll = arm_sin_f32(param->Roll);

        c_11 = cosYaw * cosRoll + sinYaw * sinPitch * sinRoll;
        c_12 = cosPitch * sinYaw;
        c_13 = cosYaw * sinRoll - cosRoll * sinYaw * sinPitch;
        c_21 = cosYaw * sinPitch * sinRoll - cosRoll * sinYaw;
        c_22 = cosYaw * cosPitch;
        c_23 = -sinYaw * sinRoll - cosYaw * cosRoll * sinPitch;
        c_31 = -cosPitch * sinRoll;
        c_32 = sinPitch;
        c_33 = cosPitch * cosRoll;
        param->flag = 0U;
    }

    float gyro_temp[3];
    for (uint8_t i = 0; i < 3U; ++i)
        gyro_temp[i] = gyro[i] * param->scale[i];

    gyro[X] = c_11 * gyro_temp[X] + c_12 * gyro_temp[Y] + c_13 * gyro_temp[Z];
    gyro[Y] = c_21 * gyro_temp[X] + c_22 * gyro_temp[Y] + c_23 * gyro_temp[Z];
    gyro[Z] = c_31 * gyro_temp[X] + c_32 * gyro_temp[Y] + c_33 * gyro_temp[Z];

    float accel_temp[3] = {accel[X], accel[Y], accel[Z]};
    accel[X] = c_11 * accel_temp[X] + c_12 * accel_temp[Y] + c_13 * accel_temp[Z];
    accel[Y] = c_21 * accel_temp[X] + c_22 * accel_temp[Y] + c_23 * accel_temp[Z];
    accel[Z] = c_31 * accel_temp[X] + c_32 * accel_temp[Y] + c_33 * accel_temp[Z];

    lastYawOffset = param->Yaw;
    lastPitchOffset = param->Pitch;
    lastRollOffset = param->Roll;
}

void QuaternionUpdate(float *q, float gx, float gy, float gz, float dt_step)
{
    float qa = q[0];
    float qb = q[1];
    float qc = q[2];

    gx *= 0.5f * dt_step;
    gy *= 0.5f * dt_step;
    gz *= 0.5f * dt_step;

    q[0] += (-qb * gx - qc * gy - q[3] * gz);
    q[1] += (qa * gx + qc * gz - q[3] * gy);
    q[2] += (qa * gy - qb * gz + q[3] * gx);
    q[3] += (qa * gz + qb * gy - qc * gx);
}

void QuaternionToEularAngle(float *q, float *Yaw, float *Pitch, float *Roll)
{
    *Yaw = atan2f(2.0f * (q[0] * q[3] + q[1] * q[2]), 2.0f * (q[0] * q[0] + q[1] * q[1]) - 1.0f);
    *Pitch = atan2f(2.0f * (q[0] * q[1] + q[2] * q[3]), 2.0f * (q[0] * q[0] + q[3] * q[3]) - 1.0f);
    float sin_r = float_constrain(2.0f * (q[0] * q[2] - q[1] * q[3]), -1.0f, 1.0f);
    *Roll = asinf(sin_r);
}

void EularAngleToQuaternion(float Yaw, float Pitch, float Roll, float *q)
{
    float cosPitch = arm_cos_f32(Pitch * 0.5f);
    float cosYaw = arm_cos_f32(Yaw * 0.5f);
    float cosRoll = arm_cos_f32(Roll * 0.5f);
    float sinPitch = arm_sin_f32(Pitch * 0.5f);
    float sinYaw = arm_sin_f32(Yaw * 0.5f);
    float sinRoll = arm_sin_f32(Roll * 0.5f);
    q[0] = cosPitch * cosRoll * cosYaw + sinPitch * sinRoll * sinYaw;
    q[1] = sinPitch * cosRoll * cosYaw - cosPitch * sinRoll * sinYaw;
    q[2] = sinPitch * cosRoll * sinYaw + cosPitch * sinRoll * cosYaw;
    q[3] = cosPitch * cosRoll * sinYaw - sinPitch * sinRoll * cosYaw;
}
