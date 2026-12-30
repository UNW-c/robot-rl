#include "mg310_motor.h"
#include "bsp_log.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint8_t mg310_idx = 0;
static MG310MotorInstance *mg310_motor_instance[MG310_MOTOR_CNT] = {NULL};

static void SyncMG310MeasureFromEncoder(MG310MotorInstance *motor)
{
    if (motor == NULL || motor->encoder == NULL)
        return;

    EncoderModuleUpdate(motor->encoder);
    motor->measure.speed_rad_s = motor->encoder->measure.speed_rad_s;
    motor->measure.total_angle = motor->encoder->measure.total_angle_rad;
    motor->measure.total_round = motor->encoder->measure.total_round;
    motor->measure.speed_updated = motor->encoder->measure.speed_updated;
}

static void ApplyMG310Output(MG310MotorInstance *motor, int16_t output)
{
    if (motor->driver_type == MG310_DRIVER_TB6612)
    {
        if (motor->stop_flag == MOTOR_STOP || output == 0)
        {
            PCA9685SetPinLevel(motor->pca9685, motor->in1_ch, 0U);
            PCA9685SetPinLevel(motor->pca9685, motor->in2_ch, 0U);
            PCA9685SetDuty12Bit(motor->pca9685, motor->pwm_ch, 0U);
            return;
        }

        uint8_t forward = (output > 0) ? 1U : 0U;
        if (motor->ph_reverse)
            forward = (uint8_t)(!forward);

        PCA9685SetPinLevel(motor->pca9685, motor->in1_ch, forward ? 1U : 0U);
        PCA9685SetPinLevel(motor->pca9685, motor->in2_ch, forward ? 0U : 1U);

        uint16_t abs_out = (output > 0) ? (uint16_t)output : (uint16_t)(-output);
        if (abs_out > MG310_PWM_DUTY_MAX)
            abs_out = MG310_PWM_DUTY_MAX;
        PCA9685SetDuty12Bit(motor->pca9685, motor->pwm_ch, abs_out);
    }
    else
    {
        /* 本板实测: 两路均为桥臂输入, 双低停止; 单路PWM + 另一路低电平转动.
         * 编码器正方向对应 ph_ch 通道有效(台架方向检测 tune_sign=-1). */
        if (motor->stop_flag == MOTOR_STOP || output == 0)
        {
            PCA9685SetDuty12Bit(motor->pca9685, motor->pwm_ch, 0U);
            PCA9685SetDuty12Bit(motor->pca9685, motor->ph_ch, 0U);
            return;
        }

        uint8_t forward = (output > 0) ? 1U : 0U;
        if (motor->ph_reverse)
            forward = (uint8_t)(!forward);
        const uint8_t active_ch = forward ? motor->ph_ch : motor->pwm_ch;
        const uint8_t idle_ch = forward ? motor->pwm_ch : motor->ph_ch;

        uint16_t abs_out = (output > 0) ? (uint16_t)output : (uint16_t)(-output);
        if (abs_out > MG310_PWM_DUTY_MAX)
            abs_out = MG310_PWM_DUTY_MAX;
        PCA9685SetDuty12Bit(motor->pca9685, idle_ch, 0U);
        PCA9685SetDuty12Bit(motor->pca9685, active_ch, abs_out);
    }
}

MG310MotorInstance *MG310MotorInit(MG310_Motor_Init_Config_s *config)
{
    if (config == NULL || config->pca9685 == NULL || config->pwm_ch >= PCA9685_CHANNEL_CNT)
    {
        while (1)
            LOGERROR("[mg310] invalid config or PCA9685 PWM channel");
    }

    if (config->driver_type == MG310_DRIVER_TB6612)
    {
        if (config->in1_ch >= PCA9685_CHANNEL_CNT || config->in2_ch >= PCA9685_CHANNEL_CNT)
            while (1)
                LOGERROR("[mg310] TB6612 requires valid in1_ch and in2_ch");
    }
    else
    {
        if (config->ph_ch >= PCA9685_CHANNEL_CNT)
            while (1)
                LOGERROR("[mg310] DRV8701 requires valid ph_ch");
    }

    if (mg310_idx >= MG310_MOTOR_CNT)
    {
        while (1)
            LOGERROR("[mg310] motor count exceeded MAX (%u)", MG310_MOTOR_CNT);
    }

    MG310MotorInstance *instance = (MG310MotorInstance *)malloc(sizeof(MG310MotorInstance));
    if (instance == NULL)
    {
        while (1)
            LOGERROR("[mg310] malloc failed");
    }
    memset(instance, 0, sizeof(MG310MotorInstance));

    instance->motor_type = (config->motor_type == MOTOR_TYPE_NONE) ? MG310 : config->motor_type;
    instance->motor_settings = config->controller_setting_init_config;
    instance->driver_type = config->driver_type;
    instance->ph_reverse = config->ph_reverse;
    instance->pos_vel_ff_gain = config->pos_vel_ff_gain;
    instance->speed_ff_gain = config->speed_ff_gain;
    instance->fric_kinetic = config->fric_kinetic;
    instance->fric_static = config->fric_static;
    instance->fric_break_speed = config->fric_break_speed;
    instance->target_vel_ff = 0.0f;

    PIDInit(&instance->motor_controller.current_PID, &config->controller_param_init_config.current_PID);
    PIDInit(&instance->motor_controller.speed_PID, &config->controller_param_init_config.speed_PID);
    PIDInit(&instance->motor_controller.angle_PID, &config->controller_param_init_config.angle_PID);

    instance->motor_controller.other_angle_feedback_ptr = config->controller_param_init_config.other_angle_feedback_ptr;
    instance->motor_controller.other_speed_feedback_ptr = config->controller_param_init_config.other_speed_feedback_ptr;
    instance->motor_controller.speed_feedforward_ptr = config->controller_param_init_config.speed_feedforward_ptr;
    instance->motor_controller.current_feedforward_ptr = config->controller_param_init_config.current_feedforward_ptr;

    instance->pca9685 = config->pca9685;
    instance->pwm_ch = config->pwm_ch;
    instance->ph_ch = config->ph_ch;
    instance->in1_ch = config->in1_ch;
    instance->in2_ch = config->in2_ch;

    if (config->use_encoder)
    {
        instance->encoder = EncoderModuleRegister(&config->encoder_config);
    }

    /* 上电初始安全输出: 占空比置0 */
    instance->stop_flag = MOTOR_STOP;
    ApplyMG310Output(instance, 0);
    PCA9685Flush(instance->pca9685);

    instance->stop_flag = MOTOR_ENALBED;
    mg310_motor_instance[mg310_idx++] = instance;
    return instance;
}

void MG310MotorSetRef(MG310MotorInstance *motor, float ref)
{
    if (motor != NULL)
        motor->motor_controller.pid_ref = ref;
}

void MG310MotorSetVelFF(MG310MotorInstance *motor, float vel_ff)
{
    if (motor == NULL)
        return;
    const float lim = (motor->motor_controller.angle_PID.MaxOut > 0.0f)
                          ? motor->motor_controller.angle_PID.MaxOut
                          : 15.0f;
    LIMIT_MIN_MAX(vel_ff, -lim, lim);
    motor->target_vel_ff = vel_ff;
}

void MG310MotorDecodeAll(void)
{
    for (uint8_t i = 0U; i < mg310_idx; i++)
    {
        SyncMG310MeasureFromEncoder(mg310_motor_instance[i]);
    }
}

void MG310MotorControl(void)
{
    for (uint8_t i = 0U; i < mg310_idx; i++)
    {
        MG310MotorInstance *motor = mg310_motor_instance[i];
        Motor_Control_Setting_s *setting = &motor->motor_settings;
        Motor_Controller_s *controller = &motor->motor_controller;
        MG310_Motor_Measure_s *measure = &motor->measure;

        float pid_ref = controller->pid_ref;
        float vel_cmd = pid_ref; /* 速度环参考(位置环输出+速度前馈) */
        float pid_measure = 0.0f;

        if (setting->motor_reverse_flag == MOTOR_DIRECTION_REVERSE)
            pid_ref *= -1.0f;

        if (motor->stop_flag == MOTOR_ENALBED)
        {
            if (setting->outer_loop_type == ANGLE_LOOP)
            {
                if (setting->angle_feedback_source == OTHER_FEED && controller->other_angle_feedback_ptr != NULL)
                    pid_measure = *controller->other_angle_feedback_ptr;
                else
                    pid_measure = measure->total_angle;

                pid_ref = PIDCalculate(&controller->angle_PID, pid_measure, pid_ref);
                pid_ref += motor->pos_vel_ff_gain * motor->target_vel_ff;
                LIMIT_MIN_MAX(pid_ref, -controller->angle_PID.MaxOut, controller->angle_PID.MaxOut);
            }
            vel_cmd = pid_ref;

            if ((setting->close_loop_type & SPEED_LOOP) &&
                (setting->outer_loop_type & (ANGLE_LOOP | SPEED_LOOP)))
            {
                if ((setting->feedforward_flag & SPEED_FEEDFORWARD) && controller->speed_feedforward_ptr != NULL)
                    pid_ref += *controller->speed_feedforward_ptr;
                vel_cmd = pid_ref;

                if (setting->speed_feedback_source == OTHER_FEED && controller->other_speed_feedback_ptr != NULL)
                {
                    pid_measure = *controller->other_speed_feedback_ptr;
                    pid_ref = PIDCalculate(&controller->speed_PID, pid_measure, pid_ref);
                }
                else
                {
                    /* 200Hz刷新速度环; 测速每10ms更新一次, 帧间保持测速值, 与台架整定一致 */
                    pid_measure = measure->speed_rad_s;
                    pid_ref = PIDCalculate(&controller->speed_PID, pid_measure, pid_ref);
                }

                /* 速度前馈 + Stribeck 摩擦前馈 */
                float fric = 0.0f;
                if (motor->fric_kinetic > 0.0f)
                {
                    const float abs_cmd = fabsf(vel_cmd);
                    const float ramp = (abs_cmd < 0.2f) ? (abs_cmd / 0.2f) : 1.0f;
                    float mag = motor->fric_kinetic;
                    if (motor->fric_static > motor->fric_kinetic)
                    {
                        const float width = (motor->fric_break_speed > 0.05f) ? motor->fric_break_speed : 0.05f;
                        const float spd = fabsf(measure->speed_rad_s);
                        const float blend = (spd < width) ? (1.0f - spd / width) : 0.0f;
                        mag += (motor->fric_static - motor->fric_kinetic) * blend;
                    }
                    if (vel_cmd > 0.0f)
                        fric = ramp * mag;
                    else if (vel_cmd < 0.0f)
                        fric = -ramp * mag;
                }
                pid_ref += motor->speed_ff_gain * vel_cmd + fric;
            }

            if ((setting->feedforward_flag & CURRENT_FEEDFORWARD) && controller->current_feedforward_ptr != NULL)
                pid_ref += *controller->current_feedforward_ptr;

            if (setting->close_loop_type & CURRENT_LOOP)
            {
                pid_ref = PIDCalculate(&controller->current_PID, 0.0f, pid_ref);
            }
        }

        if (setting->feedback_reverse_flag == FEEDBACK_DIRECTION_REVERSE)
            pid_ref *= -1.0f;

        const float out_limit = ((setting->close_loop_type & SPEED_LOOP) && controller->speed_PID.MaxOut > 0.0f)
                                    ? controller->speed_PID.MaxOut
                                    : (float)MG310_PWM_DUTY_MAX;
        LIMIT_MIN_MAX(pid_ref, -out_limit, out_limit);
        int16_t output = (motor->stop_flag == MOTOR_STOP) ? 0 : (int16_t)pid_ref;
        motor->applied_pwm = (float)output;

        ApplyMG310Output(motor, output);
    }

    /* 统一刷新MG310组关联的PCA9685(单次连续I2C事务) */
    for (uint8_t i = 0U; i < mg310_idx; i++)
    {
        PCA9685Flush(mg310_motor_instance[i]->pca9685);
    }
}

void MG310MotorStop(MG310MotorInstance *motor)
{
    if (motor == NULL)
        return;

    motor->stop_flag = MOTOR_STOP;
    motor->motor_controller.pid_ref = 0.0f;
    motor->target_vel_ff = 0.0f;
    motor->applied_pwm = 0.0f;

    PIDInstance *sp = &motor->motor_controller.speed_PID;
    sp->Pout = 0.0f;
    sp->Iout = 0.0f;
    sp->ITerm = 0.0f;
    sp->Dout = 0.0f;
    sp->Output = 0.0f;
    sp->Err = 0.0f;
    sp->Last_Err = 0.0f;
    sp->Last_ITerm = 0.0f;
    sp->Ref = 0.0f;
    PIDInstance *ap = &motor->motor_controller.angle_PID;
    ap->Pout = 0.0f;
    ap->Iout = 0.0f;
    ap->ITerm = 0.0f;
    ap->Dout = 0.0f;
    ap->Output = 0.0f;
    ap->Err = 0.0f;
    ap->Ref = 0.0f;

    ApplyMG310Output(motor, 0);
    PCA9685Flush(motor->pca9685);
}

void MG310MotorEnable(MG310MotorInstance *motor)
{
    if (motor != NULL)
    {
        motor->target_vel_ff = 0.0f;
        motor->stop_flag = MOTOR_ENALBED;
    }
}
