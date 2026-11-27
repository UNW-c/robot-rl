#include "bm50_motor.h"
#include "bsp_log.h"
#include <stdlib.h>
#include <string.h>

static uint8_t bm50_idx = 0;
static BM50MotorInstance *bm50_motor_instance[BM50_MOTOR_CNT] = {NULL};

static void SyncBM50MeasureFromEncoder(BM50MotorInstance *motor)
{
    if (motor == NULL || motor->encoder == NULL)
        return;

    EncoderModuleUpdate(motor->encoder);
    motor->measure.speed_rpm = motor->encoder->measure.speed_rpm;
    motor->measure.speed_aps = motor->encoder->measure.speed_rpm;
    motor->measure.speed_rad_s = motor->encoder->measure.speed_rad_s;
    motor->measure.total_angle = motor->encoder->measure.total_angle_deg;
    motor->measure.total_round = motor->encoder->measure.total_round;
    motor->measure.speed_updated = motor->encoder->measure.speed_updated;
}

BM50MotorInstance *BM50MotorInit(BM50_Motor_Init_Config_s *config)
{
    if (config == NULL || config->pca9685 == NULL ||
        config->pwm_ch >= PCA9685_CHANNEL_CNT ||
        config->dir_ch >= PCA9685_CHANNEL_CNT)
    {
        while (1)
            LOGERROR("[bm50] invalid config or PCA9685 channel");
    }

    if (bm50_idx >= BM50_MOTOR_CNT)
    {
        while (1)
            LOGERROR("[bm50] motor count exceeded MAX (%u)", BM50_MOTOR_CNT);
    }

    BM50MotorInstance *instance = (BM50MotorInstance *)malloc(sizeof(BM50MotorInstance));
    if (instance == NULL)
    {
        while (1)
            LOGERROR("[bm50] malloc failed");
    }
    memset(instance, 0, sizeof(BM50MotorInstance));

    instance->motor_type = (config->motor_type == MOTOR_TYPE_NONE) ? BM50 : config->motor_type;
    instance->motor_settings = config->controller_setting_init_config;

    PIDInit(&instance->motor_controller.current_PID, &config->controller_param_init_config.current_PID);
    PIDInit(&instance->motor_controller.speed_PID, &config->controller_param_init_config.speed_PID);
    PIDInit(&instance->motor_controller.angle_PID, &config->controller_param_init_config.angle_PID);

    instance->motor_controller.other_angle_feedback_ptr = config->controller_param_init_config.other_angle_feedback_ptr;
    instance->motor_controller.other_speed_feedback_ptr = config->controller_param_init_config.other_speed_feedback_ptr;
    instance->motor_controller.speed_feedforward_ptr = config->controller_param_init_config.speed_feedforward_ptr;
    instance->motor_controller.current_feedforward_ptr = config->controller_param_init_config.current_feedforward_ptr;

    instance->pca9685 = config->pca9685;
    instance->pwm_ch = config->pwm_ch;
    instance->dir_ch = config->dir_ch;
    instance->brake_ch = config->brake_ch;

    if (config->use_encoder)
    {
        instance->encoder = EncoderModuleRegister(&config->encoder_config);
    }

    /* 上电初始安全状态: PWM输出HIGH(BM50低电平使能->停止), 释放刹车(H) */
    PCA9685SetDuty12Bit(instance->pca9685, instance->pwm_ch, BM50_PWM_DUTY_MAX);
    PCA9685SetPinLevel(instance->pca9685, instance->dir_ch, 1U);
    if (instance->brake_ch < PCA9685_CHANNEL_CNT)
        PCA9685SetPinLevel(instance->pca9685, instance->brake_ch, 1U);
    PCA9685Flush(instance->pca9685);

    instance->stop_flag = MOTOR_ENALBED;
    bm50_motor_instance[bm50_idx++] = instance;
    return instance;
}

void BM50MotorSetRef(BM50MotorInstance *motor, float ref)
{
    if (motor != NULL)
        motor->motor_controller.pid_ref = ref;
}

void BM50MotorDecodeAll(void)
{
    for (uint8_t i = 0U; i < bm50_idx; i++)
    {
        SyncBM50MeasureFromEncoder(bm50_motor_instance[i]);
    }
}

void BM50MotorControl(void)
{
    for (uint8_t i = 0U; i < bm50_idx; i++)
    {
        BM50MotorInstance *motor = bm50_motor_instance[i];
        Motor_Control_Setting_s *setting = &motor->motor_settings;
        Motor_Controller_s *controller = &motor->motor_controller;
        BM50_Motor_Measure_s *measure = &motor->measure;

        float pid_ref = controller->pid_ref;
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
            }

            if ((setting->close_loop_type & SPEED_LOOP) &&
                (setting->outer_loop_type & (ANGLE_LOOP | SPEED_LOOP)))
            {
                if ((setting->feedforward_flag & SPEED_FEEDFORWARD) && controller->speed_feedforward_ptr != NULL)
                    pid_ref += *controller->speed_feedforward_ptr;

                if (setting->speed_feedback_source == OTHER_FEED && controller->other_speed_feedback_ptr != NULL)
                    pid_measure = *controller->other_speed_feedback_ptr;
                else
                    pid_measure = measure->speed_rpm;

                pid_ref = PIDCalculate(&controller->speed_PID, pid_measure, pid_ref);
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

        LIMIT_MIN_MAX(pid_ref, -(float)BM50_PWM_DUTY_MAX, (float)BM50_PWM_DUTY_MAX);
        int16_t output = (int16_t)pid_ref;

        uint16_t pwm_duty;
        if (motor->stop_flag == MOTOR_STOP || output == 0)
        {
            /* BM50驱动板PWM低电平使能: 满高电平(4096)表示停止输出 */
            pwm_duty = BM50_PWM_DUTY_MAX;
            motor->applied_pwm = 0.0f;
        }
        else
        {
            uint16_t abs_out = (output > 0) ? (uint16_t)output : (uint16_t)(-output);
            PCA9685SetPinLevel(motor->pca9685, motor->dir_ch, (output > 0) ? 1U : 0U);
            pwm_duty = (uint16_t)(BM50_PWM_DUTY_MAX - abs_out);
            motor->applied_pwm = (float)output;
        }

        PCA9685SetDuty12Bit(motor->pca9685, motor->pwm_ch, pwm_duty);
    }

    /* 统一刷新BM50组关联的PCA9685(单次连续I2C事务) */
    for (uint8_t i = 0U; i < bm50_idx; i++)
    {
        PCA9685Flush(bm50_motor_instance[i]->pca9685);
    }
}

void BM50MotorStop(BM50MotorInstance *motor)
{
    if (motor == NULL)
        return;

    motor->stop_flag = MOTOR_STOP;
    motor->motor_controller.pid_ref = 0.0f;
    motor->applied_pwm = 0.0f;

    PCA9685SetDuty12Bit(motor->pca9685, motor->pwm_ch, BM50_PWM_DUTY_MAX);
    if (motor->brake_ch < PCA9685_CHANNEL_CNT)
        PCA9685SetPinLevel(motor->pca9685, motor->brake_ch, 0U); /* L=刹车 */
    PCA9685Flush(motor->pca9685);
}

void BM50MotorEnable(BM50MotorInstance *motor)
{
    if (motor == NULL)
        return;

    motor->stop_flag = MOTOR_ENALBED;
    if (motor->brake_ch < PCA9685_CHANNEL_CNT)
    {
        PCA9685SetPinLevel(motor->pca9685, motor->brake_ch, 1U); /* H=释放刹车 */
        PCA9685FlushChannel(motor->pca9685, motor->brake_ch);
    }
}
