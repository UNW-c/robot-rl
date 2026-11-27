#include "controller.h"

static void f_Trapezoid_Intergral(PIDInstance *pid)
{
    pid->ITerm = pid->Ki * ((pid->Err + pid->Last_Err) / 2.0f) * pid->dt;
}

static void f_Changing_Integration_Rate(PIDInstance *pid)
{
    if (pid->Err * pid->Iout > 0.0f)
    {
        if (fabsf(pid->Err) <= pid->CoefB)
            return;
        if (fabsf(pid->Err) <= (pid->CoefA + pid->CoefB))
            pid->ITerm *= (pid->CoefA - fabsf(pid->Err) + pid->CoefB) / pid->CoefA;
        else
            pid->ITerm = 0.0f;
    }
}

static void f_Integral_Limit(PIDInstance *pid)
{
    float temp_Iout = pid->Iout + pid->ITerm;
    float temp_Output = pid->Pout + pid->Iout + pid->Dout;
    if (fabsf(temp_Output) > pid->MaxOut)
    {
        if (pid->Err * pid->Iout > 0.0f)
        {
            pid->ITerm = 0.0f;
        }
    }

    if (temp_Iout > pid->IntegralLimit)
    {
        pid->ITerm = 0.0f;
        pid->Iout = pid->IntegralLimit;
    }
    if (temp_Iout < -pid->IntegralLimit)
    {
        pid->ITerm = 0.0f;
        pid->Iout = -pid->IntegralLimit;
    }
}

static void f_Derivative_On_Measurement(PIDInstance *pid)
{
    pid->Dout = pid->Kd * (pid->Last_Measure - pid->Measure) / pid->dt;
}

static void f_Derivative_Filter(PIDInstance *pid)
{
    pid->Dout = pid->Dout * pid->dt / (pid->Derivative_LPF_RC + pid->dt) +
                pid->Last_Dout * pid->Derivative_LPF_RC / (pid->Derivative_LPF_RC + pid->dt);
}

static void f_Output_Filter(PIDInstance *pid)
{
    pid->Output = pid->Output * pid->dt / (pid->Output_LPF_RC + pid->dt) +
                  pid->Last_Output * pid->Output_LPF_RC / (pid->Output_LPF_RC + pid->dt);
}

static void f_Output_Limit(PIDInstance *pid)
{
    if (pid->Output > pid->MaxOut)
        pid->Output = pid->MaxOut;
    if (pid->Output < -(pid->MaxOut))
        pid->Output = -(pid->MaxOut);
}

static void f_PID_ErrorHandle(PIDInstance *pid)
{
    if (fabsf(pid->Output) < pid->MaxOut * 0.001f || fabsf(pid->Ref) < 0.0001f)
        return;

    if ((fabsf(pid->Ref - pid->Measure) / fabsf(pid->Ref)) > 0.95f)
        pid->ERRORHandler.ERRORCount++;
    else
        pid->ERRORHandler.ERRORCount = 0;

    if (pid->ERRORHandler.ERRORCount > 500U)
        pid->ERRORHandler.ERRORType = PID_MOTOR_BLOCKED_ERROR;
}

void PIDInit(PIDInstance *pid, PID_Init_Config_s *config)
{
    memset(pid, 0, sizeof(PIDInstance));
    pid->Kp = config->Kp;
    pid->Ki = config->Ki;
    pid->Kd = config->Kd;
    pid->MaxOut = config->MaxOut;
    pid->DeadBand = config->DeadBand;
    pid->Improve = config->Improve;
    pid->IntegralLimit = config->IntegralLimit;
    pid->CoefA = config->CoefA;
    pid->CoefB = config->CoefB;
    pid->Output_LPF_RC = config->Output_LPF_RC;
    pid->Derivative_LPF_RC = config->Derivative_LPF_RC;
    DWT_GetDeltaT(&pid->DWT_CNT);
}

float PIDCalculate(PIDInstance *pid, float measure, float ref)
{
    if (pid->Improve & PID_ErrorHandle)
        f_PID_ErrorHandle(pid);

    pid->dt = DWT_GetDeltaT(&pid->DWT_CNT);
    if (pid->dt <= 0.0f)
        pid->dt = 0.001f;

    pid->Measure = measure;
    pid->Ref = ref;
    pid->Err = pid->Ref - pid->Measure;

    if (fabsf(pid->Err) > pid->DeadBand)
    {
        pid->Pout = pid->Kp * pid->Err;
        pid->ITerm = pid->Ki * pid->Err * pid->dt;
        pid->Dout = pid->Kd * (pid->Err - pid->Last_Err) / pid->dt;

        if (pid->Improve & PID_Trapezoid_Intergral)
            f_Trapezoid_Intergral(pid);
        if (pid->Improve & PID_ChangingIntegrationRate)
            f_Changing_Integration_Rate(pid);
        if (pid->Improve & PID_Derivative_On_Measurement)
            f_Derivative_On_Measurement(pid);
        if (pid->Improve & PID_DerivativeFilter)
            f_Derivative_Filter(pid);
        if (pid->Improve & PID_Integral_Limit)
            f_Integral_Limit(pid);

        pid->Iout += pid->ITerm;
        pid->Output = pid->Pout + pid->Iout + pid->Dout;

        if (pid->Improve & PID_OutputFilter)
            f_Output_Filter(pid);

        f_Output_Limit(pid);
    }
    else
    {
        pid->Output = 0.0f;
        pid->ITerm = 0.0f;
    }

    pid->Last_Measure = pid->Measure;
    pid->Last_Output = pid->Output;
    pid->Last_Dout = pid->Dout;
    pid->Last_Err = pid->Err;
    pid->Last_ITerm = pid->ITerm;

    return pid->Output;
}

float PIDCalculate1(PIDInstance *pid, float measure, float ref)
{
    if (pid->Improve & PID_ErrorHandle)
        f_PID_ErrorHandle(pid);

    pid->dt = DWT_GetDeltaT(&pid->DWT_CNT);
    if (pid->dt <= 0.0f)
        pid->dt = 0.001f;

    pid->Measure = measure;
    pid->Ref = ref;
    pid->Err = pid->Ref - pid->Measure;

    if (fabsf(pid->Err) > pid->DeadBand)
    {
        float deltaP = pid->Kp * (pid->Err - pid->Last_Err);
        float deltaI = pid->Ki * pid->Err * pid->dt;
        float deltaD = pid->Kd * (pid->Err - 2.0f * pid->Last_Err + pid->Last_Last_Err) / pid->dt;

        pid->Output = pid->Last_Output + deltaP + deltaI + deltaD;

        if (pid->Improve & PID_OutputFilter)
            f_Output_Filter(pid);

        f_Output_Limit(pid);
    }
    else
    {
        pid->Output = pid->Last_Output;
    }

    pid->Last_Last_Err = pid->Last_Err;
    pid->Last_Err = pid->Err;
    pid->Last_Output = pid->Output;

    return pid->Output;
}

float PID_increment(PIDInstance *PID, float measure, float ref)
{
    PID->Measure = measure;
    PID->Ref = ref;
    PID->Err = PID->Ref - PID->Measure;
    PID->Output += PID->Kp * (PID->Err - PID->Err1) + PID->Ki * PID->Err +
                   PID->Kd * (PID->Err - 2.0f * PID->Err1 + PID->Err2);
    PID->Err2 = PID->Err1;
    PID->Err1 = PID->Err;
    f_Output_Limit(PID);
    return PID->Output;
}
