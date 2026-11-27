#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "user_lib.h"
#include "main.h"

void *zmalloc(size_t size)
{
    void *ptr = malloc(size);
    if (ptr != NULL)
        memset(ptr, 0, size);
    return ptr;
}

float Sqrt(float x)
{
    float y;
    float delta;
    float maxError;

    if (x <= 0.0f)
        return 0.0f;

    y = x * 0.5f;
    maxError = x * 0.001f;

    do
    {
        delta = (y * y) - x;
        y -= delta / (2.0f * y);
    } while (delta > maxError || delta < -maxError);

    return y;
}

float abs_limit(float num, float Limit)
{
    if (num > Limit)
        return Limit;
    if (num < -Limit)
        return -Limit;
    return num;
}

float sign(float value)
{
    return (value >= 0.0f) ? 1.0f : -1.0f;
}

float float_deadband(float Value, float minValue, float maxValue)
{
    if (Value < maxValue && Value > minValue)
        return 0.0f;
    return Value;
}

float float_constrain(float Value, float minValue, float maxValue)
{
    if (Value < minValue)
        return minValue;
    if (Value > maxValue)
        return maxValue;
    return Value;
}

int16_t int16_constrain(int16_t Value, int16_t minValue, int16_t maxValue)
{
    if (Value < minValue)
        return minValue;
    if (Value > maxValue)
        return maxValue;
    return Value;
}

float loop_float_constrain(float Input, float minValue, float maxValue)
{
    if (maxValue < minValue)
        return Input;

    float len = maxValue - minValue;
    if (Input > maxValue)
    {
        while (Input > maxValue)
            Input -= len;
    }
    else if (Input < minValue)
    {
        while (Input < minValue)
            Input += len;
    }
    return Input;
}

float theta_format(float Ang)
{
    return loop_float_constrain(Ang, -180.0f, 180.0f);
}

int float_rounding(float raw)
{
    int integer = (int)raw;
    float decimal = raw - (float)integer;
    if (decimal > 0.5f)
        integer++;
    else if (decimal < -0.5f)
        integer--;
    return integer;
}

float *Norm3d(float *v)
{
    float len = Sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len > 1e-6f)
    {
        v[0] /= len;
        v[1] /= len;
        v[2] /= len;
    }
    return v;
}

float NormOf3d(float *v)
{
    return Sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

void Cross3d(float *v1, float *v2, float *res)
{
    res[0] = v1[1] * v2[2] - v1[2] * v2[1];
    res[1] = v1[2] * v2[0] - v1[0] * v2[2];
    res[2] = v1[0] * v2[1] - v1[1] * v2[0];
}

float Dot3d(float *v1, float *v2)
{
    return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
}

float AverageFilter(float new_data, float *buf, uint8_t len)
{
    if (len == 0U)
        return new_data;

    float sum = 0.0f;
    for (uint8_t i = 0; i < len - 1U; i++)
    {
        buf[i] = buf[i + 1U];
        sum += buf[i];
    }
    buf[len - 1U] = new_data;
    sum += new_data;
    return sum / (float)len;
}

void MatInit(mat *m, uint8_t row, uint8_t col)
{
    m->numCols = col;
    m->numRows = row;
    m->pData = (float *)zmalloc((size_t)row * (size_t)col * sizeof(float));
}
