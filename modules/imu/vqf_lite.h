#ifndef VQF_LITE_H
#define VQF_LITE_H

/* Scalar-first, active body-to-earth rotation. Inputs: rad/s, m/s^2, s. */
typedef struct
{
    float gyr[4], tilt[4], q[4];
    float low[3], band[3], bias[3], rest_acc[3];
    struct {
        float gyro[3], acc[3], rate_sq, acc_sq, elapsed;
        unsigned count;
    } window;
    unsigned bias_updates;
    float rest_time, k, gain;
    int aligned;
} VQFLite;

void VQFInit(VQFLite *s, float period, float tau);
void VQFUpdate(VQFLite *s, const float gyro[3], const float acc[3], float dt);

#endif
