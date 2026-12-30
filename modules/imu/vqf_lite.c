#include "vqf_lite.h"
#include <math.h>
#include <string.h>

/* Six-axis VQF (Laidig & Seel): separate gyro integration from inclination
 * correction so the accelerometer low-pass sees a non-rotating frame. */
static float norm2(const float v[3])
{
    return v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
}

static void compose(float out[4], const float a[4], const float b[4])
{
    float w = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    float x = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    float y = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    float z = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
    float scale = 1.0f / sqrtf(w*w + x*x + y*y + z*z);
    out[0] = w*scale;
    out[1] = x*scale;
    out[2] = y*scale;
    out[3] = z*scale;
}

static void rotate(const float q[4], const float v[3], float out[3])
{
    const float x = 2*(q[2]*v[2] - q[3]*v[1]);
    const float y = 2*(q[3]*v[0] - q[1]*v[2]);
    const float z = 2*(q[1]*v[1] - q[2]*v[0]);
    out[0] = v[0] + q[0]*x + q[2]*z - q[3]*y;
    out[1] = v[1] + q[0]*y + q[3]*x - q[1]*z;
    out[2] = v[2] + q[0]*z + q[1]*y - q[2]*x;
}

void VQFInit(VQFLite *s, float period, float tau)
{
    *s = (VQFLite){.gyr={1}, .tilt={1}, .q={1}};
    s->k = tanf(0.70710678f * period / tau);
    s->gain = 1.0f / (1.0f + s->k*(1.41421356f + s->k));
}

static void leave_rest(VQFLite *s)
{
    s->rest_time = 0;
    memset(&s->window, 0, sizeof(s->window));
}

/* Non-overlapping 100 ms windows. Do not learn from an unfinished window:
 * a movement late in it invalidates all its samples, not the learned bias. */
static void update_bias(VQFLite *s, const float gyro[3], const float acc[3], float dt)
{
    const float window_s = 0.1f, settle_s = 1.5f, bias_tau_s = 10.0f;
    const float hard_rate = 0.06f, hard_acc_error = 1.2f, gravity = 9.81f;
    const float max_rate_rms = 0.015f, max_mean_rate = 0.008f; /* rad/s */
    const float max_acc_std = 0.18f, max_delta = 0.25f, max_g_error = 0.3f; /* m/s² */
    float rate_sq = norm2(gyro), acc_sq = norm2(acc);
    if (rate_sq > hard_rate*hard_rate ||
        fabsf(acc_sq-gravity*gravity) > 2*gravity*hard_acc_error)
    {
        leave_rest(s);
        return;
    }
    for (int i = 0; i < 3; ++i)
    {
        s->window.gyro[i] += gyro[i];
        s->window.acc[i] += acc[i];
    }
    s->window.rate_sq += rate_sq;
    s->window.acc_sq += acc_sq;
    ++s->window.count;
    s->window.elapsed += dt;
    if (s->window.elapsed < window_s)
        return;

    float inv = 1.0f/s->window.count, mean_acc[3], mean_rate[3], diff[3];
    for (int i = 0; i < 3; ++i)
    {
        mean_acc[i] = s->window.acc[i]*inv;
        mean_rate[i] = s->window.gyro[i]*inv;
        diff[i] = mean_acc[i] - s->rest_acc[i];
    }
    float g2 = norm2(mean_acc);
    if (s->window.rate_sq*inv > max_rate_rms*max_rate_rms ||
        norm2(mean_rate) > max_mean_rate*max_mean_rate ||
        s->window.acc_sq*inv - g2 > max_acc_std*max_acc_std ||
        fabsf(g2-gravity*gravity) > 2*gravity*max_g_error ||
        (s->rest_time > 0 && norm2(diff) > max_delta*max_delta))
    {
        leave_rest(s);
        return;
    }
    if (s->rest_time == 0)
        memcpy(s->rest_acc, mean_acc, sizeof(mean_acc));
    if (s->rest_time < settle_s)
        s->rest_time += s->window.elapsed;
    else
    {
        float gain = s->window.elapsed / (bias_tau_s + s->window.elapsed);
        for (int i = 0; i < 3; ++i)
            s->bias[i] += gain * (mean_rate[i] - s->bias[i]);
        ++s->bias_updates;
    }
    memset(&s->window, 0, sizeof(s->window));
}

void VQFUpdate(VQFLite *s, const float gyro[3], const float acc[3], float dt)
{
    if (!(dt > 0 && dt <= 0.1f) || !isfinite(norm2(gyro)))
    {
        leave_rest(s);
        return;
    }
    const int valid_acc = isfinite(norm2(acc)) && norm2(acc) > 1e-6f;
    const float max_sample_gap_s = 0.01f;
    if (valid_acc && dt <= max_sample_gap_s)
        update_bias(s, gyro, acc, dt);
    else
        leave_rest(s);

    float dq[4] = {1};
    for (int i = 0; i < 3; ++i)
        dq[i+1] = (gyro[i] - s->bias[i]) * (0.5f*dt);
    const float h2 = norm2(dq+1);
    if (h2 < 0.0025f)
        dq[0] -= h2 / 3.0f; /* normalized [h*cot(h), axis*h] */
    else
    {
        const float h = sqrtf(h2), scale = sinf(h)/h;
        dq[0] = cosf(h);
        for (int i = 1; i < 4; ++i)
            dq[i] *= scale;
    }
    compose(s->gyr, s->gyr, dq);

    if (valid_acc)
    {
        float a[3], filtered[3];
        rotate(s->gyr, acc, a);
        if (!s->aligned)
            memcpy(s->low, a, sizeof(a));
        /* Trapezoidal state-variable Butterworth: avoid subtracting nearly
         * equal direct-form coefficients at 500 Hz in single precision. */
        for (int i = 0; i < 3; ++i)
        {
            float band = s->gain * (s->band[i] + s->k*(a[i]-s->low[i]));
            filtered[i] = s->low[i] + s->k*band;
            s->band[i] = 2*band - s->band[i];
            s->low[i] += 2*s->k*band;
        }
        rotate(s->tilt, filtered, a);
        float len = sqrtf(norm2(a));
        if (len > 1e-4f)
        {
            float correction[4] = {len+a[2], a[1], -a[0], 0};
            if (correction[0] < 1e-6f*len)
            {
                correction[0] = correction[2] = 0;
                correction[1] = 1;
            }
            compose(s->tilt, correction, s->tilt);
            s->aligned = 1;
        }
    }
    compose(s->q, s->tilt, s->gyr);
}
