#include "vqf_lite.h"
#include <assert.h>
#include <math.h>

int main(void)
{
    VQFLite f;
    const float dt = 0.002f, g = 9.81f, half_pi = 1.57079633f;
    const float zero[3] = {0}, up[3] = {0,0,g};
    const float poses[][3] = {{0,0,g}, {g,0,0}, {0,-g,0}, {0,0,-g}};
    for (unsigned i = 0; i < sizeof(poses)/sizeof(*poses); ++i)
    {
        VQFInit(&f, dt, 3);
        VQFUpdate(&f, zero, poses[i], dt);
        const float *q = f.q;
        float z = 2*(q[1]*q[3]-q[0]*q[2])*poses[i][0] +
                  2*(q[2]*q[3]+q[0]*q[1])*poses[i][1] +
                  (1-2*(q[1]*q[1]+q[2]*q[2]))*poses[i][2];
        assert(fabsf(z-g) < 1e-4f);
    }

    VQFInit(&f, dt, 3);
    VQFUpdate(&f, zero, up, dt);
    for (int i = 1; i <= 500; ++i)
    {
        float angle = i*dt*half_pi;
        float a[] = {0, g*sinf(angle), g*cosf(angle)};
        VQFUpdate(&f, (float[]){half_pi,0,0}, a, dt);
    }
    assert(fabsf(f.q[1]-0.70710678f) < 1e-4f);
    assert(f.bias[0] == 0);

    VQFInit(&f, dt, 3);
    for (int i = 0; i < 500; ++i)
        VQFUpdate(&f, (float[]){0,0,half_pi}, up, dt);
    assert(fabsf(f.q[3]-0.70710678f) < 1e-4f);
    for (int i = 0; i < 30000; ++i)
        VQFUpdate(&f, (float[]){0.005f,0,0}, up, dt);
    assert(fabsf(f.bias[0]-0.005f) < 0.0001f);
    assert(fabsf(f.q[1])+fabsf(f.q[2]) < 0.001f);
    /* Vertical board with isolated spikes above the old per-sample limits. */
    VQFInit(&f, dt, 3);
    for (int i = 0; i < 5000; ++i)
    {
        float spike = i % 100 == 0 ? 1.0f : 0.0f;
        VQFUpdate(&f, (float[]){0.003f,0.02f*spike,0},
                  (float[]){g,0.35f*spike,0}, dt);
    }
    assert(f.bias_updates > 0 && f.bias[0] > 0.001f);
    float previous = f.bias[0];
    unsigned updates = f.bias_updates;
    VQFUpdate(&f, (float[]){0,0,1}, poses[1], dt);
    assert(f.rest_time == 0 && f.bias[0] == previous);
    /* Sustained slow yaw and vibration must not be absorbed as bias. */
    for (int i = 0; i < 2000; ++i)
        VQFUpdate(&f, (float[]){0,0,0.012f}, up, dt);
    assert(f.bias_updates == updates);
    for (int i = 0; i < 2000; ++i)
        VQFUpdate(&f, zero, (float[]){i%2 ? 0.4f : -0.4f,0,g}, dt);
    assert(f.bias_updates == updates);
    for (int i = 0; i < 1000; ++i)
        VQFUpdate(&f, zero, up, dt);
    assert(f.bias_updates > updates);
    VQFUpdate(&f, zero, zero, dt);
    assert(f.rest_time == 0 && f.window.count == 0);
    return 0;
}
