#ifndef GENERAL_DEF_H
#define GENERAL_DEF_H

/* 通用物理量换算宏定义,兼容 math.h */

#ifndef PI
#define PI 3.1415926535f
#endif
#define PI2 (PI * 2.0f)

#define RAD_2_DEGREE 57.2957795f    /* [deg/rad] 180 / pi */
#define DEGREE_2_RAD 0.01745329252f /* [rad/deg] pi / 180 */

#define RPM_2_ANGLE_PER_SEC 6.0f       /* [(deg/s)/RPM] 360 / 60 */
#define RPM_2_RAD_PER_SEC 0.104719755f /* [(rad/s)/RPM] 2*pi / 60 */

#endif /* GENERAL_DEF_H */
