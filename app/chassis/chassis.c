#include "chassis.h"
#include <math.h>
#include <string.h>
#include "i2c.h"
#include "tim.h"
#include "robot_def.h"
#include "message_center.h"
#include "pca9685.h"
#include "bsp_log.h"

#if defined(ROBOT_BOARD_MASTER)
#include "bm50_motor.h"
#elif defined(ROBOT_BOARD_SLAVE)
#include "mg310_motor.h"
#endif

static Publisher_t *chassis_pub = NULL;
static Subscriber_t *chassis_sub = NULL;
static Chassis_Ctrl_Cmd_s chassis_cmd_recv;
static Chassis_Upload_Data_s chassis_feedback_data;

static PCA9685Instance *board_pca9685 = NULL;

#if defined(ROBOT_BOARD_MASTER)
static BM50MotorInstance *bm50_motors[ROBOT_LOCAL_MOTOR_CNT] = {NULL};
#elif defined(ROBOT_BOARD_SLAVE)
static MG310MotorInstance *mg310_motors[ROBOT_LOCAL_MOTOR_CNT] = {NULL};
#endif

/* 4路硬件编码器定时器映射表(TIM1~TIM4与本板4路电机一一对应) */
static TIM_HandleTypeDef *const local_encoder_tims[ROBOT_LOCAL_MOTOR_CNT] = {
    &htim1,
    &htim2,
    &htim3,
    &htim4,
};

#if defined(ROBOT_BOARD_MASTER)
/* 主机板 PCA9685 通道分配表（4x BM50，PWM/DIR/BRAKE 已空载核对） */
typedef struct
{
    uint8_t pwm_ch;
    uint8_t dir_ch;
    uint8_t brake_ch;
} BM50_Channel_Map_s;

static const BM50_Channel_Map_s bm50_ch_map[ROBOT_LOCAL_MOTOR_CNT] = {
    {.pwm_ch = 0U, .dir_ch = 1U,  .brake_ch = 2U},
    {.pwm_ch = 3U, .dir_ch = 4U,  .brake_ch = 5U},
    {.pwm_ch = 6U, .dir_ch = 7U,  .brake_ch = 8U},
    {.pwm_ch = 9U, .dir_ch = 10U, .brake_ch = 11U},
};
#elif defined(ROBOT_BOARD_SLAVE)
/* 从机板 PCA9685 通道分配表(4x MG310): 实测两路均为桥臂输入, 双低停止,
 * 单路PWM+另一路低转动; 编码器正方向对应 ph_ch 通道有效, 故保持原映射不可对调. */
typedef struct
{
    uint8_t pwm_ch;
    uint8_t ph_ch;
} MG310_Channel_Map_s;

static const MG310_Channel_Map_s mg310_ch_map[ROBOT_LOCAL_MOTOR_CNT] = {
    {.pwm_ch = 0U, .ph_ch = 1U},
    {.pwm_ch = 2U, .ph_ch = 3U},
    {.pwm_ch = 4U, .ph_ch = 5U},
    {.pwm_ch = 6U, .ph_ch = 7U},
};
#endif

void ChassisInit(void)
{
    memset(&chassis_cmd_recv, 0, sizeof(chassis_cmd_recv));
    memset(&chassis_feedback_data, 0, sizeof(chassis_feedback_data));
    chassis_cmd_recv.mode = CHASSIS_STOP;

    chassis_sub = SubRegister(TOPIC_CHASSIS_CMD, sizeof(Chassis_Ctrl_Cmd_s));
    chassis_pub = PubRegister(TOPIC_CHASSIS_FEED, sizeof(Chassis_Upload_Data_s));

    PCA9685_Init_Config_s pca_cfg = {
        .iic_config = {
            .handle = &hi2c1,
            .dev_address = ROBOT_PCA9685_I2C_ADDR_7BIT,
            .work_mode = IIC_BLOCK_MODE,
        },
#if defined(ROBOT_BOARD_MASTER)
        .pwm_freq_hz = ROBOT_BM50_PWM_FREQ_HZ,
#else
        .pwm_freq_hz = ROBOT_MG310_PWM_FREQ_HZ,
#endif
        .osc_clock_hz = PCA9685_INTERNAL_OSC_HZ,
        .use_ext_clk = 0U,
        .open_drain = 0U,
    };
    board_pca9685 = PCA9685Register(&pca_cfg);
    if (board_pca9685 == NULL)
    {
        LOGERROR("[chassis] PCA9685Register failed");
        return;
    }

    for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
    {
#if defined(ROBOT_BOARD_MASTER)
        BM50_Motor_Init_Config_s motor_cfg = {
            .controller_param_init_config = {
                .angle_PID = {
                    .Kp = ROBOT_BM50_ANGLE_KP,
                    .Ki = ROBOT_BM50_ANGLE_KI,
                    .Kd = ROBOT_BM50_ANGLE_KD,
                    .MaxOut = ROBOT_BM50_ANGLE_MAX_OUT,
                    .DeadBand = 0.0f,
                    .Improve = PID_Derivative_On_Measurement,
                },
                .speed_PID = {
                    .Kp = ROBOT_BM50_SPEED_KP,
                    .Ki = ROBOT_BM50_SPEED_KI,
                    .Kd = ROBOT_BM50_SPEED_KD,
                    .MaxOut = ROBOT_BM50_SPEED_MAX_OUT,
                    .DeadBand = 0.0f,
                    .Improve = (PID_Improvement_e)(PID_Integral_Limit | PID_Trapezoid_Intergral),
                    .IntegralLimit = ROBOT_BM50_SPEED_INT_LIMIT,
                },
            },
            .controller_setting_init_config = {
                .outer_loop_type = ANGLE_LOOP,
                .close_loop_type = ANGLE_AND_SPEED_LOOP,
                .motor_reverse_flag = MOTOR_DIRECTION_NORMAL,
                .feedback_reverse_flag = FEEDBACK_DIRECTION_NORMAL,
                .angle_feedback_source = MOTOR_FEED,
                .speed_feedback_source = MOTOR_FEED,
                .feedforward_flag = FEEDFORWARD_NONE,
            },
            .motor_type = BM50,
            .pca9685 = board_pca9685,
            .pwm_ch = bm50_ch_map[i].pwm_ch,
            .dir_ch = bm50_ch_map[i].dir_ch,
            .brake_ch = bm50_ch_map[i].brake_ch,
            .use_encoder = 1U,
            .encoder_config = {
                .bsp_config = {
                    .htim = local_encoder_tims[i],
                },
                .counts_per_rev = ROBOT_BM50_COUNTS_PER_REV,
                .reverse_flag = 0U,
                .speed_window_s = ROBOT_ENCODER_SPEED_WINDOW_S,
                .speed_lpf_rc_s = ROBOT_ENCODER_LPF_RC_S,
                .speed_deadband_rad_s = ROBOT_ENCODER_DEADBAND_RAD_S,
                .max_ticks_per_s = ROBOT_BM50_MAX_TICKS_PER_S,
            },
        };
        bm50_motors[i] = BM50MotorInit(&motor_cfg);
        if (bm50_motors[i] != NULL)
        {
            BM50MotorStop(bm50_motors[i]);
        }
        else
        {
            LOGERROR("[chassis] BM50[%u] init failed", (unsigned)i);
        }
#elif defined(ROBOT_BOARD_SLAVE)
        MG310_Motor_Init_Config_s motor_cfg = {
            .controller_param_init_config = {
                .angle_PID = {
                    .Kp = ROBOT_MG310_ANGLE_KP,
                    .Ki = ROBOT_MG310_ANGLE_KI,
                    .Kd = ROBOT_MG310_ANGLE_KD,
                    .MaxOut = ROBOT_MG310_ANGLE_MAX_OUT,
                    .DeadBand = ROBOT_MG310_ANGLE_DEADBAND,
                    .Improve = PID_Derivative_On_Measurement,
                },
                .speed_PID = {
                    .Kp = ROBOT_MG310_SPEED_KP,
                    .Ki = ROBOT_MG310_SPEED_KI,
                    .Kd = ROBOT_MG310_SPEED_KD,
                    .MaxOut = ROBOT_MG310_SPEED_MAX_OUT,
                    .DeadBand = 0.0f,
                    .Improve = PID_Integral_Limit,
                    .IntegralLimit = ROBOT_MG310_SPEED_INT_LIMIT,
                },
            },
            .controller_setting_init_config = {
                .outer_loop_type = ANGLE_LOOP,
                .close_loop_type = ANGLE_AND_SPEED_LOOP,
                .motor_reverse_flag = MOTOR_DIRECTION_NORMAL,
                .feedback_reverse_flag = FEEDBACK_DIRECTION_NORMAL,
                .angle_feedback_source = MOTOR_FEED,
                .speed_feedback_source = MOTOR_FEED,
                .feedforward_flag = FEEDFORWARD_NONE,
            },
            .motor_type = MG310,
            .pca9685 = board_pca9685,
            .driver_type = MG310_DRIVER_DRV8701,
            .pwm_ch = mg310_ch_map[i].pwm_ch,
            .ph_ch = mg310_ch_map[i].ph_ch,
            .in1_ch = PCA9685_CH_UNUSED,
            .in2_ch = PCA9685_CH_UNUSED,
            .ph_reverse = 0U,
            .pos_vel_ff_gain = ROBOT_MG310_POS_VEL_FF,
            .speed_ff_gain = ROBOT_MG310_SPEED_FF,
            .fric_kinetic = ROBOT_MG310_FRIC_KINETIC,
            .fric_static = ROBOT_MG310_FRIC_STATIC,
            .fric_break_speed = ROBOT_MG310_FRIC_BREAK_SPEED,
            .use_encoder = 1U,
            .encoder_config = {
                .bsp_config = {
                    .htim = local_encoder_tims[i],
                },
                .counts_per_rev = MG310_DEFAULT_CNT_PER_REV,
                .reverse_flag = 0U,
                .speed_window_s = ROBOT_ENCODER_SPEED_WINDOW_S,
                .speed_lpf_rc_s = ROBOT_ENCODER_LPF_RC_S,
                .speed_deadband_rad_s = ROBOT_ENCODER_DEADBAND_RAD_S,
                .max_ticks_per_s = ROBOT_MG310_MAX_TICKS_PER_S,
            },
        };
        mg310_motors[i] = MG310MotorInit(&motor_cfg);
        if (mg310_motors[i] != NULL)
        {
            MG310MotorStop(mg310_motors[i]);
        }
        else
        {
            LOGERROR("[chassis] MG310[%u] init failed", (unsigned)i);
        }
#endif
    }

#if defined(ROBOT_BOARD_MASTER)
    LOGINFO("[chassis] MASTER board init done (4x BM50)");
#else
    LOGINFO("[chassis] SLAVE board init done (4x MG310)");
#endif
}

void ChassisTask(void)
{
    (void)SubGetMessage(chassis_sub, &chassis_cmd_recv);

    for (uint8_t i = 0U; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
    {
#if defined(ROBOT_BOARD_MASTER)
        if (bm50_motors[i] == NULL)
        {
            chassis_feedback_data.motor_angle[i] = 0.0f;
            chassis_feedback_data.motor_speed[i] = 0.0f;
            continue;
        }

        if (chassis_cmd_recv.mode == CHASSIS_STOP)
        {
            if (bm50_motors[i]->stop_flag != MOTOR_STOP)
            {
                BM50MotorStop(bm50_motors[i]);
            }
        }
        else
        {
            if (bm50_motors[i]->stop_flag == MOTOR_STOP)
            {
                BM50MotorEnable(bm50_motors[i]);
            }
            BM50MotorSetRef(bm50_motors[i], chassis_cmd_recv.target_angle[i]);
        }

        chassis_feedback_data.motor_angle[i] = bm50_motors[i]->measure.total_angle;
        chassis_feedback_data.motor_speed[i] = bm50_motors[i]->measure.speed_rad_s;
#elif defined(ROBOT_BOARD_SLAVE)
        if (mg310_motors[i] == NULL)
        {
            chassis_feedback_data.motor_angle[i] = 0.0f;
            chassis_feedback_data.motor_speed[i] = 0.0f;
            continue;
        }

        if (chassis_cmd_recv.mode == CHASSIS_STOP)
        {
            if (mg310_motors[i]->stop_flag != MOTOR_STOP)
            {
                MG310MotorStop(mg310_motors[i]);
            }
        }
        else
        {
            if (mg310_motors[i]->stop_flag == MOTOR_STOP)
            {
                MG310MotorEnable(mg310_motors[i]);
            }
            MG310MotorSetRef(mg310_motors[i], chassis_cmd_recv.target_angle[i]);
            MG310MotorSetVelFF(mg310_motors[i], chassis_cmd_recv.target_velocity[i]);
        }
        if (chassis_cmd_recv.mode == CHASSIS_STOP)
        {
            MG310MotorSetVelFF(mg310_motors[i], 0.0f);
        }

        chassis_feedback_data.motor_angle[i] = mg310_motors[i]->measure.total_angle;
        chassis_feedback_data.motor_speed[i] = mg310_motors[i]->measure.speed_rad_s;
#endif
    }

    (void)PubPushMessage(chassis_pub, &chassis_feedback_data);
}

#if ROBOT_MASTER_DIAGNOSTIC || ROBOT_SLAVE_DIAGNOSTIC
/* A SWD override lasts only until the next reset. */
#if defined(ROBOT_BOARD_MASTER)
enum { BENCH_OFF, BENCH_PWM, BENCH_DIR_A, BENCH_DIR_B, BENCH_RESTORE };
enum { BENCH_CHANNELS = 3U * ROBOT_LOCAL_MOTOR_CNT };
#else
enum { BENCH_OFF, BENCH_PWM, BENCH_PWM_REVERSE, BENCH_HALF, BENCH_RESTORE };
enum { BENCH_CHANNELS = 2U * ROBOT_LOCAL_MOTOR_CNT };
#define ROBOT_BENCH_START_MODE BENCH_OFF
#endif
static volatile uint32_t pwm_test_request = ROBOT_BENCH_START_MODE;
static volatile uint32_t pwm_test_active, pwm_test_error;
static volatile uint8_t pwm_test_prescale;

static int BenchDuty(uint32_t mode)
{
#if defined(ROBOT_BOARD_MASTER)
    static const uint8_t dir_a[ROBOT_LOCAL_MOTOR_CNT] = {1U, 0U, 1U, 0U};
    static const uint8_t brake_a[ROBOT_LOCAL_MOTOR_CNT] = {0U, 1U, 1U, 0U};
    const int pin_test = mode == BENCH_DIR_A || mode == BENCH_DIR_B;
    const uint8_t invert = mode == BENCH_DIR_B;
#endif
    static const uint8_t high_percent[ROBOT_LOCAL_MOTOR_CNT] = {20U, 40U, 60U, 80U};
    uint8_t regs[BENCH_CHANNELS * 4U] = {0};
    for (unsigned i = 0; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
    {
        const uint16_t duty = (PCA9685_PWM_FULL_SCALE * high_percent[i] + 50U) / 100U;
#if defined(ROBOT_BOARD_MASTER)
        PCA9685SetPinLevel(board_pca9685, bm50_ch_map[i].dir_ch, pin_test ? (dir_a[i] ^ invert) : 1U);
        PCA9685SetPinLevel(board_pca9685, bm50_ch_map[i].brake_ch, pin_test ? (brake_a[i] ^ invert) : 0U);
        PCA9685SetDuty12Bit(board_pca9685, bm50_ch_map[i].pwm_ch,
                            mode == BENCH_PWM ? duty : PCA9685_PWM_FULL_SCALE);
#else
        /* DRV8701E: EN low stops the output. Change PH only with EN low. */
        if (mode == BENCH_HALF)
        {
            PCA9685SetPinLevel(board_pca9685, mg310_ch_map[i].ph_ch, 1U);
            PCA9685SetDuty12Bit(board_pca9685, mg310_ch_map[i].pwm_ch, PCA9685_PWM_FULL_SCALE / 2U);
            continue;
        }
        if (mode != BENCH_OFF)
            PCA9685SetPinLevel(board_pca9685, mg310_ch_map[i].ph_ch,
                               (i % 2U) == (mode == BENCH_PWM_REVERSE));
        PCA9685SetDuty12Bit(board_pca9685, mg310_ch_map[i].pwm_ch, mode == BENCH_OFF ? 0U : duty);
#endif
    }
    PCA9685Flush(board_pca9685);
    IICAccessMem(board_pca9685->iic, PCA9685_REG_LED0_ON_L, regs, sizeof(regs), IIC_READ_MEM, 1U);
    for (unsigned i = 0; i < sizeof(regs); ++i)
        if (regs[i] != board_pca9685->ch_reg_cache[i])
            return 0;
    return 1;
}

static int BenchPwmActive(void)
{
    const uint32_t request = pwm_test_request;
    if (pwm_test_active == BENCH_OFF && request == BENCH_OFF)
        return 0;
    if (request >= BENCH_PWM && request < BENCH_RESTORE &&
        chassis_cmd_recv.mode == CHASSIS_STOP && pwm_test_active != BENCH_RESTORE)
    {
        if (pwm_test_active == request)
            return 1;
        uint8_t scale = 0;
        pwm_test_error = 0;
        IICAccessMem(board_pca9685->iic, PCA9685_REG_PRE_SCALE, &scale, 1U, IIC_READ_MEM, 1U);
        pwm_test_prescale = scale;
        if (scale != board_pca9685->prescale || !BenchDuty(BENCH_OFF))
            pwm_test_error = 1U;
        else if (BenchDuty(request))
        {
            pwm_test_active = request;
            return 1;
        }
        else
            pwm_test_error = 2U;
    }
    pwm_test_request = BENCH_OFF;
    /* Force a physical retry even if the cache already says STOP. */
    board_pca9685->dirty_mask |= (1U << BENCH_CHANNELS) - 1U;
    if (!BenchDuty(BENCH_OFF))
    {
        pwm_test_error = 3U;
        pwm_test_active = BENCH_RESTORE;
        return 1;
    }
    pwm_test_active = BENCH_OFF;
    return 0;
}
#endif

#if ROBOT_MG310_FIXED
enum { FIXED_INDEX = 2U, FIXED_MAX_PERCENT = 50U };
static volatile uint32_t fixed_enable, fixed_target_percent, fixed_active_percent;
static volatile uint32_t fixed_off_verified, fixed_fault;

/* Always send all four EN/PH pairs, including retries after a bus error. */
static int FixedWrite(uint16_t duty)
{
    enum { CHANNELS = 2U * ROBOT_LOCAL_MOTOR_CNT };
    uint8_t actual[CHANNELS * 4U] = {0};
    for (unsigned i = 0; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
    {
        PCA9685SetDuty12Bit(board_pca9685, mg310_ch_map[i].pwm_ch, i == FIXED_INDEX ? duty : 0U);
        PCA9685SetPinLevel(board_pca9685, mg310_ch_map[i].ph_ch, i == FIXED_INDEX);
    }
    board_pca9685->dirty_mask |= (1U << CHANNELS) - 1U;
    PCA9685Flush(board_pca9685);
    IICAccessMem(board_pca9685->iic, PCA9685_REG_LED0_ON_L, actual, sizeof(actual), IIC_READ_MEM, 1U);
    return board_pca9685->iic->handle->ErrorCode == HAL_I2C_ERROR_NONE &&
           memcmp(actual, board_pca9685->ch_reg_cache, sizeof(actual)) == 0;
}

static void FixedDutyTask(void)
{
    const uint32_t percent = fixed_target_percent;
    if (fixed_enable == 1U && !fixed_fault && chassis_cmd_recv.mode == CHASSIS_STOP &&
        percent > 0U && percent <= FIXED_MAX_PERCENT)
    {
        if (fixed_active_percent == percent)
            return;
        /* A live change drops enable; a new start requires verified EN low. */
        if (fixed_off_verified && !fixed_active_percent)
        {
            fixed_off_verified = 0U;
            if (FixedWrite((percent * PCA9685_PWM_FULL_SCALE + 50U) / 100U))
            {
                fixed_active_percent = percent;
                return;
            }
            fixed_fault = 1U;
        }
    }
    fixed_enable = 0U;
    if (!fixed_off_verified)
    {
        fixed_off_verified = FixedWrite(0U);
        if (fixed_off_verified)
            fixed_active_percent = 0U;
        else
            fixed_fault = 1U;
    }
}
#endif

#if defined(ROBOT_BOARD_SLAVE) && ROBOT_MG310_TUNE
/* Channel 2 (TIM3) bench tuning. Writes here take effect immediately; set
 * tune_enable=0 and read back before changing targets or gains. */
enum { TUNE_INDEX = 2U, TUNE_OFF, TUNE_DETECT, TUNE_SETTLE, TUNE_RUN, TUNE_FAULT };
enum { TUNE_DETECT_DUTY = 1024, TUNE_DETECT_MS = 140U, TUNE_SETTLE_MS = 120U };

volatile uint32_t tune_enable, tune_mode, tune_state, tune_fault, tune_sign;
volatile float tune_vel_target, tune_vel_amp, tune_vel_freq;
volatile float tune_pos_target, tune_pos_amp, tune_pos_freq;
volatile float tune_kp_v = 30.0f, tune_ki_v = 250.0f, tune_kd_v = 0.0f;
volatile float tune_kp_p = 8.0f, tune_ki_p = 1.0f, tune_kd_p = 0.0f;
volatile float tune_pwm_limit = 2048.0f, tune_vel_limit = 15.0f;
volatile float tune_ff_vel = 25.0f, tune_pos_vel_ff = 1.0f;
volatile float tune_ff_fric = 0.0f;
volatile float tune_ff_static = 0.0f;
volatile float tune_ff_break_speed = 0.6f;
volatile float tune_filter_alpha = 1.0f;
volatile float tune_vel_measured, tune_vel_cmd, tune_target_vel;
volatile float tune_pos_measured, tune_target_pos, tune_pwm, tune_time;
volatile uint32_t tune_cycles;
volatile float tune_err_rms, tune_err_max, tune_gain, tune_phase_lag_deg, tune_sat_ratio;
volatile uint32_t tune_metric_samples;

static float tune_vel_f, tune_prev_vel, tune_integ_v, tune_pos_integ, tune_time_s;
static uint32_t tune_detect_phase, tune_detect_start, tune_settle_start;
static uint8_t tune_hw_ready, tune_last_dir;
static uint16_t tune_last_mag;
static float tune_sum_e2, tune_max_e, tune_sum_sin, tune_sum_cos;
static uint32_t tune_metric_n, tune_sat_n;

static void TuneResetMetrics(void)
{
    tune_sum_e2 = 0.0f;
    tune_max_e = 0.0f;
    tune_sum_sin = 0.0f;
    tune_sum_cos = 0.0f;
    tune_metric_n = 0U;
    tune_sat_n = 0U;
    tune_err_rms = 0.0f;
    tune_err_max = 0.0f;
    tune_gain = 0.0f;
    tune_phase_lag_deg = 0.0f;
    tune_sat_ratio = 0.0f;
    tune_metric_samples = 0U;
}

static void TuneApply(int32_t pwm)
{
    const uint8_t pin_a = mg310_ch_map[TUNE_INDEX].pwm_ch; /* CH4 */
    const uint8_t pin_b = mg310_ch_map[TUNE_INDEX].ph_ch;  /* CH5 */
    if (!tune_hw_ready)
    {
        /* This driver spins when either input is high with the other low, so
         * both inputs must be driven low to stop. */
        for (unsigned i = 0; i < ROBOT_LOCAL_MOTOR_CNT; ++i)
        {
            PCA9685SetDuty12Bit(board_pca9685, mg310_ch_map[i].pwm_ch, 0U);
            PCA9685SetDuty12Bit(board_pca9685, mg310_ch_map[i].ph_ch, 0U);
        }
        board_pca9685->dirty_mask |= 0x00FFU;
        PCA9685Flush(board_pca9685);
        tune_hw_ready = 1U;
        tune_last_dir = 0U;
        tune_last_mag = 0U;
    }
    if (pwm == 0)
    {
        if (tune_last_mag != 0U)
        {
            PCA9685SetDuty12Bit(board_pca9685, pin_a, 0U);
            PCA9685SetDuty12Bit(board_pca9685, pin_b, 0U);
            PCA9685Flush(board_pca9685);
            tune_last_mag = 0U;
        }
        return;
    }
    const uint8_t dir = (pwm > 0) ? 1U : 0U;
    uint16_t mag = (uint16_t)((pwm > 0) ? pwm : -pwm);
    if (mag > 4095U)
        mag = 4095U;
    const uint8_t active = dir ? pin_a : pin_b;
    const uint8_t idle = dir ? pin_b : pin_a;
    if (tune_last_mag != 0U && dir != tune_last_dir)
    {
        PCA9685SetDuty12Bit(board_pca9685, pin_a, 0U);
        PCA9685SetDuty12Bit(board_pca9685, pin_b, 0U);
        PCA9685Flush(board_pca9685);
    }
    PCA9685SetDuty12Bit(board_pca9685, idle, 0U);
    PCA9685SetDuty12Bit(board_pca9685, active, mag);
    PCA9685Flush(board_pca9685);
    tune_last_dir = dir;
    tune_last_mag = mag;
}

static float TuneClamp(float v, float lim)
{
    if (v > lim)
        return lim;
    if (v < -lim)
        return -lim;
    return v;
}

static void TuneTask(void)
{
    MG310_Motor_Measure_s *m = &mg310_motors[TUNE_INDEX]->measure;
    const float raw = m->speed_rad_s;
    const float alpha = tune_filter_alpha;
    if (alpha <= 0.0f || alpha > 1.0f)
        tune_vel_f = raw;
    else
        tune_vel_f += alpha * (raw - tune_vel_f);
    tune_pos_measured = m->total_angle;
    tune_vel_measured = tune_vel_f;
    ++tune_cycles;

    if (tune_enable == 0U)
    {
        TuneApply(0);
        if (tune_state != TUNE_OFF)
        {
            tune_state = TUNE_OFF;
            tune_integ_v = 0.0f;
            tune_pos_integ = 0.0f;
            tune_vel_cmd = 0.0f;
            tune_pwm = 0.0f;
            tune_target_vel = 0.0f;
            tune_fault = 0U;
            TuneResetMetrics();
        }
        return;
    }

    switch (tune_state)
    {
    case TUNE_OFF:
        tune_fault = 0U;
        tune_integ_v = 0.0f;
        tune_pos_integ = 0.0f;
        tune_time_s = 0.0f;
        tune_vel_f = raw;
        tune_prev_vel = raw;
        tune_detect_phase = 0U;
        tune_detect_start = HAL_GetTick();
        tune_state = TUNE_DETECT;
        TuneResetMetrics();
        TuneApply(0);
        return;

    case TUNE_DETECT:
    {
        const uint32_t elapsed = HAL_GetTick() - tune_detect_start;
        if (tune_detect_phase == 0U)
        {
            if (elapsed < TUNE_DETECT_MS)
            {
                TuneApply(TUNE_DETECT_DUTY);
                return;
            }
            TuneApply(0);
            if (tune_vel_f > 1.0f)
            {
                tune_sign = 1U;
                tune_state = TUNE_SETTLE;
                tune_settle_start = HAL_GetTick();
            }
            else if (tune_vel_f < -1.0f)
            {
                tune_sign = (uint32_t)-1;
                tune_state = TUNE_SETTLE;
                tune_settle_start = HAL_GetTick();
            }
            else
            {
                tune_detect_phase = 1U;
                tune_detect_start = HAL_GetTick();
            }
            return;
        }
        if (tune_detect_phase == 1U)
        {
            if (elapsed < 60U)
            {
                TuneApply(0);
                return;
            }
            if (elapsed < 60U + TUNE_DETECT_MS)
            {
                TuneApply(-TUNE_DETECT_DUTY);
                return;
            }
            TuneApply(0);
            if (tune_vel_f < -1.0f)
                tune_sign = 1U;
            else if (tune_vel_f > 1.0f)
                tune_sign = (uint32_t)-1;
            else
            {
                tune_fault = 1U;
                tune_state = TUNE_FAULT;
                tune_enable = 0U;
                return;
            }
            tune_state = TUNE_SETTLE;
            tune_settle_start = HAL_GetTick();
            return;
        }
        return;
    }

    case TUNE_SETTLE:
        TuneApply(0);
        tune_pwm = 0.0f;
        if (HAL_GetTick() - tune_settle_start >= TUNE_SETTLE_MS)
        {
            tune_state = TUNE_RUN;
            tune_prev_vel = tune_vel_f;
            tune_integ_v = 0.0f;
            tune_pos_integ = 0.0f;
            tune_time_s = 0.0f;
            TuneResetMetrics();
        }
        return;

    case TUNE_FAULT:
        TuneApply(0);
        tune_pwm = 0.0f;
        return;

    default:
        break;
    }

    const float dt = 0.005f;
    tune_time_s += dt;
    float target_vel = 0.0f, target_pos = tune_pos_measured, vel_cmd = 0.0f;
    float ph_s = 0.0f, ph_c = 0.0f;
    const float two_pi = 6.283185307f;
    switch (tune_mode)
    {
    case 1U:
        target_vel = tune_vel_target;
        vel_cmd = target_vel;
        break;
    case 2U:
        target_vel = tune_vel_target + tune_vel_amp * sinf(two_pi * tune_vel_freq * tune_time_s);
        vel_cmd = target_vel;
        break;
    case 3U:
        target_pos = tune_pos_target;
        break;
    case 4U:
    {
        const float ph = two_pi * tune_pos_freq * tune_time_s;
        ph_s = sinf(ph);
        ph_c = cosf(ph);
        target_pos = tune_pos_target + tune_pos_amp * ph_s;
        target_vel = tune_pos_amp * two_pi * tune_pos_freq * ph_c;
        break;
    }
    default:
        break;
    }
    if (tune_mode >= 3U)
    {
        const float ep = target_pos - m->total_angle;
        tune_pos_integ = TuneClamp(tune_pos_integ + ep * dt, 100.0f);
        vel_cmd = tune_kp_p * ep + tune_ki_p * tune_pos_integ - tune_kd_p * tune_vel_f +
                  tune_pos_vel_ff * target_vel;
    }
    vel_cmd = TuneClamp(vel_cmd, tune_vel_limit);

    const float ev = vel_cmd - tune_vel_f;
    tune_integ_v = TuneClamp(tune_integ_v + ev * dt, 8.0f);
    const float dv = (tune_vel_f - tune_prev_vel) / dt;
    tune_prev_vel = tune_vel_f;
    float fric = 0.0f;
    if (tune_ff_fric > 0.0f)
    {
        const float abs_cmd = fabsf(vel_cmd);
        const float ramp = (abs_cmd < 0.2f) ? (abs_cmd / 0.2f) : 1.0f;
        float mag = tune_ff_fric;
        if (tune_ff_static > tune_ff_fric)
        {
            const float width = (tune_ff_break_speed > 0.05f) ? tune_ff_break_speed : 0.05f;
            const float spd = fabsf(tune_vel_f);
            const float blend = (spd < width) ? (1.0f - spd / width) : 0.0f;
            mag += (tune_ff_static - tune_ff_fric) * blend;
        }
        if (vel_cmd > 0.0f)
            fric = ramp * mag;
        else if (vel_cmd < 0.0f)
            fric = -ramp * mag;
    }
    float pwm = tune_kp_v * ev + tune_ki_v * tune_integ_v - tune_kd_v * dv +
                tune_ff_vel * vel_cmd + fric;
    pwm = TuneClamp(pwm, tune_pwm_limit);
    tune_target_pos = target_pos;
    tune_target_vel = target_vel;
    tune_vel_cmd = vel_cmd;
    tune_pwm = pwm;

    if (tune_mode == 4U && tune_pos_freq > 0.05f && tune_pos_amp > 0.001f)
    {
        const uint32_t cycle = (uint32_t)(tune_time_s * tune_pos_freq);
        if (cycle >= 1U)
        {
            const float pos = m->total_angle;
            const float e = target_pos - pos;
            const float d = pos - tune_pos_target;
            tune_sum_e2 += e * e;
            if (fabsf(e) > tune_max_e)
                tune_max_e = fabsf(e);
            tune_sum_sin += d * ph_s;
            tune_sum_cos += d * ph_c;
            tune_metric_n++;
            if (fabsf(pwm) >= 0.98f * tune_pwm_limit)
                tune_sat_n++;
            const float next_t = tune_time_s + dt;
            const uint32_t next_cycle = (uint32_t)(next_t * tune_pos_freq);
            if (next_cycle != cycle && tune_metric_n > 0U)
            {
                const float inv_n = 1.0f / (float)tune_metric_n;
                tune_err_rms = sqrtf(tune_sum_e2 * inv_n);
                tune_err_max = tune_max_e;
                tune_gain = 2.0f * inv_n *
                            sqrtf(tune_sum_sin * tune_sum_sin + tune_sum_cos * tune_sum_cos) / tune_pos_amp;
                tune_phase_lag_deg = atan2f(-tune_sum_cos, tune_sum_sin) * 57.2957795f;
                tune_sat_ratio = (float)tune_sat_n * inv_n;
                tune_metric_samples = tune_metric_n;
            }
        }
    }
    else if (tune_time_s > 0.5f && tune_mode != 0U)
    {
        const float e = (tune_mode >= 3U) ? (target_pos - m->total_angle) : (vel_cmd - tune_vel_f);
        tune_sum_e2 += e * e;
        if (fabsf(e) > tune_max_e)
            tune_max_e = fabsf(e);
        tune_metric_n++;
        if (fabsf(pwm) >= 0.98f * tune_pwm_limit)
            tune_sat_n++;
        const float inv_n = 1.0f / (float)tune_metric_n;
        tune_err_rms = sqrtf(tune_sum_e2 * inv_n);
        tune_err_max = tune_max_e;
        tune_sat_ratio = (float)tune_sat_n * inv_n;
        tune_metric_samples = tune_metric_n;
    }

    const int32_t out = (int32_t)((tune_sign == (uint32_t)-1) ? -pwm : pwm);
    TuneApply(out);
}
#endif

void ChassisMotorControlTask(void)
{
#if defined(ROBOT_BOARD_MASTER)
    BM50MotorDecodeAll();
#if ROBOT_MASTER_DIAGNOSTIC
    if (BenchPwmActive())
        return;
#endif
    BM50MotorControl();
#elif defined(ROBOT_BOARD_SLAVE)
    MG310MotorDecodeAll();
#if ROBOT_MG310_TUNE
    TuneTask();
    return;
#endif
#if ROBOT_MG310_FIXED
    FixedDutyTask();
    return;
#endif
#if ROBOT_SLAVE_DIAGNOSTIC
    if (BenchPwmActive())
        return;
#endif
    MG310MotorControl();
#endif
}
