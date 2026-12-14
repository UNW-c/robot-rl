#include <math.h>
#include <stdlib.h>
#include <mujoco/mujoco.h>

static int check_pose(const mjModel *model, mjData *data, int base, int key) {
    const double duration = 2.0;
    const int steps = (int)lround(duration / model->opt.timestep);
    mj_resetDataKeyframe(model, data, key);
    mju_zero(data->ctrl, model->nu);
    int touched = 0;
    for (int step = 0; step < steps; ++step) {
        mj_step(model, data);
        touched |= data->ncon > 0;
        for (int i = 0; i < model->nsensordata; ++i) {
            if (!isfinite(data->sensordata[i])) return 0;
        }
    }
    mj_forward(model, data);
    // The base's local Z axis projected onto world Z is the cosine of tilt.
    const double up = data->xmat[9 * base + 8];
    const double tilt = acos(mju_clip(up, -1.0, 1.0)) * 180.0 / mjPI;
    mju_info(mjTOPIC_NONE, "%s: %.2f s, tilt %.2f deg, contact=%d",
             mj_id2name(model, mjOBJ_KEY, key), data->time, tilt, touched);
    for (int i = 0; i < mjNWARNING; ++i) {
        if (data->warning[i].number) return 0;
    }
    return touched && isfinite(up) && fabs(data->time - duration) < model->opt.timestep;
}

static int check_model(const char *path) {
    char error[1024] = {0};
    mjModel *model = mj_loadXML(path, NULL, error, sizeof(error));
    if (!model) {
        mju_warning("%s: %s", path, error);
        return 0;
    }
    mju_info(mjTOPIC_NONE, "%s", path);
    const int base = mj_name2id(model, mjOBJ_BODY, "base_link");
    mjData *data = mj_makeData(model);
    int valid = data && base >= 0 && model->nu == 2 && model->nkey == 6 && model->nsensor == 7;
    if (valid) {
        for (int key = 0; key < model->nkey; ++key) {
            if (!check_pose(model, data, base, key)) {
                mju_warning("Failed keyframe %d in %s", key, path);
                valid = 0;
            }
        }
    } else {
        mju_warning("Could not initialize BM50 R4 model: %s", path);
    }
    if (data) mj_deleteData(data);
    mj_deleteModel(model);
    return valid;
}

int main(int argc, char **argv) {
    if (argc < 2 || mj_version() != mjVERSION_HEADER) return EXIT_FAILURE;
    mjLogConfig log = mju_getLogConfig();
    log.logto_file = 0;
    log.logto_console = getenv("BM50_QUIET") == NULL;
    mju_setLogConfig(log);
    mju_info(mjTOPIC_NONE, "MuJoCo %s, zero torque", mj_versionString());
    int valid = 1;
    for (int i = 1; i < argc; ++i) valid &= check_model(argv[i]);
    return valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
