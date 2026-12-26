import argparse
import csv
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import psutil
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from .bird_gait import BirdGait
from .turn_policy import BackPolicy, MicroTurnPolicy
from .omni import OMNI_ARCH
from .curriculum import CONTINUOUS_STAGES, FUSION_ORDER, REQUIRED_STREAK, STAGES, Progress
from .environment import FREE_RANGE_DEG, SLOW_RANGE_DEG, Settings, V8StandEnv
from .curriculum import OMNI_STAGES, TURN_ORDER
from .switch_turn import HORIZON_MS


log = logging.getLogger(__name__)
MONITOR_FIELDS = (
    'stage', 'group', 'phase', 'is_success', 'outcome', 'tilt_deg', 'torso_z_mm',
    'joint_error_max_deg', 'spin_rad_s', 'held_ms', 'left_load_ratio',
    'completed_steps', 'dx_mm', 'dy_mm', 'rew_recovery',
    'target_left_ratio', 'shift_error', 'swing_side', 'clock_phase', 'swing_clearance_mm',
    'max_clearance_mm', 'leg_shortening_mm', 'swing_force_n', 'support_force_n',
    'swing_unloaded', 'lift_reached', 'recontacted', 'reward_total',
    'rew_pose', 'rew_upright', 'rew_height', 'rew_contact', 'rew_shift',
    'rew_unload', 'rew_lift', 'rew_gait_shape', 'rew_leg_shorten',
    'rew_spin_penalty', 'rew_linvel_penalty', 'rew_joint_vel_penalty',
    'rew_torque_penalty', 'rew_smooth_penalty',
)


class LandingStart(gym.Wrapper):
    """Skip scripted actions in PPO rollouts, keeping them for synchronized playback."""

    def reset(self, **kwargs):
        _, reset_info = self.env.reset(**kwargs)
        self.intro = []
        while True:
            obs, _, done, timeout, info = self.env.step(np.zeros(6))
            if 'frame' in info:
                self.intro.append(info)
            if done or timeout:
                raise RuntimeError(f'W3.0 failed before policy handoff: {info["outcome"]}')
            if info['recontacted']:
                return obs, {**reset_info, 'landing_ms': self.env.unwrapped.elapsed}

    def step(self, action):
        obs, reward, done, timeout, info = self.env.step(action)
        if self.intro:
            info['guided_frames'], self.intro = self.intro, []
        # The next scripted swing is part of the last recovery action's transition.
        # Keep its frames in chronological order and propagate any failure.
        if info['phase'] == 'Transfer' and not (done or timeout):
            frames = [info] if 'frame' in info else []
            while True:
                obs, extra, done, timeout, info = self.env.step(np.zeros(6))
                reward += extra
                if done or timeout or info['recontacted']:
                    break
                if frames:
                    frames.append(info)
            if frames:
                info['guided_frames'] = frames
        return obs, reward, done, timeout, info


def make_env(cfg, capture, stage):
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    if stage in FUSION_ORDER:
        from .fusion_preview import ArbitrationEnv
        return ArbitrationEnv(cfg, capture, course=stage)
    env = V8StandEnv(cfg, capture=capture, stage=stage)
    return LandingStart(env) if env.landing_only else env


def _linear_lr(remaining, *, start, end, segment_end, first_update, last_update):
    # SB3 measures remaining progress against the cumulative end of each learn() call.
    step = segment_end * (1.0 - remaining)
    fraction = min(1., max(0., (step - first_update) / max(1, last_update - first_update)))
    return (1. - fraction) * start + fraction * end


def _new_policy(args, monitor, batch):
    micro = args.stage in TURN_ORDER
    policy_class = 'MlpPolicy'
    kwargs = {'net_arch': OMNI_ARCH} if args.stage in OMNI_STAGES else None
    if micro:
        policy_class = MicroTurnPolicy
        kwargs = {'trim_limit': 0.06 if args.stage == 'W5.2a' else 0.10}
    if args.stage == 'W5.3a':
        policy_class = BackPolicy
        kwargs = {'trim_limit': 0.10, 'back_trim_limit': 0.04}
    return PPO(policy_class, monitor, n_steps=args.rollout, policy_kwargs=kwargs,
               batch_size=min(128, batch), n_epochs=4 if micro else 6, gamma=0.99, gae_lambda=0.96,
               learning_rate=args.learning_rate, clip_range=args.clip_range, target_kl=args.target_kl,
               ent_coef=0.0 if micro else 0.001, seed=args.seed, device='cpu')


def _load_policy(path, monitor, args, batch, allow_expand):
    loaded = PPO.load(path, device='cpu')
    if args.stage in TURN_ORDER and args.init:
        if args.stage in ('W5.2b', 'W5.2c') and not isinstance(loaded.policy, MicroTurnPolicy):
            raise ValueError(f'{args.stage} requires a trained steering policy')
        policy = _new_policy(args, monitor, batch)
        policy.policy.inherit(loaded.policy)
        log.info('%s inherited %s, frozen actor 64x64, gated trim 32x32 limit=%.2f, vf 64x64, epochs=%d',
                 args.stage, path, policy.policy.trim_limit, policy.n_epochs)
        return policy
    if args.b32_recovery_focus or (args.stage in CONTINUOUS_STAGES and args.init
                                   and loaded.observation_space.shape == monitor.observation_space.shape):
        # New optimizer and schedules; keep the checkpoint actor and critic weights.
        policy = _new_policy(args, monitor, batch)
        source = loaded.policy.state_dict()
        if args.b32_residual_scale and loaded.action_space.shape == (1,):
            target = policy.policy.state_dict()
            for key in ('action_net.weight', 'action_net.bias', 'log_std'):
                expanded = torch.zeros_like(target[key])
                expanded[:1].copy_(source[key])
                source[key] = expanded
            log.info('Inherited gate; six zero-initialized recovery outputs, scale=%.3f', args.b32_residual_scale)
        policy.policy.load_state_dict(source, strict=True)
        if args.stage in CONTINUOUS_STAGES:
            if not all(torch.equal(value, source[key]) for key, value in policy.policy.state_dict().items()):
                raise RuntimeError('W4 actor/critic transfer failed')
            log.info('Inherited %s actor and critic, net_arch=%s, action head norm=%.6f',
                     args.stage, policy.policy.net_arch,
                     policy.policy.action_net.weight.detach().norm().item())
        log.info('Initialized from %s; lr=%g clip=%g', path, policy.learning_rate, policy.clip_range(1.0))
        return policy
    if loaded.observation_space.shape == monitor.observation_space.shape:
        return PPO.load(path, env=monitor, device='cpu')
    if not allow_expand:
        raise ValueError(f'Observation shape changed from {loaded.observation_space.shape} '
                         f'to {monitor.observation_space.shape}; start the new stage with --init')
    policy = _new_policy(args, monitor, batch)
    source = loaded.policy.state_dict()
    target = policy.policy.state_dict()
    for key, old in source.items():
        if key not in target or old.shape == target[key].shape:
            continue
        new_shape = target[key].shape
        if old.ndim == 2 and len(new_shape) == 2 and old.shape[0] == new_shape[0] and new_shape[1] > old.shape[1]:
            expanded = torch.zeros(new_shape, dtype=old.dtype)
            expanded[:, :old.shape[1]] = old
            source[key] = expanded
        else:
            raise ValueError(f'Cannot expand policy parameter {key}: {old.shape} -> {new_shape}')
    policy.policy.load_state_dict(source, strict=True)
    log.info('Expanded policy input from %s to %s', loaded.observation_space.shape,
             monitor.observation_space.shape)
    return policy


class ViewCallback(BaseCallback):
    def __init__(self, view):
        super().__init__()
        self.view = view
        self.last_cpu = 0.0

    def _on_step(self):
        if self.view is not None:
            info = self.locals['infos'][0]
            sigma = float(torch.exp(self.model.policy.log_std.detach().mean()).item())
            for frame in info.pop('guided_frames', ()):
                self.view.feed(frame, self.num_timesteps, sigma, self.model.policy)
            self.view.feed(info, self.num_timesteps, sigma, self.model.policy)
            now = time.monotonic()
            if now - self.last_cpu >= 0.5:
                self.view.set_cpu(psutil.cpu_percent(interval=None))
                self.last_cpu = now
            if not self.view.is_running():
                return False
        return True


def _selection_key(result):
    if result['stage'] == 'W5.3a':
        return (result['survival'], result['min_rate'], result['mean_rate'], result['back_halves'],
                -result['back_error_mm'], -result['back_abs_yaw'])
    return result['min_rate'], result['mean_rate'], result.get('tracking_score', 0.0)


def _episode(policy, env, seed, group, swing_side=None, trial=0):
    if hasattr(env, 'fixed_gate'):
        env.fixed_gate = policy is None
    options = {'group': group}
    if env.stage == 'W5.2c':
        options['trial'] = trial
    if swing_side is not None:
        options['swing_side'] = swing_side
    obs, info = env.reset(seed=seed, options=options)
    peak_torque_ratio = 0.0
    peak_spin = 0.0
    landings = []
    handoffs = []
    episode_return = 0.0
    while True:
        if policy is None:
            action = np.zeros(env.action_space.shape, dtype=np.float32)
        else:
            action = policy.predict(obs, deterministic=True)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        if info['guided'] and info['recontacted']:
            landings.append(info['tilt_deg'])
        if info['phase'] in ('Transfer', 'Pass') and env.landing_only:
            handoffs.append(info['tilt_deg'])
        peak_torque_ratio = max(peak_torque_ratio, info['peak_torque_ratio'])
        peak_spin = max(peak_spin, info['peak_spin_rad_s'])
        if terminated or truncated or info.get('is_success'):
            break
    tracking = 0.0
    if env.stage == 'W5.2c':
        tracking = env.motion.segment_score()
    elif env.micro_turn:
        duration = env.elapsed / 1000.0
        tracking = env.motion.tracking(env.motion.distance / duration, env.motion.turn / duration, 0.02, 0.025)
        tracking *= env.elapsed / env.cfg.episode_ms
    elif env.stage in OMNI_STAGES:
        # Score both axes against the fixed trial command, discounting early termination.
        duration = env.elapsed / 1000.0
        sigmas = (0.06, 0.18) if env.motion.wz else (0.035, 0.22)
        tracking = env.motion.tracking(env.motion.distance / duration, env.motion.turn / duration, *sigmas)
        tracking *= env.elapsed / env.cfg.episode_ms
    return {
        'success': int(info['is_success']),
        **({'episode_return': episode_return} if env.stage in ('W5.2b', 'W5.2c', 'W5.3a') else {}),
        **({'first_mm': env.motion.first_mm if env.elapsed >= 5000 else None,
            'second_mm': env.motion.second_mm if env.elapsed == 10000 else None,
            'survived': int(env.elapsed == 10000 and info['outcome'] != 'Fall')}
           if env.stage == 'W5.3a' else {}),
        **({'seed': seed, 'turn_bonus': info['turn_bonus'], **env.motion.segment_fields()}
           if env.stage == 'W5.2c' else {}),
        **({'seed': seed, 'yaw_first_deg': info['yaw_first_deg'], 'yaw_second_deg': info['yaw_second_deg'],
            'both_halves': int(info['both_halves'] and env.elapsed == env.cfg.episode_ms and info['outcome'] != 'Fall'),
            'turn_bonus': info['turn_bonus']} if env.micro_turn and env.stage != 'W5.2c' else {}),
        **({'ds_fwd_mm': info['ds_fwd_mm'], 'delta_yaw_deg': info['delta_yaw_deg'], 'tracking_score': tracking,
            'first_side': env.first_side, 'vx_cmd': info['command'][0], 'wz_cmd': info['command'][1]}
           if env.omni or env.micro_turn else {}),
        **({'takeovers': info['takeovers']} if 'takeovers' in info else {}),
        **({'landing_tilt_mean': float(np.mean(landings)) if landings else None,
            'handoff_tilt_mean': float(np.mean(handoffs)) if handoffs else None,
            'first_handoff_tilt': handoffs[0] if handoffs else None}
           if env.landing_only and env.cfg.active_recovery else {}),
        'held_ms': info['held_ms'],
        'completed_steps': info['completed_steps'],
        **({'forward_cycles': info['forward_cycles']} if env.stage in CONTINUOUS_STAGES else {}),
        'dx_mm': info['dx_mm'],
        'dy_mm': info['dy_mm'],
        'outcome': info['outcome'],
        'tilt_deg': info['tilt_deg'],
        'torso_z_mm': info['torso_z_mm'],
        'joint_error_max_deg': info['joint_error_max_deg'],
        'spin_rad_s': info['spin_rad_s'],
        'left_load_ratio': info['left_load_ratio'],
        'target_left_ratio': info['target_left_ratio'],
        'shift_error': info['shift_error'],
        'swing_clearance_mm': info['swing_clearance_mm'],
        'max_clearance_mm': info['max_clearance_mm'],
        'leg_shortening_mm': info['leg_shortening_mm'],
        'swing_force_n': info['swing_force_n'],
        'support_force_n': info['support_force_n'],
        'swing_unloaded': info['swing_unloaded'],
        'lift_reached': info['lift_reached'],
        'recontacted': info['recontacted'],
        'elapsed_ms': env.elapsed,
        'peak_torque_ratio': peak_torque_ratio,
        'peak_spin_rad_s': peak_spin,
    }


def evaluate(policy, cfg, stage, steps, trials, seed, path, include_baseline=True):
    spec = STAGES[stage]
    env = make_env(cfg, False, stage) if stage in FUSION_ORDER else V8StandEnv(cfg, stage=stage)
    if stage == 'W5.3a':
        env.back_table = policy.policy.action_net.prior_deg.detach().cpu().numpy()
    if stage in ('B3.2', *CONTINUOUS_STAGES):
        include_baseline = False
    rows = []
    rates = {}
    for index, group in enumerate(spec.groups):
        wins = 0
        for trial in range(trials):
            trial_seed = seed + (0 if env.micro_turn else index * 10000) + trial
            baseline = 'gait_only' if env.gait is not None else 'zero'
            if stage == 'B3.1':
                baseline = 'fixed_B3'
            methods = [(baseline, None), ('ppo', policy)] if include_baseline else [('ppo', policy)]
            for method, target in methods:
                side = (1 if trial % 2 == 0 else -1) if env.omni or env.micro_turn else None
                result = _episode(target, env, trial_seed, group, side, trial)
                wins += result['success'] if method == 'ppo' else 0
                rows.append({'stage': stage, 'steps': steps, 'policy': method, 'group': group,
                             'trial': trial, **result})
        rates[group] = wins / trials
    env.close()
    write_header = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    min_rate = min(rates.values())
    mean_rate = float(np.mean(list(rates.values())))
    log.info('Stage %s evaluation at %d: rates=%s min=%.1f%% mean=%.1f%%',
             stage, steps, rates, 100 * min_rate, 100 * mean_rate)
    result = {'stage': stage, 'steps': steps, 'rates': rates, 'min_rate': min_rate,
              'mean_rate': mean_rate, 'trials': trials}
    if stage == 'W5.3a':
        back = [r for r in rows if r['group'] == 'backward']
        result.update(survival=sum(r['survived'] for r in rows) / len(rows),
                      back_halves=sum(r['both_halves'] for r in back) / trials,
                      back_error_mm=sum(abs(r['ds_fwd_mm'] + 250) for r in back) / trials,
                      back_abs_yaw=sum(abs(r['delta_yaw_deg']) for r in back) / trials)
        log.info('W5.3a selection %s, backward mean return %.3f', _selection_key(result),
                 np.mean([r['episode_return'] for r in back]))
    if stage in (*OMNI_STAGES, *TURN_ORDER):
        result['tracking_score'] = float(np.mean([r['tracking_score'] for r in rows if r['policy'] == 'ppo']))
        log.info('Mean command tracking score %.4f', result['tracking_score'])
    return result


def _save(policy, out, name='ppo.zip'):
    target = out / name
    tmp = out / f'tmp_{Path(name).stem}.zip'
    for attempt in range(12):
        policy.save(tmp)
        try:
            tmp.replace(target)
            return
        except PermissionError:
            try:
                shutil.copyfile(tmp, target)
                tmp.unlink(missing_ok=True)
                return
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(0.1)


def _load_course(out):
    path = out / 'course.json'
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def _course_document(progress, args, policy, target, best, best_by_stage,
                     phase='training', final_eval=None):
    return {
        'stage': progress.stage,
        'stage_name': STAGES[progress.stage].name,
        'phase': phase,
        'threshold': progress.spec.threshold,
        'groups': list(progress.spec.groups),
        'streak': progress.streak,
        'required_streak': REQUIRED_STREAK,
        'checks': progress.checks,
        'passed_stages': list(progress.passed_stages),
        'complete': progress.complete,
        'awaiting_review': progress.awaiting_review,
        'next_stage': progress.next_stage,
        'auto_promote': args.auto_promote,
        'trained_steps': policy.num_timesteps,
        'target_steps': target,
        'best': best,
        'bests': best_by_stage,
        'history': progress.history,
        'final_eval': final_eval,
        'global_seed': args.seed,
    }


def train(args):
    torch.set_num_threads(1)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    cfg = Settings(torque_mode=args.torque_mode or 'rated', w2_residual_scale=args.w2_residual_scale,
                   mirror_symmetry=args.mirror_symmetry,
                   active_recovery=args.active_recovery or args.stage in FUSION_ORDER,
                   fusion_walk=args.fusion_walk, fusion_balance=args.fusion_balance,
                   b32_recovery_focus=args.b32_recovery_focus, b32_residual_scale=args.b32_residual_scale)
    progress = Progress()
    checkpoint = None
    resume_same_stage = False
    saved_course = None
    stage = args.stage or 'S1'
    if args.resume:
        if not (args.resume / 'ppo.zip').is_file():
            raise FileNotFoundError(args.resume / 'ppo.zip')
        settings_file = args.resume / 'settings.json'
        if settings_file.is_file():
            cfg = Settings.from_saved(json.loads(settings_file.read_text(encoding='utf-8')))
        saved_course = _load_course(args.resume)
        if saved_course:
            progress = Progress.from_dict(saved_course)
        else:
            progress = Progress(stage=stage)
        saved_stage = progress.stage
        if args.stage is not None:
            if args.stage == saved_stage and not progress.awaiting_review and not progress.complete:
                resume_same_stage = True
            else:
                progress.override_stage(args.stage)
                resume_same_stage = False
        else:
            if progress.awaiting_review and progress.next_stage is not None:
                old_stage = progress.stage
                progress.advance_auto()
                log.info('Previous stage %s passed; resuming next stage %s', old_stage, progress.stage)
                resume_same_stage = False
            elif progress.complete:
                raise ValueError('All configured stages are complete; pass --stage to retrain one')
            else:
                progress.awaiting_review = False
                resume_same_stage = True
        stage = progress.stage
        checkpoint = args.resume / 'ppo.zip'
    elif args.init:
        if not args.init.is_file():
            raise FileNotFoundError(args.init)
        stage = args.stage or 'S1'
        progress = Progress(stage=stage)
        checkpoint = args.init
    else:
        stage = args.stage or 'S1'
        progress = Progress(stage=stage)
    if stage in FUSION_ORDER:
        if stage == 'B3.2':
            gait = BirdGait()
            cfg = replace(cfg, episode_ms=gait.start_ms + 12 * (gait.step_ms + cfg.recovery_timeout_ms))
        if (args.init and stage == 'B3.1') or (args.resume and not resume_same_stage):
            raise ValueError('Use --init with the B3.1 scalar checkpoint for a new B3.2 run')
        for path in (cfg.fusion_walk, cfg.fusion_balance):
            if not Path(path).is_file():
                raise FileNotFoundError(f'Missing frozen controller: {path}')
    if stage == 'W4' and args.init:
        cfg = replace(cfg, w4_margin_focus=True)
    if stage in TURN_ORDER:
        if checkpoint is None or not cfg.mirror_symmetry:
            raise ValueError(f'{stage} requires a checkpoint and mirror symmetry')
        cfg = replace(cfg, conditioned_gait=False, fall_penalty=5.0)
    if stage in ('W5.0', *TURN_ORDER, *OMNI_STAGES):
        if stage in OMNI_STAGES and not args.resume:
            cfg = replace(cfg, conditioned_gait=True)
        cfg = replace(cfg, episode_ms=HORIZON_MS if stage == 'W5.2c' else 10000, action_range_deg=FREE_RANGE_DEG,
                      fall_tilt_deg=45.0, fall_height_m=0.11, w4_margin_focus=False)
        if stage == 'W5.1a':
            cfg = replace(cfg, action_range_deg=SLOW_RANGE_DEG, fall_penalty=25.0)
    if stage == 'W4.1':
        if checkpoint is None:
            raise ValueError('W4.1 requires a trained W4 checkpoint')
        cfg = replace(cfg, episode_ms=20000, w4_total_min_mm=240.0, w4_margin_focus=True)
    if stage in CONTINUOUS_STAGES and cfg.torque_mode != 'bm50-peak':
        raise ValueError('W4 requires bm50-peak')
    args.out.mkdir(parents=True, exist_ok=False)
    logging.getLogger().addHandler(logging.FileHandler(args.out / 'training.log', encoding='utf-8'))
    log.info('Output: %s', args.out.resolve())
    log.info('Torque mode=%s, joint caps (Nm)=%s', cfg.torque_mode, cfg.torque_limits())
    if stage == 'W3.0' or (stage == 'W3.1' and cfg.w31_landing_only):
        log.info('%s guided swing, post-landing residual scale %.3f', stage, cfg.w3_residual_scale)
    elif stage in ('W3.1', 'W3'):
        log.info('%s alternating gait + residual scale %.3f', stage, cfg.w3_residual_scale)
    elif cfg.w2_residual_scale is not None:
        log.info('W2 bird gait + residual scale %.3f', cfg.w2_residual_scale)
    log.info('V8_Bird_R2 %s | workers=%d samples=%d target=%d auto_promote=%s',
             STAGES[stage].name, args.workers, args.samples, args.steps, args.auto_promote)
    (args.out / 'settings.json').write_text(json.dumps(asdict(cfg), indent=2), encoding='utf-8')
    (args.out / 'run.json').write_text(json.dumps(vars(args), default=str, indent=2), encoding='utf-8')
    env = SubprocVecEnv(
        [partial(make_env, cfg, rank == 0 and args.samples > 0, progress.stage)
         for rank in range(args.workers)], start_method='spawn')
    monitor = VecMonitor(env, str(args.out / 'episodes'), info_keywords=MONITOR_FIELDS)
    batch = args.workers * args.rollout
    eval_updates = max(1, args.eval_every // batch)
    if checkpoint is not None:
        policy = _load_policy(checkpoint, monitor, args, batch, allow_expand=not resume_same_stage)
    else:
        policy = _new_policy(args, monitor, batch)
        if stage in ('W4', 'W5.0', *OMNI_STAGES):
            with torch.no_grad():
                policy.policy.action_net.weight.zero_()
                policy.policy.action_net.bias.zero_()
            log.info('%s zero action head, net_arch=%s, policy range deg=%s, obs=%s, actions=%s', stage, policy.policy.net_arch,
                     cfg.action_range_deg if stage in ('W5.0', *OMNI_STAGES) else np.asarray(cfg.action_range_deg) * cfg.w4_residual_scale,
                     monitor.observation_space.shape, monitor.action_space.shape)
    exploration_std = (args.exploration_std if args.exploration_std is not None
                       else STAGES[progress.stage].exploration_std)
    if not resume_same_stage:
        with torch.no_grad():
            policy.policy.log_std.fill_(float(np.log(exploration_std)))
        policy.num_timesteps = 0
    first_learn = not resume_same_stage
    log.info('Initial exploration std=%.3f normalized action units',
             float(torch.exp(policy.policy.log_std.detach().mean()).item()))
    policy.set_logger(configure(str(args.out), ['csv']))
    target = policy.num_timesteps + args.steps
    first_update = policy.num_timesteps + batch
    best = None
    best_by_stage = {}
    if resume_same_stage and saved_course:
        best = saved_course.get('best')
        best_by_stage = dict(saved_course.get('bests', {}))
    final_eval = None
    view = None
    paired_seed = 9000000 + args.seed
    process_seed = args.seed + 30000
    evaluation_path = args.out / 'evaluation.csv'
    try:
        if stage in TURN_ORDER and not resume_same_stage:
            evaluate(policy, cfg, stage, 0, args.final_trials, paired_seed, args.out / 'evaluation_step0.csv', False)
            if stage == 'W5.3a':
                # The holdout result above never enters selection. Preserve the untrained candidate on ties.
                best = evaluate(policy, cfg, stage, 0, args.eval_trials, process_seed, evaluation_path, False)
                best['score'] = best['min_rate']
                best_by_stage[stage] = dict(best)
                _save(policy, args.out, 'best.zip')
                _save(policy, args.out, f'best_{stage}.zip')
        if args.samples:
            from .training_view import TrainingView
            view = TrainingView(cfg, args.samples, policy.policy, target, args.workers, progress.stage)
            view.set_progress(progress)
        psutil.cpu_percent(interval=None)
        callback = ViewCallback(view)
        gate_path = args.out / 'evaluation_gate.csv'
        last_phase = 'training'
        while policy.num_timesteps < target and (view is None or view.is_running()):
            remaining = target - policy.num_timesteps
            updates = min(eval_updates, max(1, (remaining + batch - 1) // batch))
            if args.final_learning_rate is not None:
                policy.learning_rate = policy.lr_schedule = partial(
                    _linear_lr, start=args.learning_rate, end=args.final_learning_rate,
                    segment_end=policy.num_timesteps + updates * batch, first_update=first_update, last_update=target)
            policy.learn(total_timesteps=updates * batch, reset_num_timesteps=first_learn, callback=callback)
            if args.final_learning_rate is not None:
                log.info('Step %d optimizer lr=%.9g approx_kl=%.7g', policy.num_timesteps,
                         policy.policy.optimizer.param_groups[0]['lr'], policy.logger.name_to_value['train/approx_kl'])
            first_learn = False
            steps = policy.num_timesteps
            eval_seed = process_seed if stage == 'W5.3a' else process_seed + progress.checks * 100000
            result = evaluate(policy, cfg, progress.stage, steps, args.eval_trials, eval_seed, evaluation_path)
            if view is not None:
                view.set_eval(result)
            score, eligible = progress.record(result['rates'])
            result['score'] = score
            if (best is None or _selection_key(result) > _selection_key(best)
                    or (stage != 'W5.3a' and _selection_key(result) == _selection_key(best))):
                best = dict(result)
                _save(policy, args.out, 'best.zip')
                _save(policy, args.out, f'best_{progress.stage}.zip')
                best_by_stage[progress.stage] = dict(best)
            _save(policy, args.out)
            if view is not None:
                view.set_progress(progress)
            (args.out / 'course.json').write_text(
                json.dumps(_course_document(progress, args, policy, target, best, best_by_stage, 'training'),
                           indent=2), encoding='utf-8')
            if args.b32_recovery_focus or stage in CONTINUOUS_STAGES:
                # Keep the last policy for resumption, but evaluate exactly one selected snapshot.
                if steps < target and not (stage in ('W4', 'W5.2a') and eligible):
                    continue
                selected = args.out / f'best_{stage}.zip'
                log.info('Final evaluation: %s at %d steps, streak=%d', selected, best['steps'], progress.streak)
                selected_policy = PPO.load(selected, device='cpu')
                if stage == 'W5.3a':
                    actor = policy.policy.action_net
                    source_actor = PPO.load(checkpoint, device='cpu').policy.action_net
                    for module in ('base', 'trim'):
                        for key, value in getattr(source_actor, module).state_dict().items():
                            for candidate in (actor, selected_policy.policy.action_net):
                                if not torch.equal(value, getattr(candidate, module).state_dict()[key]):
                                    raise RuntimeError(f'Frozen {module}.{key} changed')
                if stage in TURN_ORDER:
                    for key, value in selected_policy.policy.action_net.base.state_dict().items():
                        if not torch.equal(value, policy.policy.action_net.base.state_dict()[key]):
                            raise RuntimeError('Frozen W5.0 actor changed during training')
                final_seed = paired_seed if stage in TURN_ORDER else args.seed + 90000 + progress.checks * 100000
                final_eval = evaluate(selected_policy, cfg, stage, best['steps'],
                                      args.final_trials, final_seed,
                                      args.out / 'evaluation_final.csv', include_baseline=False)
                # W4.1 uses the independent bilateral gate; keep the observed training streak intact.
                observed_streak = progress.streak
                independent_gate = stage in ('W4.1', 'W5.0', *TURN_ORDER, *OMNI_STAGES)
                passed = (eligible or independent_gate) and progress.confirm(final_eval['rates'])[0]
                if independent_gate:
                    progress.streak = observed_streak
                    final_eval['training_streak'] = observed_streak
                final_eval.update(checkpoint=selected.name, eligible=eligible, passed=passed)
                if passed:
                    shutil.copyfile(selected, args.out / f'stage_{stage}.zip')
                    record = dict(stage=stage, name=STAGES[stage].name, passed_steps=best['steps'],
                                  gate=final_eval, best=best, next_stage=progress.next_stage)
                    (args.out / f'stage_{stage}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
                last_phase = 'complete' if passed else 'budget_exhausted'
                break
            if eligible:
                log.info('Stage %s has %d consecutive passes; running gate confirmation with %d trials per group',
                         progress.stage, progress.streak, args.final_trials)
                gate = evaluate(policy, cfg, progress.stage, steps, args.final_trials,
                                args.seed + 90000 + progress.checks * 100000, gate_path)
                if view is not None:
                    view.set_eval(gate)
                passed, gate_score = progress.confirm(gate['rates'])
                gate['score'] = gate_score
                gate['passed'] = passed
                if best is None or (gate_score, gate['mean_rate']) >= (best.get('score', -1), best.get('mean_rate', -1)):
                    best = dict(gate)
                    _save(policy, args.out, 'best.zip')
                    _save(policy, args.out, f'best_{progress.stage}.zip')
                    best_by_stage[progress.stage] = dict(best)
                _save(policy, args.out)
                if view is not None:
                    view.set_progress(progress)
                if passed:
                    old_stage = progress.stage
                    _save(policy, args.out, f'stage_{old_stage}.zip')
                    stage_record = {
                        'stage': old_stage,
                        'name': STAGES[old_stage].name,
                        'passed_steps': steps,
                        'gate': gate,
                        'best': best_by_stage.get(old_stage),
                        'next_stage': progress.next_stage,
                    }
                    (args.out / f'stage_{old_stage}.json').write_text(
                        json.dumps(stage_record, indent=2), encoding='utf-8')
                    log.info('Stage %s passed gate: score=%.1f%%, passed_stages=%s, next=%s',
                             old_stage, 100 * gate_score, progress.passed_stages, progress.next_stage)
                    if args.auto_promote and progress.next_stage is not None:
                        next_spec = STAGES[progress.next_stage]
                        if old_stage in ('W3.0', 'W3.1', 'W3', *FUSION_ORDER) or next_spec.obs_dim != STAGES[old_stage].obs_dim:
                            log.info('Stage %s requires an environment restart (obs %d -> %d); '
                                     'stopping at gate for review and restart',
                                     progress.next_stage, STAGES[old_stage].obs_dim, next_spec.obs_dim)
                            final_eval = gate
                            last_phase = 'awaiting_review'
                            (args.out / 'course.json').write_text(
                                json.dumps(_course_document(progress, args, policy, target, best,
                                                            best_by_stage, last_phase, final_eval), indent=2),
                                encoding='utf-8')
                            break
                        if progress.advance_auto():
                            env.set_attr('stage', progress.stage)
                            if view is not None:
                                view.set_stage(progress.stage)
                                view.reset_eval()
                                view.set_progress(progress)
                            best = None
                            final_eval = None
                            log.info('Auto-promoted to %s at %d steps', STAGES[progress.stage].name,
                                     policy.num_timesteps)
                            (args.out / 'course.json').write_text(
                                json.dumps(_course_document(progress, args, policy, target, best,
                                                            best_by_stage, 'promoted'), indent=2),
                                encoding='utf-8')
                            continue
                    final_eval = gate
                    last_phase = 'awaiting_review' if not progress.complete else 'complete'
                    log.info('Stage %s passed; stopping at gate for review. next_stage=%s',
                             old_stage, progress.next_stage)
                    (args.out / 'course.json').write_text(
                        json.dumps(_course_document(progress, args, policy, target, best,
                                                    best_by_stage, last_phase, final_eval), indent=2),
                        encoding='utf-8')
                    break
                else:
                    log.info('Stage %s gate confirmation failed (score=%.1f%%); streak reset', progress.stage,
                             100 * gate_score)
                    if steps >= target:
                        final_eval = gate
            if view is not None and not view.is_running():
                break
        if final_eval is None:
            final_eval = evaluate(policy, cfg, progress.stage, policy.num_timesteps, args.final_trials,
                                  args.seed + 90000 + progress.checks * 100000,
                                  args.out / 'evaluation_final.csv')
            if view is not None:
                view.set_eval(final_eval)
        if view is not None:
            view.set_progress(progress)
        (args.out / 'course.json').write_text(
            json.dumps(_course_document(progress, args, policy, target, best, best_by_stage,
                                        'complete' if progress.complete else last_phase, final_eval),
                       indent=2), encoding='utf-8')
        log.info('Finished: stage=%s steps=%d passed=%s awaiting_review=%s complete=%s next=%s',
                 progress.stage, policy.num_timesteps, progress.passed_stages,
                 progress.awaiting_review, progress.complete, progress.next_stage)
    except KeyboardInterrupt:
        log.info('Training interrupted; saving current policy and course state')
        _save(policy, args.out)
        (args.out / 'course.json').write_text(
            json.dumps(_course_document(progress, args, policy, target, best, best_by_stage,
                                        'interrupted', final_eval), indent=2), encoding='utf-8')
    finally:
        if view is not None:
            view.close()
        monitor.close()


def main():
    parser = argparse.ArgumentParser(description='V8_Bird_R2 staged PPO training')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--b32-recovery-focus', action='store_true')
    parser.add_argument('--b32-residual-scale', type=float, default=0.0)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--final-learning-rate', type=float, help='Linearly decay across all evaluation intervals')
    parser.add_argument('--clip-range', type=float, default=0.2)
    parser.add_argument('--target-kl', type=float, default=None, help='PPO early-stop target per update')
    parser.add_argument('--mirror-symmetry', action='store_true', help='Canonical left-swing policy frame for continuous walking')
    parser.add_argument('--fusion-walk', default='')
    parser.add_argument('--fusion-balance', default='')
    parser.add_argument('--active-recovery', action='store_true',
                        help='reward tilt return, braking and handoff quality in a new W3.1 run')
    parser.add_argument('--w2-residual-scale', type=float, help='W2 bird gait plus scaled policy output')
    parser.add_argument('--torque-mode', choices=('rated', 'bm50-peak'),
                        help='new run torque limits; MG310 roll stays rated')
    parser.add_argument('--steps', type=int, default=65536)
    parser.add_argument('--rollout', type=int, default=256)
    parser.add_argument('--exploration-std', type=float, default=None,
                        help='override stage exploration std; defaults to stage setting')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--samples', type=int, choices=range(4), default=3,
                        help='0 disables viewer, 1 explore, 2 with current, 3 with best')
    parser.add_argument('--stage', choices=tuple(STAGES),
                        help='stage to train; defaults to saved stage when resuming')
    parser.add_argument('--resume', type=Path, help='continue a run directory with its course state')
    parser.add_argument('--init', type=Path, help='initialize weights from a previous policy zip')
    parser.add_argument('--auto-promote', action='store_true',
                        help='after a confirmed gate pass, continue into the next stage')
    parser.add_argument('--eval-every', type=int, default=8192)
    parser.add_argument('--eval-trials', type=int, default=12)
    parser.add_argument('--final-trials', type=int, default=20)
    parser.add_argument('--out', type=Path,
                        default=Path('runs') / datetime.now().strftime('v8_%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if args.mirror_symmetry and (args.resume or args.stage not in CONTINUOUS_STAGES):
        parser.error('Use --mirror-symmetry for new W4/W4.1 runs; --resume restores the saved setting')
    if args.b32_residual_scale and (not args.b32_recovery_focus or not 0 < args.b32_residual_scale <= 0.05):
        parser.error('Use --b32-residual-scale in (0, 0.05] with --b32-recovery-focus')
    if args.b32_recovery_focus and (args.stage != 'B3.2' or not args.init or args.resume):
        parser.error('Recovery fine-tuning requires --stage B3.2 --init CHECKPOINT')
    if args.active_recovery and (args.resume or args.stage != 'W3.1'):
        parser.error('Use --active-recovery with a new --stage W3.1 run')
    if args.resume and args.init:
        parser.error('--resume and --init are mutually exclusive')
    if args.resume and args.torque_mode:
        parser.error('--resume keeps saved torque limits; use --init to change mode')
    if args.w2_residual_scale is not None and (args.resume or args.stage != 'W2'
                                              or not 0 < args.w2_residual_scale <= 1):
        parser.error('Use --w2-residual-scale in (0,1] for a new --stage W2 run')
    if args.workers < 1 or args.workers > 16:
        parser.error('Workers must be between 1 and 16')
    if min(args.steps, args.rollout, args.eval_every, args.eval_trials, args.final_trials) <= 0:
        parser.error('Steps and evaluation counts must be positive')
    if args.exploration_std is not None and not 0.01 <= args.exploration_std <= 1.0:
        parser.error('exploration-std must be in [0.01, 1.0]')
    train(args)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    main()
