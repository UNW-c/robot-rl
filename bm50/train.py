import argparse
import csv
import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from .curriculum import policy_env
from .environment import POSES, RightingEnv, Settings


log = logging.getLogger(__name__)


def evaluate(policy, cfg, repeats, seed, output):
    env = policy_env(cfg)
    with output.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['policy', 'pose', 'seed', 'success', 'best_tilt_deg', 'final_tilt_deg'])
        for pose in POSES:
            for method in ('hold', 'ppo'):
                successes, best, final = 0, [], []
                for trial in range(seed, seed + repeats):
                    obs, _ = env.reset(seed=trial, options={'pose': pose})
                    initial = env.data.ctrl / env.limits
                    while True:
                        action = initial if method == 'hold' else policy.predict(obs, deterministic=True)[0]
                        obs, _, done, timeout, info = env.step(action)
                        if done or timeout:
                            break
                    successes += int(info['is_success'])
                    best.append(info['best_tilt_deg'])
                    final.append(info['tilt_deg'])
                    writer.writerow([method, pose, trial, int(info['is_success']), best[-1], final[-1]])
                log.info('%s %s: %d/%d upright, mean best %.2f deg, mean final %.2f deg',
                         pose, method, successes, repeats, np.mean(best), np.mean(final))
    env.close()


def main():
    parser = argparse.ArgumentParser(description='BM50 PPO position control')
    parser.add_argument('--steps', type=int, default=32768)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--trials', type=int, default=5, help='evaluation trials per pose')
    parser.add_argument('--pose', choices=(*POSES, 'all'), default='all')
    parser.add_argument('--response-ms', type=int, help='position reference time to 95%% in ms')
    parser.add_argument('--viewer', action='store_true', help='Show the single training environment in MuJoCo')
    parser.add_argument('--out', type=Path, default=Path('runs') / datetime.now().strftime('%Y%m%d_%H%M%S'))
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--resume', type=Path, help='continue from a previous run directory')
    source.add_argument('--eval', type=Path, help='only evaluate a previous run directory')
    args = parser.parse_args()
    if args.viewer and args.eval:
        parser.error('Use bm50.watch for a saved policy')
    if args.trials <= 0 or args.steps <= 0:
        parser.error('steps and trials must be positive')
    torch.set_num_threads(1)
    previous = args.resume or args.eval
    if previous:
        if args.response_ms is not None:
            parser.error('Saved policies use their original response time')
        saved = json.loads((previous / 'settings.json').read_text(encoding='utf-8'))
        if 'delay_ms' in saved:
            parser.error('Legacy delayed policies are incompatible with the current sensor inputs.')
        cfg = Settings.from_saved(saved, resume_training=args.resume is not None)
        if cfg.curriculum and args.resume:
            parser.error('Use python -m bm50.parallel --resume RUN for curriculum policies')
    else:
        cfg = Settings() if args.response_ms is None else Settings(response_ms=args.response_ms)
    poses = POSES if args.pose == 'all' else (args.pose,)
    env = RightingEnv(cfg, poses)
    args.out.mkdir(parents=True, exist_ok=False)
    log.info('Output: %s', args.out.resolve())
    log.info('A0/A1 torque limit: +/-%.3f N m', cfg.torque_limit_nm)
    (args.out / 'settings.json').write_text(json.dumps(asdict(cfg), indent=2), encoding='utf-8')
    (args.out / 'run.json').write_text(json.dumps(vars(args), default=str, indent=2), encoding='utf-8')
    if args.eval:
        policy = PPO.load(previous / 'ppo.zip', device='cpu')
    else:
        if args.viewer:
            from .watch import LiveViewer
            env = LiveViewer(env, 'PPO training')
        monitor = Monitor(env, str(args.out / 'episodes'),
                          info_keywords=('pose', 'is_success', 'best_tilt_deg', 'tilt_deg'))
        if args.resume:
            policy = PPO.load(previous / 'ppo.zip', env=monitor, device='cpu')
        else:
            policy = PPO('MlpPolicy', monitor, n_steps=1024, batch_size=128, n_epochs=6,
                         gamma=0.995, gae_lambda=0.98, ent_coef=0.005, seed=args.seed, device='cpu')
        policy.set_logger(configure(str(args.out), ['csv']))
        def keep_training(_locals, _globals):
            return env.window.is_running()

        try:
            policy.learn(total_timesteps=args.steps, reset_num_timesteps=not args.resume,
                         callback=keep_training if args.viewer else None)
            policy.save(args.out / 'ppo.zip')
            log.info('Saved policy after %d steps', policy.num_timesteps)
            if args.viewer and not env.window.is_running():
                return
        finally:
            monitor.close()
        policy = PPO.load(args.out / 'ppo.zip', device='cpu')
    if args.eval:
        env.close()
    evaluate(policy, cfg, args.trials, args.seed + 10000, args.out / 'evaluation.csv')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    main()
