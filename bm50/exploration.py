"""Scheduled Gaussian policy for the two BM50 position targets."""
import torch
from stable_baselines3.common.policies import ActorCriticPolicy


QUIET_DEG = 0.8
COURSE_CAP_DEG = (2., 4., 9., 22., 25.)
LIMITS_DEG = (110., 120.)


class RightingPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Retain the SB3 parameter layout for existing PPO checkpoints. The saved
        # log_std is the normalized ceiling, fixed throughout each rollout/update.
        self.log_std.requires_grad_(False)
        self.register_buffer('limits_deg', torch.tensor(LIMITS_DEG), persistent=False)
        self.set_course(1)

    def set_course(self, level):
        self.log_std.copy_(torch.log(COURSE_CAP_DEG[level - 1] / self.limits_deg))

    def sigma_deg(self, obs):
        # Observation 10 is vertical alignment in the IMU frame. Reconstruct the
        # same per-sample noise when PPO shuffles transitions into minibatches.
        tilt = torch.rad2deg(torch.acos(obs[..., 10:11].clamp(-1., 1.)))
        spread = QUIET_DEG + (tilt - 5).clamp(0, 45) * (9 - QUIET_DEG) / 45
        spread = spread + (tilt - 50).clamp(0, 40) * (25 - 9) / 40
        return torch.minimum(spread, self.log_std.exp() * self.limits_deg)

    def get_distribution(self, obs):
        features = self.extract_features(obs)
        mean = self.action_net(self.mlp_extractor.forward_actor(features))
        return self.action_dist.proba_distribution(mean, torch.log(self.sigma_deg(obs) / self.limits_deg))

    def forward(self, obs, deterministic=False):
        dist = self.get_distribution(obs)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, self.predict_values(obs), dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        dist = self.get_distribution(obs)
        return self.predict_values(obs), dist.log_prob(actions), dist.entropy()
