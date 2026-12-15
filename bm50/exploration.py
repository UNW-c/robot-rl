"""Scheduled Gaussian policy for the two BM50 position targets."""
from math import cos, radians

import torch
from torch.nn import functional as F
from stable_baselines3.common.policies import ActorCriticPolicy


QUIET_DEG = 0.8
COURSE_CAP_DEG = (2., 4., 9., 22., 25.)
LIMITS_DEG = (110., 120.)
UPRIGHT_Z = cos(radians(30))
LIFT_Z = cos(radians(40))


class RightingPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Retain the SB3 parameter layout for existing PPO checkpoints. The saved
        # log_std is the normalized ceiling, fixed throughout each rollout/update.
        self.log_std.requires_grad_(False)
        self.register_buffer('limits_deg', torch.tensor(LIMITS_DEG), persistent=False)
        self.upright = torch.nn.Module()
        self.set_course(1)

    def protect_upright(self, source):
        """Keep fixed low-tilt coefficients for the same three affine layers."""
        for i, layer in enumerate((source.mlp_extractor.policy_net[0],
                                   source.mlp_extractor.policy_net[2], source.action_net)):
            self.upright.register_buffer(f'w{i}', layer.weight.detach().clone())
            self.upright.register_buffer(f'b{i}', layer.bias.detach().clone())

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Viewer and evaluation instances alternate between old and guided checkpoints.
        if 'upright.w0' in state_dict and not hasattr(self.upright, 'w0'):
            self.protect_upright(self)
        elif 'upright.w0' not in state_dict and hasattr(self.upright, 'w0'):
            self.upright = torch.nn.Module()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _mean(self, features):
        if not hasattr(self.upright, 'w0'):
            return self.action_net(self.mlp_extractor.forward_actor(features))
        # Gain scheduling inside a single actor. Interpolate before each nonlinearity,
        # sharing the same hidden vector. Only high-tilt coefficients receive gradients.
        scale = ((UPRIGHT_Z - features[..., 10:11]) / (UPRIGHT_Z - LIFT_Z)).clamp(0., 1.)
        hidden = features
        net = self.mlp_extractor.policy_net
        for i, layer in enumerate((net[0], net[2], self.action_net)):
            low = F.linear(hidden, getattr(self.upright, f'w{i}'), getattr(self.upright, f'b{i}'))
            hidden = torch.lerp(low, layer(hidden), scale)
            if i < 2:
                hidden = net[2*i+1](hidden)
        return hidden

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
        mean = self._mean(features)
        return self.action_dist.proba_distribution(mean, torch.log(self.sigma_deg(obs) / self.limits_deg))

    def forward(self, obs, deterministic=False):
        dist = self.get_distribution(obs)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, self.predict_values(obs), dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        dist = self.get_distribution(obs)
        return self.predict_values(obs), dist.log_prob(actions), dist.entropy()
