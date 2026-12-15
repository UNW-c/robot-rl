"""Scheduled Gaussian policy for the two BM50 position targets."""
from math import cos, radians

import torch
from torch.nn import functional as F
from stable_baselines3.common.policies import ActorCriticPolicy

from .environment import GYRO_SCALE_RAD_S


QUIET_DEG = 0.8
COURSE_CAP_DEG = (2., 4., 9., 22., 25.)
LIMITS_DEG = (110., 120.)
UPRIGHT_Z = cos(radians(30))
LIFT_Z = cos(radians(40))
RETURN_Z = cos(radians(5))
RETURN_START_Z = cos(radians(10))
RETURN_SPIN = 0.3
RETURN_START_SPIN = 1.
RETURN_NOISE_DEG = 10.
RETURN_ERROR_DEG = 45.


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

    @property
    def tuning_return(self):
        return hasattr(self.upright, 'joint_weights')

    def tune_return(self):
        """Train only the upright actor's joint inputs, keeping the C5 lift intact."""
        if self.tuning_return:
            return
        if not hasattr(self.upright, 'w0'):
            raise ValueError('Return tuning needs a protected C5 actor')
        self.mlp_extractor.policy_net.requires_grad_(False)
        self.action_net.requires_grad_(False)
        w = self.upright.w0
        self.upright.joint_weights = torch.nn.Parameter(torch.cat((w[:, 6:8], w[:, 11:]), dim=1))
        self.optimizer.add_param_group({'params': [self.upright.joint_weights]})

    @staticmethod
    def _return_fraction(obs):
        # Only use available IMU channels. A fast crossing of vertical is still a lift.
        alignment = (obs[..., 10:11] - RETURN_START_Z) / (RETURN_Z - RETURN_START_Z)
        spin = torch.linalg.vector_norm(obs[..., 3:6], dim=-1, keepdim=True) * GYRO_SCALE_RAD_S
        quiet = (RETURN_START_SPIN - spin) / (RETURN_START_SPIN - RETURN_SPIN)
        return torch.minimum(alignment, quiet).clamp(0., 1.)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Viewer and evaluation instances alternate between old and guided checkpoints.
        if self.tuning_return and 'upright.joint_weights' not in state_dict:
            self.optimizer.state.pop(self.upright.joint_weights, None)
            self.optimizer.param_groups.pop()
            del self.upright.joint_weights
            self.mlp_extractor.policy_net.requires_grad_(True)
            self.action_net.requires_grad_(True)
        if 'upright.w0' in state_dict and not hasattr(self.upright, 'w0'):
            self.protect_upright(self)
        elif 'upright.w0' not in state_dict and hasattr(self.upright, 'w0'):
            self.upright = torch.nn.Module()
        if 'upright.joint_weights' in state_dict:
            self.tune_return()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _mean(self, features):
        if not hasattr(self.upright, 'w0'):
            return self.action_net(self.mlp_extractor.forward_actor(features))
        # Gain scheduling inside a single actor. Interpolate before each nonlinearity,
        # sharing the same hidden vector. Return tuning changes only the first projection.
        scale = ((UPRIGHT_Z - features[..., 10:11]) / (UPRIGHT_Z - LIFT_Z)).clamp(0., 1.)
        hidden = features
        net = self.mlp_extractor.policy_net
        for i, layer in enumerate((net[0], net[2], self.action_net)):
            low = F.linear(hidden, getattr(self.upright, f'w{i}'), getattr(self.upright, f'b{i}'))
            if i == 0 and self.tuning_return:
                w, joints = self.upright.w0, self.upright.joint_weights
                tuned = torch.cat((w[:, :6], joints[:, :2], w[:, 8:11], joints[:, 2:]), dim=1)
                low = torch.lerp(low, F.linear(hidden, tuned, self.upright.b0), self._return_fraction(features))
            hidden = torch.lerp(low, layer(hidden), scale)
            if i < 2:
                hidden = net[2*i+1](hidden)
        return hidden

    def set_course(self, level):
        self.log_std.copy_(torch.log(COURSE_CAP_DEG[level - 1] / self.limits_deg))

    def sigma_deg(self, obs):
        if self.tuning_return:
            error = (obs[..., 6:8].abs() * self.limits_deg).amax(dim=-1, keepdim=True)
            fraction = self._return_fraction(obs) * (error / RETURN_ERROR_DEG).clamp(0., 1.)
            return QUIET_DEG + fraction * (RETURN_NOISE_DEG - QUIET_DEG)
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
