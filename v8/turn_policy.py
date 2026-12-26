"""Self-contained SB3 policy: the original actor is serialized, never loaded by reference."""
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy

from .micro_turn import TURN_RATE
from .omni import WZ_MAX


class SteeringActor(nn.Module):
    def __init__(self, trim_limit):
        super().__init__()
        self.trim_limit = trim_limit
        self.base = nn.Sequential(nn.Linear(28, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 6))
        self.base.requires_grad_(False)
        self.trim = nn.Sequential(nn.Linear(30, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 6))
        nn.init.zeros_(self.trim[-1].weight)
        nn.init.zeros_(self.trim[-1].bias)

    def forward(self, obs):
        gate = (obs[:, 29:30].abs() * (WZ_MAX / TURN_RATE)).clamp(max=1.)
        return self.base(obs[:, :28].contiguous()) + gate * (self.trim_limit * torch.tanh(self.trim(obs) / 0.1))


class MicroTurnPolicy(ActorCriticPolicy):
    def __init__(self, *args, trim_limit=0.02, **kwargs):
        # Round 1 archives omit this key; new PPO archives persist it in policy_kwargs.
        self.trim_limit = trim_limit
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(), trim_limit=self.trim_limit)

    def _build(self, lr_schedule):
        if self.observation_space.shape != (30,) or self.action_space.shape != (6,):
            raise ValueError('MicroTurnPolicy requires 30 inputs and six joint targets')
        # Empty pi extractor passes the observation to SteeringActor for both predict and evaluate_actions.
        self.net_arch = dict(pi=[], vf=[64, 64])
        super()._build(lr_schedule)
        self.action_net = SteeringActor(self.trim_limit)
        self.optimizer = self.optimizer_class((p for p in self.parameters() if p.requires_grad),
                                              lr=lr_schedule(1), **self.optimizer_kwargs)

    @torch.no_grad()
    def inherit(self, source):
        if isinstance(source, MicroTurnPolicy):
            self.load_state_dict(source.state_dict(), strict=True)
            # Match the local slope through tanh when widening the available travel.
            if self.trim_limit != source.trim_limit:
                scale = source.trim_limit / self.trim_limit
                output = self.action_net.trim[-1]
                output.weight.mul_(scale)
                output.bias.mul_(scale)
            return
        actor = self.action_net.base
        actor[:4].load_state_dict(source.mlp_extractor.policy_net.state_dict(), strict=True)
        actor[4].load_state_dict(source.action_net.state_dict(), strict=True)
        vf = source.mlp_extractor.value_net.state_dict()
        vf['0.weight'] = nn.functional.pad(vf['0.weight'], (0, 2))
        self.mlp_extractor.value_net.load_state_dict(vf, strict=True)
        self.value_net.load_state_dict(source.value_net.state_dict(), strict=True)
        self.log_std.copy_(source.log_std)
