from dataclasses import asdict, dataclass, field

from .omni import COMMANDS, SLOW_COMMANDS
from .micro_turn import COMMANDS as TURN_COMMANDS, MEDIUM_COMMANDS
from .switch_turn import SWITCH_GROUPS
from .backward import COMMANDS as BACK_COMMANDS


@dataclass(frozen=True)
class StageSpec:
    stage: str
    name: str
    threshold: float
    groups: tuple
    reset_roll_deg: float
    reset_pitch_deg: float
    reset_joint_deg: float
    reset_spin_rad_s: float = 0.0
    push_force_n: float = 0.0
    push_min_n: float = 0.0
    push_duration_ms: int = 100
    push_start_ms: int = 1000
    hold_ms: int = 2000
    obs_dim: int = 24
    exploration_std: float = 0.2


OMNI_STAGES = ('W5.1', 'W5.1a')
TURN_ORDER = ('W5.2a', 'W5.2b', 'W5.2c', 'W5.3a')
CONTINUOUS_STAGES = ('W4', 'W4.1', 'W5.0', *TURN_ORDER, *OMNI_STAGES)
STAGE_ORDER = ('S1', 'S2', 'S3', 'W1', 'W2', 'W3.0', 'W3.1', 'W3', 'W4', 'W4.1', 'W5.0', 'W5.1')
SLOW_ORDER = ('W5.1a',)
BALANCE_ORDER = ('B1', 'B2')
FUSION_ORDER = ('B3.1', 'B3.2')
REQUIRED_STREAK = 3
PUSH_DIRECTIONS = {
    'push_x+': (1.0, 0.0),
    'push_x-': (-1.0, 0.0),
    'push_y+': (0.0, 1.0),
    'push_y-': (0.0, -1.0),
}
W1_GROUPS = ('lean_left', 'lean_right', 'center')
W2_GROUPS = ('swing_left', 'swing_right')
RESET_GROUPS = ('train', 'nominal', 'pitch', 'roll', 'joint', 'combined',
                *PUSH_DIRECTIONS, *W1_GROUPS, *W2_GROUPS)
STAGES = {
    'W5.3a': StageSpec(
        stage='W5.3a', name='W5.3a 标准稳退', threshold=0.90, groups=tuple(BACK_COMMANDS),
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=0, obs_dim=30, exploration_std=0.015,
    ),
    'W5.2c': StageSpec(
        stage='W5.2c', name='W5.2c 连续指令切换', threshold=0.90, groups=SWITCH_GROUPS,
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=0, obs_dim=30, exploration_std=0.018,
    ),
    'W5.2b': StageSpec(
        stage='W5.2b', name='W5.2b 中弯转向前进', threshold=0.90, groups=tuple(MEDIUM_COMMANDS),
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=0, obs_dim=30, exploration_std=0.025,
    ),
    'W5.2a': StageSpec(
        stage='W5.2a', name='W5.2a 稳走微弯', threshold=0.90, groups=tuple(TURN_COMMANDS),
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=0, obs_dim=30, exploration_std=0.015,
    ),
    'W5.1a': StageSpec(
        stage='W5.1a', name='W5.1a 慢速四向平衡', threshold=0.90, groups=tuple(SLOW_COMMANDS),
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=0, obs_dim=30, exploration_std=0.07,
    ),
    'W5.1': StageSpec(
        stage='W5.1', name='W5.1 四向指令行走', threshold=0.90, groups=tuple(COMMANDS),
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=0, obs_dim=30, exploration_std=0.08,
    ),
    'W5.0': StageSpec(
        stage='W5.0', name='W5.0 自由姿态大步幅直走', threshold=0.90, groups=W2_GROUPS,
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=0, obs_dim=28, exploration_std=0.20,
    ),
    'W4.1': StageSpec(
        stage='W4.1', name='W4.1 长时连续直走', threshold=0.90, groups=W2_GROUPS,
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=0, obs_dim=28, exploration_std=0.015,
    ),
    'W4': StageSpec(
        stage='W4', name='W4 六轴连续动态行走', threshold=0.90, groups=W2_GROUPS,
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=0, obs_dim=28, exploration_std=0.035,
    ),
    'B3.2': StageSpec(
        stage='B3.2', name='B3.2 十二步连续前进', threshold=0.90, groups=W2_GROUPS,
        reset_roll_deg=0, reset_pitch_deg=0, reset_joint_deg=0, hold_ms=50, obs_dim=28,
        exploration_std=0.12,
    ),
    'B3.1': StageSpec(
        stage='B3.1', name='B3.1 四步动态接管', threshold=0.90, groups=W2_GROUPS,
        reset_roll_deg=0, reset_pitch_deg=0, reset_joint_deg=0, hold_ms=50, obs_dim=28,
    ),
    'B1': StageSpec(
        stage='B1', name='B1 双支撑主动寻稳', threshold=0.90, groups=W2_GROUPS,
        reset_roll_deg=0, reset_pitch_deg=0, reset_joint_deg=0, hold_ms=300,
    ),
    'B2': StageSpec(
        stage='B2', name='B2 正常落地动态寻稳', threshold=0.90, groups=W2_GROUPS,
        reset_roll_deg=0, reset_pitch_deg=0, reset_joint_deg=0, hold_ms=150,
    ),
    'S1': StageSpec(
        stage='S1',
        name='S1 微屈站立保持',
        threshold=0.95,
        groups=('nominal', 'pitch', 'roll', 'joint'),
        reset_roll_deg=0.5,
        reset_pitch_deg=1.0,
        reset_joint_deg=1.0,
    ),
    'S2': StageSpec(
        stage='S2',
        name='S2 姿态恢复',
        threshold=0.95,
        groups=('pitch', 'roll', 'joint', 'combined'),
        reset_roll_deg=2.0,
        reset_pitch_deg=3.0,
        reset_joint_deg=4.0,
        reset_spin_rad_s=0.5,
    ),
    'S3': StageSpec(
        stage='S3',
        name='S3 抗推恢复',
        threshold=0.90,
        groups=tuple(PUSH_DIRECTIONS),
        reset_roll_deg=0.5,
        reset_pitch_deg=1.0,
        reset_joint_deg=1.0,
        push_force_n=1.5,
        push_min_n=0.5,
        push_duration_ms=100,
        push_start_ms=1000,
    ),
    'W1': StageSpec(
        stage='W1',
        name='W1 双支撑重心跟随',
        threshold=0.95,
        groups=W1_GROUPS,
        reset_roll_deg=2.5,
        reset_pitch_deg=1.0,
        reset_joint_deg=1.0,
        hold_ms=200,
        obs_dim=24,
    ),
    'W2': StageSpec(
        stage='W2',
        name='W2 单脚卸载与落地',
        threshold=0.90,
        groups=W2_GROUPS,
        reset_roll_deg=0.5,
        reset_pitch_deg=1.0,
        reset_joint_deg=1.0,
        hold_ms=200,
        obs_dim=26,
        exploration_std=0.5,
    ),
    'W3.0': StageSpec(
        stage='W3.0', name='W3.0 单步落地动态平衡恢复', threshold=0.90, groups=W2_GROUPS,
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=50, obs_dim=28, exploration_std=0.2,
    ),
    'W3.1': StageSpec(
        stage='W3.1', name='W3.1 两步交替与落地回稳', threshold=0.90, groups=W2_GROUPS,
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        hold_ms=50, obs_dim=28, exploration_std=0.2,
    ),
    'W3': StageSpec(
        stage='W3', name='W3 连续交替迈步', threshold=0.90, groups=W2_GROUPS,
        reset_roll_deg=0.5, reset_pitch_deg=1.0, reset_joint_deg=1.0,
        obs_dim=28, exploration_std=0.2,
    ),
}


@dataclass
class Progress:
    stage: str = 'S1'
    streak: int = 0
    checks: int = 0
    passed_stages: list = field(default_factory=list)
    complete: bool = False
    awaiting_review: bool = False
    history: list = field(default_factory=list)

    @property
    def spec(self):
        return STAGES[self.stage]

    @property
    def next_stage(self):
        order = next(seq for seq in (BALANCE_ORDER, FUSION_ORDER, STAGE_ORDER, SLOW_ORDER, TURN_ORDER) if self.stage in seq)
        index = order.index(self.stage)
        if index + 1 >= len(order):
            return None
        return order[index + 1]

    def _score(self, rates):
        spec = self.spec
        missing = [group for group in spec.groups if group not in rates]
        if missing:
            raise ValueError(f'Missing evaluation groups for {self.stage}: {missing}')
        return float(min(rates[group] for group in spec.groups))

    def record(self, rates):
        score = self._score(rates)
        passed = score >= self.spec.threshold
        self.checks += 1
        self.streak = self.streak + 1 if passed else 0
        self.history.append({
            'stage': self.stage,
            'kind': 'eval',
            'score': score,
            'threshold': self.spec.threshold,
            'passed': passed,
            'streak': self.streak,
            'checks': self.checks,
            'rates': dict(rates),
        })
        return score, self.streak >= REQUIRED_STREAK

    def confirm(self, rates):
        score = self._score(rates)
        passed = score >= self.spec.threshold
        self.checks += 1
        self.history.append({
            'stage': self.stage,
            'kind': 'gate',
            'score': score,
            'threshold': self.spec.threshold,
            'passed': passed,
            'streak': self.streak if passed else 0,
            'checks': self.checks,
            'rates': dict(rates),
        })
        if passed:
            self.promote()
        else:
            self.streak = 0
        return passed, score

    def promote(self):
        if self.stage not in self.passed_stages:
            self.passed_stages.append(self.stage)
        self.awaiting_review = True
        self.streak = REQUIRED_STREAK
        if self.next_stage is None:
            self.complete = True

    def advance_auto(self):
        if not self.awaiting_review:
            return False
        next_stage = self.next_stage
        if next_stage is None:
            return False
        self.stage = next_stage
        self.streak = 0
        self.checks = 0
        self.awaiting_review = False
        return True

    def override_stage(self, stage):
        if stage not in STAGES:
            raise ValueError(f'Unknown stage: {stage}')
        self.stage = stage
        self.streak = 0
        self.checks = 0
        self.awaiting_review = False
        self.complete = False

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, saved):
        allowed = {key: saved[key] for key in cls.__dataclass_fields__ if key in saved}
        progress = cls(**allowed)
        if progress.stage not in STAGES:
            raise ValueError(f'Unknown saved stage: {progress.stage}')
        return progress
