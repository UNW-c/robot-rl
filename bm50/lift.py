"""C4 physical handoff criteria, measured in degrees and inverse seconds."""
from math import cos, radians

HANDOFF_MS = {'x90': 400, 'x-90': 300, 'y90': 1200, 'y-90': 1200}
BRIDGE_MS = {'x90': 300, 'x-90': 200, 'y90': 1000, 'y-90': 1000}
PROGRESS_WEIGHT = 4.0
DISTANCE_COST_PER_S = 0.6
OFF_AXIS_COST_PER_S = 2.0
STALL_COST_PER_S = 5.0
HANDOFF_BONUS = 1.5
FADE_START = cos(radians(55))
FADE_END = cos(radians(35))


def rising_rate(up, omega):
    # For world vertical expressed in body axes, du/dt = u cross omega.
    return up[0] * omega[1] - up[1] * omega[0]


def in_handoff(tilt, angles_deg, rate):
    return bool(15 < tilt <= 35 and abs(angles_deg[0]) >= 80
                and abs(angles_deg[1]) <= 55 and rate >= 0.5)


def longitudinal_weight(x, y):
    return x*x / max(x*x + y*y, 1e-8)


def off_axis_cost(up, joints, command):
    """Penalize premature lateral deflection while the body still needs support."""
    x, y, z = up
    if z >= FADE_END:
        return 0.
    weight = longitudinal_weight(x, y)
    # Lateral falls tolerate small corrections. For longitudinal falls A0
    # needs freedom to unfold once A1 has taken the load.
    side = max(0., abs(command[1]) - 0.1)**2
    load = -joints[1] if x >= 0 else joints[1]
    early = min(1., max(0., 1 - load / 0.55))
    front = early * max(0., abs(command[0]) - 0.1)**2
    cost = OFF_AXIS_COST_PER_S * ((1 - weight) * side + weight * front)
    # In the +X support pocket, retaining both extended joints traps the body
    # near 57 degrees. Penalize sustained A1 extension only after A0 is loaded.
    if x < -0.7 and abs(y) < 0.25 and 0.34 < z < 0.71 and joints[0] > 0.68 and load > 0.85:
        cost += STALL_COST_PER_S * (max(0., command[1])**2 + max(0., 0.8 - command[0])**2)
    return cost


def lift_progress(up, joints):
    """Bounded potential. Use the actual tilt axis, including after a change of side."""
    x, y, z = up
    a0, a1 = joints
    # Fade joint guidance as the body rises from 55 to 35 degrees. This lets
    # A1 retract after supporting the body and leaves the landing policy free.
    upright = min(1., max(0., (z - FADE_START) / (FADE_END - FADE_START)))
    if upright == 1.:
        return 1.
    # On Y falls A0 supplies the lift. On X falls load A1 before opening A0.
    side = a0 if y >= 0 else -a0
    side -= 0.3 * abs(a1)
    load = -a1 if x >= 0 else a1
    ready = min(1., max(0., load / 0.75))
    front = 0.6 * load + 0.4 * (ready * a0 - (1 - ready) * abs(a0))
    weight = longitudinal_weight(x, y)
    score = (1 - weight) * side + weight * front
    return upright + (1 - upright) * min(1., max(-1., score)) * 0.75
