"""Versioned, frozen joint responses shared by every scoring path.

Doses are unconditional probability mass. Costs are incurred on attempting a
plan, including a no-delivery outcome. Responses describe scenarios, not intent.
"""

from dataclasses import dataclass, asdict
import math
from .frontiers import perturb_distribution


@dataclass(frozen=True)
class ResponseSpec:
    name: str
    k_drop: float = 0.02
    hr_loss: float = 0.005
    bb_loss: float = 0.0
    k_recipient: str = "K_to_contact"
    hr_recipient: str = "HR_to_contact"
    bb_recipient: str = "BB_to_contact"
    explicit_cost_wp: float = 0.0
    version: str = "2.0"

    def __post_init__(self):
        if not self.name or not self.version:
            raise ValueError("response identity and version required")
        if any(
            not math.isfinite(x) or x < 0
            for x in (self.k_drop, self.hr_loss, self.bb_loss, self.explicit_cost_wp)
        ):
            raise ValueError("finite nonnegative doses and attempt cost required")

    def delta(self, directions):
        keys = next((list(d) for d in directions.values() if d is not None), [])
        if not keys:
            raise ValueError("response requires outcome support")
        delta = dict.fromkeys(keys, 0.0)
        for mass, name in (
            (self.k_drop, self.k_recipient),
            (self.hr_loss, self.hr_recipient),
            (self.bb_loss, self.bb_recipient),
        ):
            if not mass:
                continue
            direction = directions.get(name)
            if direction is None:
                raise ValueError("unsupported response direction: " + name)
            if set(direction) != set(keys):
                raise ValueError("response directions must use identical outcome keys")
            for key in keys:
                delta[key] += mass * direction[key]
        return delta

    def candidate(self, baseline, directions):
        return perturb_distribution(baseline, other_delta=self.delta(directions))

    def record(self):
        return asdict(self)


def response_specs(config=None):
    config = config or {}
    if "joint_responses" in config:
        specs = tuple(ResponseSpec(**x) for x in config["joint_responses"])
    else:
        cost = config.get("explicit_execution_cost_wp", 0.0)
        specs = (
            ResponseSpec("no_execution", 0.0, 0.0, explicit_cost_wp=cost),
            ResponseSpec("partial_execution", 0.01, 0.0025, explicit_cost_wp=cost),
            ResponseSpec("declared_response", explicit_cost_wp=cost),
            ResponseSpec("weak_contact", k_recipient="K_to_weak", explicit_cost_wp=cost),
            ResponseSpec("double_play_stress", k_recipient="K_to_GDP", explicit_cost_wp=cost),
        )
    if not specs or len({s.name for s in specs}) != len(specs):
        raise ValueError("unique response names required")
    return specs
