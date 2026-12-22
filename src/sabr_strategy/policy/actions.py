"""Finite joint-response scenarios, expressed as absolute probability transfers."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Action:
    action_id: str
    k_drop: float
    hr_loss: float
    replacement: str = "ordinary"
    bb_loss: float = 0.0
    unit: str = "absolute_probability_per_turn"
    response_source: str = "declared_scenario_not_estimated_instruction_effect"
    pathway_status: str = "turn_level_scenario"

    def __post_init__(self):
        if not self.action_id or self.replacement not in {"ordinary", "air", "ground"}:
            raise ValueError("invalid action identity or replacement")
        if self.unit not in {"absolute_probability_per_turn", "relative_fraction_of_donor"}:
            raise ValueError("dose units must explicitly identify absolute or relative mass")
        if any(
            not math.isfinite(x) or not 0 <= x <= 1
            for x in (self.k_drop, self.hr_loss, self.bb_loss)
        ):
            raise ValueError("finite probability doses required")
        if not self.response_source or not self.pathway_status:
            raise ValueError("response provenance and pathway status are required")

    @property
    def dose_id(self):
        prefix = "relative_" if self.unit == "relative_fraction_of_donor" else ""
        return prefix + f"k{self.k_drop:g}_hr{self.hr_loss:g}_bb{self.bb_loss:g}"
