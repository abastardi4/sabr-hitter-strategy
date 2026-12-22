"""Validated research settings; historical fit settings remain in config.json."""

import json
import math
from pathlib import Path
from .policy.actions import Action
from .policy.delivery import DeliveryMixture


def load_config(root):
    root = Path(root)
    settings = json.loads((root / "configs/analysis.json").read_text())
    actions = json.loads((root / "configs/actions.json").read_text())
    delivery = json.loads((root / "configs/delivery_scenarios.json").read_text())
    if any(x["schema_version"] != "3.0" for x in (settings, actions, delivery)):
        raise ValueError("unsupported configuration schema")
    if settings["development_year"] >= settings["evaluation_year"]:
        raise ValueError("development must precede evaluation")
    if (settings["development_year"], settings["evaluation_year"]) != (2024, 2025):
        raise ValueError(
            "This preserved release supports 2024 development and 2025 evaluation; new years require a validated input/model release"
        )
    for value in [
        settings["threshold_wp"],
        settings["attempt_cost_wp"],
        *settings["threshold_curve"],
        *delivery["cost_sensitivity_wp"],
    ]:
        if not math.isfinite(value) or value < 0:
            raise ValueError("costs and thresholds must be nonnegative")
    specs = [
        Action(
            p["action_id"],
            k,
            h,
            p["replacement"],
            actions["bb_loss"],
            actions["dose_unit"],
            actions["response_source"],
            p["status"],
        )
        for p in actions["pathways"]
        for k in actions["k_drop_grid"]
        for h in actions["hr_loss_grid"]
    ]
    specs += [
        Action(
            p["action_id"],
            k,
            h,
            p["replacement"],
            0.0,
            "relative_fraction_of_donor",
            actions["response_source"],
            p["status"],
        )
        for p in actions["pathways"]
        for k in actions["relative_k_reduction_grid"]
        for h in actions["relative_hr_reduction_grid"]
    ]
    if len({(s.action_id, s.dose_id) for s in specs}) != len(specs):
        raise ValueError("duplicate action/dose")
    mixtures = []
    for item in delivery["mixtures"]:
        mixtures.append(
            (
                item["assumption_set_id"],
                DeliveryMixture(
                    item["delivered"], item["null"], item["adverse"], delivery["source"]
                ),
            )
        )
    if len({k for k, _ in mixtures}) != len(mixtures):
        raise ValueError("duplicate assumption set")
    return settings, specs, mixtures
