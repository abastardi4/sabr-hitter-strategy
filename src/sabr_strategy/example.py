"""Small offline worked example; no external data or fitted model required."""

import json
import numpy as np
from .policy.delivery import DeliveryMixture, expected_gain, adverse_boundary
from .policy.counts import absorb


def main():
    mix = DeliveryMixture(0.8, 0.2, 0.0)
    print(
        json.dumps(
            {
                "synthetic_inputs": {
                    "delivered_gain_wp": 0.006,
                    "adverse_gain_wp": -0.008,
                    "null_probability": 0.2,
                    "attempt_cost_wp": 0.0005,
                },
                "expected_gain_wp": expected_gain(0.006, -0.008, mix, 0.0005),
                "boundary": adverse_boundary(0.006, -0.008, 0.2, 0.0005, 0.003),
                "count_process_from_zero_zero": absorb(
                    np.tile([0.3, 0.15, 0.15, 0.2, 0.01, 0.19], (12, 1))
                )[0].tolist(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
