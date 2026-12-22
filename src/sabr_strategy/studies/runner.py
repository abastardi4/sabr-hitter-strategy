"""Execute an import-safe historical benchmark stage in an explicit workspace."""

import importlib
import sys


def main():
    name = sys.argv.pop(1)
    if name not in {
        "historical_halves",
        "case_prices",
        "refit",
        "late_check",
        "profiles",
        "validate_prices",
        "one_strike",
        "pitchless_check",
        "screens",
        "explorer",
        "diagnostics",
        "pitch_probe",
        "challenger",
        "rolling_inputs",
        "rolling_scores",
        "aggregate",
        "pitch_validation",
        "continuations",
        "contrasts",
        "summaries",
        "figure",
        "opportunity_test",
        "integrity",
        "verify_saved",
    }:
        raise ValueError("Unknown study stage")
    importlib.import_module("sabr_strategy.studies." + name).main()


if __name__ == "__main__":
    main()
