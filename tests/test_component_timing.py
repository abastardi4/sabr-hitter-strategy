import unittest
from sabr_strategy.engine import State, Branch, validate_branch, resolve_walkoff_branch


class ComponentTiming(unittest.TestCase):
    def test_earlier_run_survives_terminal_force_out(self):
        state = State(5, False, 0, 1, 5)
        branch = Branch(1.0, 1, 3, 0, third_out_force=True, last_play_runs=0)
        validate_branch(state, branch)

    def test_winning_runner_event_precedes_later_strikeout(self):
        state = State(9, True, 0, 1, 4)
        branch = Branch(
            1.0,
            1,
            2,
            0,
            outcome="strikeout",
            last_play_runs=0,
            prior_components=((1, 1, 0, False, False, False, 1),),
        )
        actual = resolve_walkoff_branch(state, branch)
        self.assertFalse(actual.completes_pa)
        self.assertEqual((actual.runs, actual.outs_after, actual.last_play_runs), (1, 1, 1))
        validate_branch(state, actual)

    def test_home_run_cannot_happen_after_earlier_walkoff(self):
        state = State(9, True, 0, 1, 4)
        branch = Branch(
            1.0,
            2,
            1,
            0,
            outcome="home_run",
            last_play_runs=1,
            prior_components=((1, 1, 0, False, False, False, 1),),
        )
        self.assertEqual(resolve_walkoff_branch(state, branch).runs, 1)


if __name__ == "__main__":
    unittest.main()
