import unittest

from sabr_strategy.pitches import club, compatible_result


class PitchIdentityTests(unittest.TestCase):
    def test_club_changes_are_explicit(self):
        self.assertEqual(club("ATH"), club("OAK"))
        self.assertEqual(club("LAA"), "ANA")
        self.assertEqual(club("SF"), "SFN")

    def test_joint_double_play_does_not_hide_strikeout(self):
        self.assertTrue(compatible_result("strikeout_double_play", "strikeout"))
        self.assertFalse(compatible_result("strikeout_double_play", "other_double_play"))
        self.assertTrue(compatible_result("sac_fly_double_play", "sac_fly"))
        self.assertTrue(compatible_result("double_play", "grounded_into_double_play"))


if __name__ == "__main__":
    unittest.main()
