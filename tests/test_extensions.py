"""Small independently calculable cases for the reorganized experiments."""

import unittest
import numpy as np
import pandas as pd
from dropout_markov.experiments.deadline import phase_risk, estimate_phase
from dropout_markov.experiments.multicohort import wave_filter
from dropout_markov.inactivity import compute_streak


class ExtensionTests(unittest.TestCase):
    def test_phase_order_is_chronological_and_noncommuting(self):
        # Active -> inactive first, then inactive -> withdrawn: order matters.
        a = pd.DataFrame([[0, 1, 0], [0, 1, 0], [0, 0, 1]])
        b = pd.DataFrame([[1, 0, 0], [0, 0, 1], [0, 0, 1]])
        matrices = {"ordinary": a, "deadline": b}
        self.assertEqual(phase_risk(matrices, ["ordinary", "deadline"])[0], 1)
        self.assertEqual(phase_risk(matrices, ["deadline", "ordinary"])[0], 0)

    def test_unobserved_phase_row_uses_matched_training_baseline(self):
        states = ["00", "Active", "Withdrawn"]
        baseline = pd.DataFrame(
            [[0.5, 0.4, 0.1], [0.1, 0.8, 0.1], [0, 0, 1]], index=states, columns=states
        )
        counts = pd.DataFrame([[0, 0, 0], [1, 2, 1], [0, 0, 0]], index=states, columns=states)
        p, flags = estimate_phase(counts, baseline, "Withdrawn")
        np.testing.assert_array_equal(p.loc["00"], baseline.loc["00"])
        np.testing.assert_array_equal(p.loc["Withdrawn"], [0, 0, 1])
        self.assertTrue(flags.loc[flags.state_from.eq("00"), "fallback_to_A"].iloc[0])

    def test_streak_resets_at_registration_activity_and_student_boundary(self):
        weekly = pd.DataFrame(
            {
                "id_student": [1] * 7 + [2],
                "week": list(range(1, 8)) + [1],
                "state_base": ["00", "00", "00", "00", "0E", "00", "00", "00"],
                "is_at_risk": [0, 1, 1, 1, 1, 1, 1, 1],
            }
        )
        result = compute_streak(weekly)
        self.assertEqual(result.inactivity_streak.tolist(), [0, 1, 2, 3, 0, 1, 2, 1])
        self.assertEqual(result.iloc[3].state_inactivity, "00_3plus")
        with self.assertRaises(ValueError):
            compute_streak(weekly, cap=4)

    def test_wave_exclusion_uses_full_prior_roster(self):
        # ID 9 has no usable early observation, but appears in its raw roster.
        frame = pd.DataFrame(
            {"id_student": [1, 9, 2], "code_presentation": ["early", "late", "late"]}
        )
        result = wave_filter(frame, frame, {"early": {1, 9}, "late": {9, 2}}, ["early", "late"])
        self.assertEqual(result["late"][0].id_student.tolist(), [2])
        self.assertEqual(result["late"][1].id_student.tolist(), [2])
