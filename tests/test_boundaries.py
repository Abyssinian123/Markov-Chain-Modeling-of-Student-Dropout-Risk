import unittest
import numpy as np
import pandas as pd
from dropout_markov.common import activity_week, date_week
from dropout_markov.preprocess import unique_visits, activity_grid
from dropout_markov.markov import (
    adjacent_transitions,
    r_shift_transitions,
    count_transitions,
    estimate,
)
from dropout_markov.prediction import make_samples, risk_from_matrix


class BoundaryTests(unittest.TestCase):
    def test_r_date_boundaries(self):
        self.assertEqual(
            activity_week(pd.Series([0, 1, 7, 8, 14, 15])).tolist(), [1, 1, 1, 2, 2, 3]
        )
        self.assertEqual(
            date_week(pd.Series([-8, -7, -1, 0, 1, 7, 8])).tolist(), [-1, -1, 0, 0, 1, 1, 2]
        )
        self.assertTrue(pd.isna(date_week(pd.Series([np.nan]))[0]))

    def test_distinct_sites_not_activity_types_or_clicks(self):
        vle = pd.DataFrame(
            {
                "id_site": [10, 11, 12],
                "activity_type": ["page", "page", "forumng"],
                "week_from": [1, 1, np.nan],
            }
        )
        log = pd.DataFrame(
            {
                "id_student": [1] * 6,
                "id_site": [10, 10, 11, 12, 12, 10],
                "date": [0, 1, 7, 0, 7, -1],
            }
        )
        v = unique_visits(log, vle)
        self.assertEqual(len(v), 3)
        grid = activity_grid(v, vle, [1, 2], 2)
        self.assertEqual(grid.activity_state.tolist(), ["AE", "00", "00", "00"])
        self.assertEqual(grid.iloc[0].visited_planned_resources, 2)

    def test_no_plan_week_with_other_activity(self):
        vle = pd.DataFrame({"id_site": [10], "activity_type": ["page"], "week_from": [1]})
        logs = pd.DataFrame({"id_student": [1], "id_site": [10], "date": [8]})
        grid = activity_grid(unique_visits(logs, vle), vle, [1], 2)
        self.assertEqual(grid.activity_state.tolist(), ["00", "0E"])

    def test_global_r_shift_equivalence_and_incomplete_guard(self):
        x = pd.DataFrame(
            {
                "id_student": [1, 1, 2, 2],
                "week": [1, 2, 1, 2],
                "state_raw": ["00", "0E", "EE", "Withdrawn"],
            }
        )
        states = ["00", "0E", "EE", "Withdrawn"]
        pd.testing.assert_frame_equal(
            count_transitions(r_shift_transitions(x), states),
            count_transitions(adjacent_transitions(x, "state_raw"), states),
        )
        with self.assertRaises(ValueError):
            r_shift_transitions(x.drop(index=1))

    def test_zero_row_pooled_fallback_and_absorbing(self):
        c = pd.DataFrame(
            [[1, 1, 0], [0, 0, 0], [0, 0, 0]],
            index=["00", "0E", "Withdrawn"],
            columns=["00", "0E", "Withdrawn"],
        )
        p, flags = estimate(c, True)
        self.assertEqual(flags, ["0E"])
        np.testing.assert_array_equal(p.iloc[1].to_numpy(), [0.5, 0.5, 0])
        np.testing.assert_array_equal(p.iloc[-1].to_numpy(), [0, 0, 1])

    def test_future_four_week_label_boundaries(self):
        # At t=10, day70 is already withdrawn; 71 and98 are positive;99 is outside.
        w = pd.DataFrame(
            {
                "id_student": [1, 2, 3, 4, 5],
                "week": [10] * 5,
                "state_base": ["00"] * 5,
                "is_at_risk": [0, 1, 1, 1, 1],
                "date_unregistration": [70, 71, 98, 99, np.nan],
                "split": ["test"] * 5,
            }
        )
        c = {
            "prediction_week_min": 10,
            "prediction_week_max": 10,
            "horizon_weeks": 4,
            "week_max": 29,
        }
        s = make_samples(w, c, pd.DataFrame({"week": [10], "phase": ["ordinary"]}))
        self.assertEqual(s.id_student.tolist(), [2, 3, 4, 5])
        self.assertEqual(s.y_true.tolist(), [1, 1, 0, 0])

    def test_finite_horizon_probability(self):
        p = pd.DataFrame(
            [[0.8, 0.2], [0, 1]], index=["00", "Withdrawn"], columns=["00", "Withdrawn"]
        )
        s = pd.DataFrame({"state_base": ["00"]})
        self.assertAlmostEqual(risk_from_matrix(p, s, 4)[0], 1 - 0.8**4)


if __name__ == "__main__":
    unittest.main()
