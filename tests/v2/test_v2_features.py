from __future__ import annotations

import unittest

from v2.features import FEATURE_NAMES, feature_vector, independent_feature_dict


class V2FeatureTests(unittest.TestCase):
    def test_features_ignore_rollout_and_label_fields(self):
        base = {"question": "There are 4 apples.", "prefix_text": "Step 1", "original_step_text": "Step 2: 4+3=7", "step_index": 1, "num_steps": 4}
        altered = dict(base, fate_critical_label=1, boundary_label=1, step_entropy=999, top1_top2_gap=-999, candidate_rollouts=[{"is_correct": False}])
        self.assertEqual(feature_vector(base), feature_vector(altered))

    def test_feature_vector_is_finite_and_stable(self):
        row = {"question": "q", "prefix_text": "", "original_step_text": "", "step_index": 0, "num_steps": 1}
        values = feature_vector(row)
        self.assertEqual(len(values), len(FEATURE_NAMES))
        self.assertTrue(all(value == value and abs(value) < 1e9 for value in values))

    def test_new_number_ratio(self):
        row = {"question": "There are 4 apples", "prefix_text": "", "original_step_text": "4 + 3 = 7", "step_index": 0, "num_steps": 2}
        self.assertAlmostEqual(independent_feature_dict(row)["new_number_ratio"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
