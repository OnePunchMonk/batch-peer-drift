#!/usr/bin/env python3
"""CPU unittest for experiments/alloc/analyze_alloc.py (pure stdlib).

Covers the preregistered verdict edges (equality boundaries, both failure
conditions), degenerate k (INCONCLUSIVE), score ties and None/NaN scores in
the policy rankings, the three sanity checks and their failures, Spearman
(ties, dropped pairs, undefined cases), the prompt-clustered bootstrap
(determinism, constant statistic), score extraction from shadow records,
and report assembly (smoke skips the verdict; sanity failure = INVALID).

Run:  python experiments/alloc/test_alloc.py
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import analyze_alloc as aa


def make_row(sample_id, score, c_skipped, cost=0.1, lpips_c_s4=0.0,
             lpips_c_a=0.0, prompt_id=None, seed=0):
    return {
        "sample_id": sample_id,
        "prompt_id": prompt_id if prompt_id is not None else sample_id,
        "seed": seed,
        "score": score,
        "c_skipped": list(c_skipped),
        "cost": cost,
        "lpips_c_s4": lpips_c_s4,
        "lpips_c_a": lpips_c_a,
    }


class TestExtractStepScore(unittest.TestCase):
    def test_extracts_step_record(self):
        records = [
            {"step": 2, "prefix": "Fn", "threshold": 0.12,
             "rows": [{"row": 0, "diff": 0.3, "below": False}],
             "batch_diff": 0.3, "batch_decision": False},
            {"step": 4, "prefix": "Fn", "threshold": 0.12,
             "rows": [{"row": 0, "diff": 0.05, "below": True}],
             "batch_diff": 0.05, "batch_decision": True},
        ]
        info = aa.extract_step_score(records, 4, threshold=0.12)
        self.assertTrue(info["found"])
        self.assertEqual(info["score"], 0.05)
        self.assertTrue(info["below"])
        self.assertEqual(info["batch_diff"], 0.05)
        self.assertTrue(info["batch_decision"])

    def test_missing_step(self):
        info = aa.extract_step_score([{"step": 2, "rows": []}], 4)
        self.assertFalse(info["found"])
        self.assertIsNone(info["score"])
        self.assertFalse(info["below"])

    def test_non_finite_diff_is_none_and_not_below(self):
        records = [{"step": 4, "prefix": "Fn", "threshold": 0.12,
                    "rows": [{"row": 0, "diff": None, "below": False}],
                    "batch_diff": None, "batch_decision": False}]
        info = aa.extract_step_score(records, 4, threshold=0.12)
        self.assertTrue(info["found"])
        self.assertIsNone(info["score"])
        self.assertFalse(info["below"])

    def test_prefers_fn_prefix(self):
        records = [
            {"step": 4, "prefix": "Bn", "threshold": 0.12,
             "rows": [{"row": 0, "diff": 0.9, "below": False}]},
            {"step": 4, "prefix": "Fn", "threshold": 0.12, "batch_diff": 0.05,
             "rows": [{"row": 0, "diff": 0.05, "below": True}]},
        ]
        info = aa.extract_step_score(records, 4, threshold=0.12)
        self.assertEqual(info["score"], 0.05)

    def test_below_uses_threshold_strictly(self):
        records = [{"step": 4, "prefix": "Fn",
                    "batch_diff": 0.12,
                    "rows": [{"row": 0, "diff": 0.12, "below": False}]}]
        info = aa.extract_step_score(records, 4, threshold=0.12)
        self.assertEqual(info["score"], 0.12)
        self.assertFalse(info["below"])  # strict <: 0.12 is not below 0.12


class TestPolicyLosses(unittest.TestCase):
    def test_basic(self):
        pl = aa.policy_losses([0.05, 0.20, 0.10, 0.30],
                              [1.0, 2.0, 3.0, 4.0],
                              ["a", "b", "c", "d"], threshold=0.12)
        self.assertEqual(pl["n"], 4)
        self.assertEqual(pl["k"], 2)
        self.assertEqual(pl["ordinary"]["indices"], [0, 2])
        self.assertEqual(pl["ordinary"]["sample_ids"], ["a", "c"])
        self.assertAlmostEqual(pl["ordinary"]["loss"], 1.0)   # (1+3)/4
        self.assertEqual(pl["reversed"]["indices"], [3, 1])
        self.assertAlmostEqual(pl["reversed"]["loss"], 1.5)   # (4+2)/4
        self.assertAlmostEqual(pl["mean_cost"], 2.5)
        self.assertAlmostEqual(pl["random"]["loss"], 1.25)    # 2*2.5/4

    def test_ties_break_by_sample_id(self):
        # 0.12 is NOT below the 0.12 threshold (strict <), so k = 2.
        pl = aa.policy_losses([0.5, 0.12, 0.12, 0.1, 0.1],
                              [10.0, 20.0, 30.0, 40.0, 50.0],
                              ["b", "a", "c", "d", "e"], threshold=0.12)
        self.assertEqual(pl["k"], 2)
        # ordinary: the two 0.1 scores (indices 3, 4)
        self.assertEqual(pl["ordinary"]["indices"], [3, 4])
        self.assertAlmostEqual(pl["ordinary"]["loss"], 18.0)  # (40+50)/5
        # reversed: 0.5 first, then the 0.12 tie broken by id ("a" < "c")
        self.assertEqual(pl["reversed"]["indices"], [0, 1])
        self.assertEqual(pl["reversed"]["sample_ids"], ["b", "a"])
        self.assertAlmostEqual(pl["reversed"]["loss"], 6.0)   # (10+20)/5
        self.assertAlmostEqual(pl["random"]["loss"], 12.0)     # 2*30/5

    def test_none_and_nan_scores_rank_as_plus_inf(self):
        for bad in (None, float("nan"), float("inf")):
            pl = aa.policy_losses([bad, 0.05, 0.5], [1.0, 2.0, 3.0],
                                  ["x", "y", "z"], threshold=0.12)
            self.assertEqual(pl["k"], 1)
            # ordinary: the only below-threshold score
            self.assertEqual(pl["ordinary"]["indices"], [1])
            self.assertAlmostEqual(pl["ordinary"]["loss"], 2.0 / 3.0)
            # reversed: the non-finite score sorts as +inf, i.e. highest
            self.assertEqual(pl["reversed"]["indices"], [0])
            self.assertEqual(pl["reversed"]["sample_ids"], ["x"])
            self.assertAlmostEqual(pl["reversed"]["loss"], 1.0 / 3.0)
            self.assertAlmostEqual(pl["random"]["loss"], 2.0 / 3.0)

    def test_k_zero(self):
        pl = aa.policy_losses([0.5, 0.12], [1.0, 2.0], ["a", "b"],
                              threshold=0.12)
        self.assertEqual(pl["k"], 0)
        self.assertEqual(pl["ordinary"]["indices"], [])
        self.assertEqual(pl["reversed"]["indices"], [])
        self.assertEqual(pl["ordinary"]["loss"], 0.0)
        self.assertEqual(pl["reversed"]["loss"], 0.0)
        self.assertEqual(pl["random"]["loss"], 0.0)

    def test_k_equals_n(self):
        pl = aa.policy_losses([0.01, 0.02], [1.0, 3.0], ["a", "b"],
                              threshold=0.12)
        self.assertEqual(pl["k"], 2)
        self.assertEqual(sorted(pl["ordinary"]["indices"]), [0, 1])
        self.assertEqual(sorted(pl["reversed"]["indices"]), [0, 1])
        self.assertAlmostEqual(pl["ordinary"]["loss"], 2.0)
        self.assertAlmostEqual(pl["reversed"]["loss"], 2.0)
        self.assertAlmostEqual(pl["random"]["loss"], 2.0)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            aa.policy_losses([], [], [])
        with self.assertRaises(ValueError):
            aa.policy_losses([0.1], [1.0, 2.0], ["a"])
        with self.assertRaises(ValueError):
            aa.policy_losses([0.1], [float("nan")], ["a"])


class TestVerdict(unittest.TestCase):
    def test_pass(self):
        v = aa.verdict(20, 0.10, 0.08, 0.09, 64)
        self.assertEqual(v["verdict"], "PASS")
        self.assertFalse(v["degenerate_k"])
        self.assertTrue(v["condition_1_reversed_le_factor_ordinary"]["holds"])
        self.assertTrue(v["condition_2_reversed_le_factor_random"]["holds"])

    def test_fail_condition_1(self):
        # reversed 0.09 > 0.85 * 0.10 = 0.085; condition 2 holds
        v = aa.verdict(20, 0.10, 0.09, 0.20, 64)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertFalse(v["condition_1_reversed_le_factor_ordinary"]["holds"])
        self.assertTrue(v["condition_2_reversed_le_factor_random"]["holds"])

    def test_fail_condition_2(self):
        # condition 1 holds (0.08 <= 0.085); reversed 0.08 > 0.95 * 0.08
        v = aa.verdict(20, 0.10, 0.08, 0.08, 64)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertTrue(v["condition_1_reversed_le_factor_ordinary"]["holds"])
        self.assertFalse(v["condition_2_reversed_le_factor_random"]["holds"])

    def test_degenerate_k_low(self):
        for k in (0, 1, 7):
            v = aa.verdict(k, 0.10, 0.01, 0.09, 64)
            self.assertEqual(v["verdict"], "INCONCLUSIVE")
            self.assertTrue(v["degenerate_k"])

    def test_degenerate_k_high(self):
        for k in (57, 63, 64):
            v = aa.verdict(k, 0.10, 0.01, 0.09, 64)
            self.assertEqual(v["verdict"], "INCONCLUSIVE")
            self.assertTrue(v["degenerate_k"])

    def test_boundary_k_is_evaluated(self):
        # k = 8 and k = 56 (n - 8) are NOT degenerate for n = 64
        for k in (8, 56):
            v = aa.verdict(k, 0.10, 0.08, 0.09, 64)
            self.assertFalse(v["degenerate_k"])
            self.assertEqual(v["verdict"], "PASS")
            self.assertEqual(v["k_max"], 56)

    def test_condition_1_equality_holds(self):
        # 0.85 * 1.0 == 0.85 exactly (multiplication by 1.0 is exact)
        v = aa.verdict(20, 1.0, 0.85, 1.0, 64)
        self.assertTrue(v["condition_1_reversed_le_factor_ordinary"]["holds"])
        self.assertEqual(v["verdict"], "PASS")
        just_above = math.nextafter(0.85, math.inf)
        v = aa.verdict(20, 1.0, just_above, 1.0, 64)
        self.assertFalse(v["condition_1_reversed_le_factor_ordinary"]["holds"])
        self.assertEqual(v["verdict"], "FAIL")

    def test_condition_2_equality_holds(self):
        v = aa.verdict(20, 10.0, 0.95, 1.0, 64)
        self.assertTrue(v["condition_1_reversed_le_factor_ordinary"]["holds"])
        self.assertTrue(v["condition_2_reversed_le_factor_random"]["holds"])
        self.assertEqual(v["verdict"], "PASS")
        just_above = math.nextafter(0.95, math.inf)
        v = aa.verdict(20, 10.0, just_above, 1.0, 64)
        self.assertFalse(v["condition_2_reversed_le_factor_random"]["holds"])
        self.assertEqual(v["verdict"], "FAIL")

    def test_zero_losses(self):
        v = aa.verdict(20, 0.0, 0.0, 0.0, 64)
        self.assertEqual(v["verdict"], "PASS")  # 0 <= 0.85*0 and 0 <= 0.95*0
        v = aa.verdict(20, 0.0, 0.01, 0.0, 64)
        self.assertEqual(v["verdict"], "FAIL")

    def test_custom_bounds(self):
        v = aa.verdict(11, 0.10, 0.08, 0.09, 64, k_max=10)
        self.assertEqual(v["verdict"], "INCONCLUSIVE")
        # small n: default k_max = n - k_min makes every k degenerate
        v = aa.verdict(2, 0.10, 0.08, 0.09, 4)
        self.assertEqual(v["verdict"], "INCONCLUSIVE")
        self.assertTrue(v["degenerate_k"])


class TestSanityChecks(unittest.TestCase):
    def test_all_pass(self):
        rows = [
            make_row("q01-s0", 0.05, [4], lpips_c_s4=0.0005),
            make_row("q02-s0", 0.50, [], lpips_c_a=0.0005),
            make_row("q03-s0", 0.50, [2, 3]),
            make_row("q04-s0", None, []),  # None score == not below
        ]
        res = aa.sanity_checks(rows)
        self.assertTrue(res["passed"])
        self.assertEqual(res["failures"], [])
        self.assertEqual(res["n_samples"], 4)
        self.assertEqual(res["n_skipped_exactly_step"], 1)
        self.assertEqual(res["n_skipped_nothing"], 2)

    def test_gate_mismatch_skipped_but_below(self):
        rows = [make_row("q01-s0", 0.05, [])]
        res = aa.sanity_checks(rows)
        self.assertFalse(res["passed"])
        self.assertEqual(len(res["failures"]), 1)
        self.assertIn("q01-s0", res["failures"][0])

    def test_gate_mismatch_below_but_not_skipped(self):
        # score >= threshold but step 4 skipped; lpips_c_s4 fine so only
        # check 1 fails
        rows = [make_row("q01-s0", 0.50, [4], lpips_c_s4=0.0)]
        res = aa.sanity_checks(rows)
        self.assertFalse(res["passed"])
        self.assertEqual(len(res["failures"]), 1)

    def test_none_score_must_not_be_skipped(self):
        rows = [make_row("q01-s0", None, [4], lpips_c_s4=0.0)]
        res = aa.sanity_checks(rows)
        self.assertFalse(res["passed"])

    def test_lpips_c_s4_failure_and_boundary(self):
        rows = [make_row("q01-s0", 0.05, [4], lpips_c_s4=0.01)]
        res = aa.sanity_checks(rows)
        self.assertFalse(res["passed"])
        self.assertIn("LPIPS(C, S4)", res["failures"][0])
        # exactly at the tolerance passes (<=)
        rows = [make_row("q01-s0", 0.05, [4], lpips_c_s4=0.001)]
        self.assertTrue(aa.sanity_checks(rows)["passed"])
        # missing metric where required fails
        rows = [make_row("q01-s0", 0.05, [4], lpips_c_s4=None)]
        self.assertFalse(aa.sanity_checks(rows)["passed"])

    def test_lpips_c_a_failure_and_boundary(self):
        rows = [make_row("q01-s0", 0.50, [], lpips_c_a=0.5)]
        res = aa.sanity_checks(rows)
        self.assertFalse(res["passed"])
        self.assertIn("LPIPS(C, A)", res["failures"][0])
        rows = [make_row("q01-s0", 0.50, [], lpips_c_a=0.001)]
        self.assertTrue(aa.sanity_checks(rows)["passed"])

    def test_multiple_failures_all_listed(self):
        rows = [
            make_row("q01-s0", 0.05, []),                                # check 1
            make_row("q02-s0", 0.50, [4], lpips_c_s4=0.0),               # check 1
            make_row("q03-s0", 0.50, [], lpips_c_a=0.01),                # check 3
        ]
        res = aa.sanity_checks(rows)
        self.assertFalse(res["passed"])
        self.assertEqual(len(res["failures"]), 3)


class TestSpearman(unittest.TestCase):
    def test_perfect(self):
        self.assertAlmostEqual(aa.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(aa.spearman([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)

    def test_ties_use_average_ranks(self):
        # ranks x: [1.5, 1.5, 3, 4]; ranks y: [1, 2, 3, 4]
        # r = 4.5 / sqrt(4.5 * 5.0)
        expected = 4.5 / math.sqrt(4.5 * 5.0)
        self.assertAlmostEqual(aa.spearman([1, 1, 2, 3], [1, 2, 3, 4]),
                               expected)

    def test_none_pairs_dropped(self):
        self.assertAlmostEqual(aa.spearman([1, None, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(aa.spearman([1, float("nan"), 3], [1, 2, 3]), 1.0)

    def test_undefined_cases(self):
        self.assertIsNone(aa.spearman([2, 2, 2], [1, 2, 3]))   # constant x
        self.assertIsNone(aa.spearman([1, 2, 3], [5, 5, 5]))   # constant y
        self.assertIsNone(aa.spearman([1, None], [1, 2]))     # < 2 pairs
        self.assertIsNone(aa.spearman([], []))


class TestBootstrap(unittest.TestCase):
    def _rows(self):
        return [
            make_row("q01-s0", 0.05, [4], cost=0.30, prompt_id="q01", seed=0),
            make_row("q01-s1", 0.08, [4], cost=0.10, prompt_id="q01", seed=1),
            make_row("q02-s0", 0.50, [], cost=0.05, prompt_id="q02", seed=0),
            make_row("q02-s1", 0.60, [], cost=0.02, prompt_id="q02", seed=1),
            make_row("q03-s0", 0.02, [4], cost=0.50, prompt_id="q03", seed=0),
            make_row("q03-s1", 0.90, [], cost=0.01, prompt_id="q03", seed=1),
        ]

    def test_deterministic_and_consistent(self):
        rows = self._rows()
        b1 = aa.bootstrap_ci(rows, n_boot=100, seed=7)
        b2 = aa.bootstrap_ci(rows, n_boot=100, seed=7)
        self.assertEqual(b1, b2)
        self.assertLessEqual(b1["lo"], b1["hi"])
        self.assertEqual(b1["n_clusters"], 3)
        # point equals the direct statistic
        pl = aa.policy_losses([r["score"] for r in rows],
                             [r["cost"] for r in rows],
                             [r["sample_id"] for r in rows])
        self.assertAlmostEqual(
            b1["point"], pl["reversed"]["loss"] - pl["ordinary"]["loss"])

    def test_constant_statistic(self):
        # every score below threshold and every cost equal: any resample
        # skips all its samples under both policies, so the stat is 0
        rows = [make_row(f"q{i}-s{s}", 0.05, [4], cost=0.1,
                         prompt_id=f"q{i}", seed=s)
                for i in range(1, 3) for s in (0, 1)]
        b = aa.bootstrap_ci(rows, n_boot=50, seed=0)
        self.assertEqual(b["point"], 0.0)
        self.assertEqual(b["lo"], 0.0)
        self.assertEqual(b["hi"], 0.0)

    def test_empty_rows_raise(self):
        with self.assertRaises(ValueError):
            aa.bootstrap_ci([])


class TestPerSampleTable(unittest.TestCase):
    def test_flags_match_policy_sets(self):
        rows = [
            make_row("q01-s0", 0.05, [4], cost=0.30, prompt_id="q01"),
            make_row("q02-s0", 0.50, [], cost=0.05, prompt_id="q02"),
            make_row("q03-s0", 0.02, [4], cost=0.50, prompt_id="q03"),
            make_row("q04-s0", 0.90, [], cost=0.01, prompt_id="q04"),
        ]
        table = aa.per_sample_table(rows)
        self.assertEqual([t["sample_id"] for t in table],
                         ["q01-s0", "q02-s0", "q03-s0", "q04-s0"])
        pl = aa.policy_losses([r["score"] for r in rows],
                             [r["cost"] for r in rows],
                             [r["sample_id"] for r in rows])
        ordinary = set(pl["ordinary"]["sample_ids"])
        reversed_ = set(pl["reversed"]["sample_ids"])
        for t in table:
            self.assertEqual(t["ordinary_skip"], t["sample_id"] in ordinary)
            self.assertEqual(t["reversed_skip"], t["sample_id"] in reversed_)
            self.assertEqual(t["below_threshold"],
                             t["score"] is not None and t["score"] < 0.12)


class TestBuildReport(unittest.TestCase):
    def _rows(self):
        return [
            make_row("q01-s0", 0.05, [4], cost=0.30, lpips_c_s4=0.0,
                     prompt_id="q01", seed=0),
            make_row("q01-s1", 0.08, [4], cost=0.10, lpips_c_s4=0.0,
                     prompt_id="q01", seed=1),
            make_row("q02-s0", 0.50, [], cost=0.05, lpips_c_a=0.0,
                     prompt_id="q02", seed=0),
            make_row("q02-s1", 0.60, [], cost=0.02, lpips_c_a=0.0,
                     prompt_id="q02", seed=1),
        ]

    def test_smoke_skips_verdict(self):
        report = aa.build_report(self._rows(), {"experiment": "alloc-turbo8"},
                                 smoke=True, n_boot=20, seed=0)
        self.assertIsNone(report["verdict"])
        self.assertTrue(report["verdict_skipped"])
        self.assertTrue(report["run_valid"])
        self.assertEqual(report["n_samples"], 4)
        self.assertEqual(len(report["per_sample"]), 4)
        self.assertIn("bootstrap_reversed_minus_ordinary", report)
        self.assertIn("spearman_score_vs_cost", report)

    def test_sanity_failure_marks_invalid(self):
        rows = self._rows()
        rows[0]["c_skipped"] = []  # score 0.05 < 0.12 but step 4 not skipped
        report = aa.build_report(rows, {}, smoke=False, n_boot=20, seed=0)
        self.assertFalse(report["run_valid"])
        self.assertEqual(report["verdict"]["verdict"], "INVALID")
        self.assertIn("invalid_because", report["verdict"])

    def test_verdict_present_when_not_smoke(self):
        report = aa.build_report(self._rows(), {}, smoke=False,
                                 n_boot=20, seed=0)
        self.assertFalse(report["verdict_skipped"])
        self.assertIn(report["verdict"]["verdict"],
                      ("PASS", "FAIL", "INCONCLUSIVE"))
        # n = 4 with default k_min = 8: every k is degenerate
        self.assertEqual(report["verdict"]["verdict"], "INCONCLUSIVE")

    def test_render_markdown(self):
        report = aa.build_report(self._rows(), {"experiment": "alloc-turbo8",
                                                "results_dir": "/x"},
                                 smoke=True, n_boot=20, seed=0)
        md = aa.render_report_md(report)
        self.assertIn("# Alloc experiment report", md)
        self.assertIn("Skipped (smoke run).", md)
        self.assertIn("| sample | prompt | seed | score |", md)
        self.assertIn("q01-s0", md)


class TestHelpers(unittest.TestCase):
    def test_median_percentile(self):
        self.assertEqual(aa.median([3, 1, 2]), 2)
        self.assertEqual(aa.median([1, 2, 3, 4]), 2.5)
        self.assertEqual(aa.percentile([0, 10], 50), 5.0)
        self.assertEqual(aa.percentile([5], 90), 5)
        with self.assertRaises(ValueError):
            aa.median([])

    def test_finite_guard(self):
        self.assertTrue(aa._finite(0.1))
        self.assertTrue(aa._finite(3))
        for bad in (None, float("nan"), float("inf"), -float("inf"),
                    True, "0.1"):
            self.assertFalse(aa._finite(bad), bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
