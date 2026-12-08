import unittest

from sel_correlator.acceptance import (
    build_report,
    generate_high_volume_dataset,
    run_curated,
    benchmark_engine,
)


class CuratedAcceptanceTest(unittest.TestCase):
    def test_all_curated_narratives_meet_expected_compression(self):
        result = run_curated()
        self.assertTrue(result["passed"], result)
        by_case = {case["case"]: case for case in result["cases"]}
        self.assertEqual(by_case["A_power_burst_duplicates_recovery"]["episodes"], 3)
        self.assertEqual(by_case["A_power_burst_duplicates_recovery"]["root_causes"], 1)
        self.assertEqual(by_case["B_power_fault_spans_bmc_reset"]["episodes"], 4)
        self.assertEqual(by_case["B_power_fault_spans_bmc_reset"]["root_causes"], 1)
        self.assertEqual(by_case["C_uptime_wraparound_recovery"]["episodes"], 2)
        self.assertEqual(by_case["C_uptime_wraparound_recovery"]["root_causes"], 1)
        self.assertEqual(by_case["D_multi_node_independent"]["actions"], 34)
        self.assertEqual(by_case["D_multi_node_independent"]["episodes"], 14)
        self.assertEqual(by_case["D_multi_node_independent"]["root_causes"], 8)
        self.assertEqual(by_case["F_recovered_then_recur"]["root_causes"], 2)


class SeededStreamMetricsTest(unittest.TestCase):
    def test_small_seeded_stream_has_no_miss_split_or_false_merge(self):
        dataset = generate_high_volume_dataset(
            root_count=200,
            power_count=140,
            reset_count=20,
            burst_count=8,
            seed=71771,
            duplicate_count=400,
            node_count=8,
        )
        result = benchmark_engine(dataset)
        metrics = result["metrics"]

        self.assertEqual(metrics["gt_roots"], 200)
        self.assertEqual(metrics["gt_power_roots"], 140)
        self.assertEqual(metrics["power_miss_count"], 0)
        self.assertEqual(metrics["split_count"], 0)
        self.assertEqual(metrics["split_rate"], 0.0)
        self.assertEqual(metrics["merge_error_count"], 0)
        self.assertEqual(len(result["engine"].root_causes), 200)
        self.assertEqual(
            len(result["engine"].correlator.episodes),
            200 + 20 + 8,
        )
        self.assertLessEqual(result["latency"]["p99_us"], 10000.0)
        self.assertLessEqual(result["peak_rss_mb"], 512.0)

    def test_full_seeded_report_passes_all_gates(self):
        report = build_report(write_report=False)
        self.assertTrue(report["passed"], report["gates"])
        metrics = report["generated"]["root_metrics"]
        self.assertEqual(metrics["power_miss_count"], 0)
        self.assertEqual(metrics["split_count"], 0)
        self.assertLess(metrics["split_rate"], 0.01)
        self.assertEqual(metrics["merge_error_count"], 0)
        self.assertLessEqual(report["generated"]["latency"]["p99_us"], 10000.0)
        self.assertLessEqual(report["generated"]["peak_rss_mb"], 512.0)


if __name__ == "__main__":
    unittest.main()
