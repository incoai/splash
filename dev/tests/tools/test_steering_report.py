"""Paired timings must not become an average of unpaired hot and cold runs."""

import unittest

from dev.benchmarks import steering_report


class SteeringReportTests(unittest.TestCase):
    def samples(self):
        for pair in range(2):
            for i, arm in enumerate(("seq", "batch")):
                yield dict(
                    width=2048,
                    dtype="bf16",
                    rows=16,
                    n=2,
                    mix="add",
                    block=0,
                    pair=pair,
                    pos=(i + pair) % 2,
                    arm=arm,
                    stacks=36,
                    dispatches=(72, 36)[i],
                    gpu_us=((10, 5), (100, 120))[pair][i],
                    wall_us=100 + i,
                    thermal=pair,
                )

    def test_paired_percentage_not_ratio_of_medians(self):
        (result,) = steering_report.summarize(self.samples(), blocks=1, pairs=2)
        self.assertAlmostEqual(result["gpu_saving_pct"], 15)
        self.assertAlmostEqual(result["wall_saving_pct"], -1)
        self.assertEqual(result["thermal_max"], 1)

    def test_bad_pair_is_not_silently_discarded(self):
        rows = list(self.samples())
        for bad in (rows[:-1], rows + rows, [], rows[:2]):
            with self.assertRaises(ValueError):
                list(steering_report.summarize(bad, blocks=1, pairs=2))
        for field, value in (
            ("pos", 1),
            ("arm", "batch"),
            ("dispatches", 36),
            ("gpu_us", 0),
            ("gpu_us", "NaN"),
            ("wall_us", "inf"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = [dict(rows[0], **{field: value}), *rows[1:]]
                list(steering_report.summarize(bad, blocks=1, pairs=2))
