"""Small, deterministic checks for paired inputs and analysis; no Rust required."""
from pathlib import Path
import struct
import tempfile
import unittest

from cache_lab import Experiment, generate_dataset, generate_trace, paired_comparison


class InputsTest(unittest.TestCase):
    def test_dataset_and_trace_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = generate_dataset(directory / "data", records=1000, value_bytes=17)
            raw = Path(data["path"]).read_bytes()
            self.assertEqual(struct.unpack(">8sQQ", raw[:24]), (b"BFDATA01", 1000, 17))
            self.assertEqual(len(raw), 24 + 1000 * 25)
            key = struct.pack(">Q", 789)
            self.assertEqual(raw[24 + 789 * 25:24 + 790 * 25], key + (key * 3)[:17])
            args = dict(records=1000, operations=2000, workload="scattered_hot", seed=7)
            first = generate_trace(directory / "a", **args)
            second = generate_trace(directory / "b", **args)
            self.assertEqual(first["sha256"], second["sha256"])
            ids = [x[0] for x in struct.iter_unpack(">Q", (directory / "a").read_bytes())]
            self.assertEqual(len(ids), 2000)
            self.assertTrue(all(0 <= key < 1000 for key in ids))
            self.assertLess(len(set(ids)), 400)

    def test_invalid_config(self):
        for config in [Experiment(cache_kib=(96,)), Experiment(trials=0),
                       Experiment(workloads=("unknown",)), Experiment(promotion_percent=101)]:
            with self.assertRaises(ValueError):
                config.validate()

    def test_paired_analysis_rejects_different_inputs(self):
        import pandas as pd
        rows = [dict(workload="uniform", cache_kib=64, trial=0, backend="std",
                     dataset_sha256="dataset", trace_sha256="trace", mode=mode,
                     throughput_ops_s=value) for mode, value in [("mini", 200), ("full", 100)]]
        result = paired_comparison(pd.DataFrame(rows))
        self.assertEqual(result.mini_over_full.iloc[0], 2)
        rows[1]["trace_sha256"] = "different-trace"
        with self.assertRaises(ValueError):
            paired_comparison(pd.DataFrame(rows))


if __name__ == "__main__":
    unittest.main()
