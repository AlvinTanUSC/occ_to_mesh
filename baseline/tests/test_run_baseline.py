"""CLI regressions: parallel extraction, empty fields, resume, and failed jobs."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dataset.moments import box_legendre_moments


class BaselineRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        self.out = Path(self.tmp.name) / "out"
        (self.data / "shapes").mkdir(parents=True)
        (self.data / "splits.json").write_text(json.dumps({"test": ["box", "empty"]}))
        axis = -1 + (np.arange(8) + 0.5) * 2 / 8
        box = np.all(np.abs(np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1)) < 0.5, -1)
        np.savez(self.data / "shapes/box.npz", moments=box_legendre_moments([-0.5] * 3, [0.5] * 3, 8),
                 occ_exact_8=box.astype(float))
        self.write_empty()

    def write_empty(self):
        np.savez(self.data / "shapes/empty.npz", moments=np.zeros((9, 9, 9)), occ_exact_8=np.zeros((8, 8, 8)))

    def run_cli(self, *extra, code=0):
        result = subprocess.run(
            [sys.executable, str(ROOT / "baseline/scripts/run_baseline.py"), "--data", str(self.data),
             "--out", str(self.out), "--orders", "8", "--res", "8", "--factor", "2",
             "--res_field", "16", *extra],
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result

    def test_parallel_variants_empty_fields_and_resume(self):
        self.run_cli("--workers", "2")
        names = {"mc_exact_R8", "mc_exact_R8_up2", "mc_moment_N8_R8",
                 "mc_moment_N8_R8_up2", "mc_field_N8_16"}
        self.assertEqual({p.name for p in self.out.iterdir()}, names)
        before = {}
        for name in names:
            directory = self.out / name
            meta = json.loads((directory / "meta.json").read_text())
            self.assertEqual(meta["counts"], {"requested": 2, "ok": 2, "empty": 1, "error": 0})
            self.assertEqual(set(meta["time_s"]), {"box", "empty"})
            for sid in ("box", "empty"):
                mesh = directory / f"{sid}.ply"
                self.assertTrue(mesh.is_file())
                record = json.loads((directory / "records" / f"{sid}.json").read_text())
                self.assertEqual(record["status"], "ok")
                self.assertEqual(record["empty"], sid == "empty")
                before[mesh] = mesh.stat().st_mtime_ns
        result = self.run_cli()
        self.assertEqual(result.stdout.count("2 reused, 0 to compute"), 5)
        self.assertTrue(all(p.stat().st_mtime_ns == stamp for p, stamp in before.items()))

        source = self.data / "shapes/box.npz"
        stat = source.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
        result = self.run_cli("--methods", "mc_moment_N8_R8")
        self.assertIn("1 reused, 1 to compute", result.stdout)

    def test_unknown_method_fails_before_writing_outputs(self):
        result = self.run_cli("--methods", "typo", code=2)
        self.assertIn("unknown methods", result.stderr)
        self.assertFalse(self.out.exists())

    def test_unavailable_order_fails_before_writing_outputs(self):
        result = self.run_cli("--orders", "9", code=2)
        self.assertIn("exceeds stored moment order 8", result.stderr)
        self.assertFalse(self.out.exists())

    def test_missing_shape_is_recorded_and_retried(self):
        (self.data / "shapes/empty.npz").unlink()
        self.run_cli("--methods", "mc_moment_N8_R8", code=1)
        directory = self.out / "mc_moment_N8_R8"
        record = json.loads((directory / "records/empty.json").read_text())
        self.assertEqual(record["status"], "error")
        self.assertIn("FileNotFoundError", record["reason"])
        self.write_empty()
        result = self.run_cli("--methods", "mc_moment_N8_R8")
        self.assertIn("1 reused, 1 to compute", result.stdout)
        meta = json.loads((directory / "meta.json").read_text())
        self.assertEqual(meta["counts"], {"requested": 2, "ok": 2, "empty": 1, "error": 0})

        (self.data / "shapes/empty.npz").unlink()
        self.run_cli("--methods", "mc_moment_N8_R8", code=1)
        self.assertFalse((directory / "empty.ply").exists())
        self.assertTrue((directory / "empty.stale.ply").is_file())


if __name__ == "__main__":
    unittest.main()
