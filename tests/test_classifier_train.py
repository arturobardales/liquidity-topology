"""Tests for where 03_owners_classifier/04_classifier_train.py writes its files.

Inputs: none (a tiny synthetic feature file and pairs table built in a temporary directory).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CODE_DIR = Path(__file__).resolve().parents[1]
SENTINEL = "// shipped export sentinel\n"


def make_code_copy(root):
    """Copy the script and common/ into root and return the script path and the stand-in export.

    The copy keeps the layout, so a script that writes next to its code touches only the copy.
    """
    (root / "03_owners_classifier").mkdir(parents=True)
    (root / "model").mkdir()
    shutil.copy(CODE_DIR / "03_owners_classifier" / "04_classifier_train.py", root / "03_owners_classifier")
    shutil.copytree(CODE_DIR / "common", root / "common",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shipped = root / "model" / "catboost_model.cpp"
    shipped.write_text(SENTINEL)

    return root / "03_owners_classifier" / "04_classifier_train.py", shipped


def write_inputs(data_dir):
    """Write a small train_feats.bin and pairs_features.parquet under data_dir/daily."""
    rng   = np.random.default_rng(0)
    kinds = ["pos", "hard", "easy"] * 40 + ["ofac_same", "ofac_cross"] * 10
    n     = len(kinds)
    y     = np.array([1 if k in ("pos", "ofac_same") else 0 for k in kinds])
    X     = rng.normal(size=(n, 3)).astype(np.float32)
    X[:, 0] += y
    cpp = data_dir / "daily" / "cpp"
    cpp.mkdir(parents=True)

    with open(cpp / "train_feats.bin", "wb") as fh:
        fh.write(np.array([n, 3], np.uint64).tobytes())
        fh.write(X.tobytes())

    own = data_dir / "daily" / "ownermodel"
    own.mkdir(parents=True)
    table = pa.table({"y": y, "kind": kinds, "grp": [f"g{i % 6}" for i in range(n)]})
    pq.write_table(table, own / "pairs_features.parquet")


class TrainOutputTests(unittest.TestCase):
    def test_default_export_goes_under_out_dir_and_leaves_shipped_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            script, shipped = make_code_copy(Path(tmp) / "release")
            data, out       = Path(tmp) / "data", Path(tmp) / "out"
            write_inputs(data)
            env = dict(os.environ, TOPO_DATA_DIR=str(data), TOPO_OUT_DIR=str(out))
            cwd = Path(tmp) / "cwd"
            cwd.mkdir()
            done = subprocess.run([sys.executable, str(script)], env=env, cwd=cwd,
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertFalse((cwd / "catboost_info").exists())
            self.assertTrue((out / "model" / "catboost_model.cpp").exists())
            self.assertEqual(shipped.read_text(), SENTINEL)


class ShebangTests(unittest.TestCase):
    def test_every_script_sourcing_config_sh_uses_bash(self):
        for path in CODE_DIR.rglob("*.sh"):
            # archive/ holds unmaintained code that no step runs.
            if "archive" in path.relative_to(CODE_DIR).parts:
                continue
            if path.name == "config.sh" or "config.sh" not in path.read_text():
                continue
            first = path.read_text().splitlines()[0]
            self.assertIn("bash", first, str(path))


if __name__ == "__main__":
    unittest.main()
