"""Tests for common/config.py path overlay and overwrite protection."""
import importlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


KEYS = ("TOPO_DATA_DIR", "TOPO_OUT_DIR", "TOPO_PAPER_DIR", "TOPO_OVERWRITE")


def load_config(env):
    for key in KEYS:
        os.environ.pop(key, None)
    os.environ.update(env)
    from common import config

    return importlib.reload(config)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(lambda: load_config({}))

    def test_empty_env_var_uses_default(self):
        cfg = load_config({"TOPO_DATA_DIR": "", "TOPO_OUT_DIR": "", "TOPO_PAPER_DIR": ""})
        self.assertEqual(cfg.DATA_DIR, cfg.CODE_DIR.parent / "data")
        self.assertEqual(cfg.OUT_DIR, cfg.DATA_DIR / "daily")
        self.assertEqual(cfg.PAPER_DIR, cfg.CODE_DIR / "paper")

    def test_intermediate_prefers_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            out  = Path(tmp) / "out"

            (data / "daily").mkdir(parents=True)
            out.mkdir()
            (data / "daily" / "both.txt").write_text("data")
            (out / "both.txt").write_text("out")
            (data / "daily" / "only.txt").write_text("data")
            cfg = load_config({"TOPO_DATA_DIR": str(data), "TOPO_OUT_DIR": str(out)})
            self.assertEqual(cfg.intermediate("both.txt"), out / "both.txt")
            self.assertEqual(cfg.intermediate("only.txt"), data / "daily" / "only.txt")
            self.assertEqual(cfg.raw("x/y"), data / "x" / "y")

    def test_output_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out    = Path(tmp) / "out"
            cfg    = load_config({"TOPO_DATA_DIR": tmp, "TOPO_OUT_DIR": str(out)})
            target = cfg.output("sub/a.txt")
            self.assertTrue(target.parent.is_dir())
            target.write_text("x")
            with self.assertRaises(FileExistsError):
                cfg.output("sub/a.txt")
            cfg = load_config({"TOPO_DATA_DIR": tmp, "TOPO_OUT_DIR": str(out),
                               "TOPO_OVERWRITE": "1"})
            self.assertEqual(cfg.output("sub/a.txt"), target)

    def test_exhibit_creates_parents(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg  = load_config({"TOPO_DATA_DIR": tmp, "TOPO_PAPER_DIR": tmp + "/p"})
            path = cfg.exhibit("tables/t.tex")
            self.assertTrue(path.parent.is_dir())


    def test_shell_config_bin_dir_is_cpp_src_bin(self):
        """config.sh points BIN_DIR at the built programs in cpp_src/bin."""
        code = Path(__file__).resolve().parents[1]
        done = subprocess.run(["bash", "-c", f"source {code}/common/config.sh && echo $BIN_DIR"],
                              capture_output=True, text=True, check=True)
        self.assertEqual(Path(done.stdout.strip()), code / "cpp_src" / "bin")


if __name__ == "__main__":
    unittest.main()
