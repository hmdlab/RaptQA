import tempfile
import unittest

from selex_rbm.training import ArtifactManager


class ArtifactManagerTestCase(unittest.TestCase):
    def test_subdir_and_path_creation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = ArtifactManager.from_path(f"{tmpdir}/Result_run")
            subdir = mgr.subdir("pretrain", "E")
            self.assertTrue(subdir.is_dir())
            self.assertEqual(subdir, mgr.base_dir / "pretrain" / "E")

            file_path = mgr.path("outputs", "metrics.json")
            self.assertEqual(file_path, mgr.base_dir / "outputs" / "metrics.json")

    def test_ensure_creates_parents(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = ArtifactManager.from_path(f"{tmpdir}/Result_run2")
            target = mgr.path("debug", "snapshot.txt")
            ensured = mgr.ensure(target)
            self.assertEqual(ensured, target)
            self.assertTrue((mgr.base_dir / "debug").exists())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
