import unittest
from unittest import mock

from selex_rbm.utils import normalise_device


class NormaliseDeviceTest(unittest.TestCase):
    def test_cpu_device_remains_unchanged(self) -> None:
        resolved, remapped = normalise_device("cpu")
        self.assertEqual(resolved, "cpu")
        self.assertIsNone(remapped)

    @mock.patch("selex_rbm.utils.torch.cuda.device_count", return_value=1)
    @mock.patch("selex_rbm.utils.torch.cuda.is_available", return_value=True)
    def test_out_of_range_cuda_index_is_clamped(self, mock_available, mock_count) -> None:
        resolved, remapped = normalise_device("cuda:5")
        self.assertEqual(resolved, "cuda:0")
        self.assertEqual(remapped, "cuda:5")

    @mock.patch("selex_rbm.utils.torch.cuda.device_count", return_value=2)
    @mock.patch("selex_rbm.utils.torch.cuda.is_available", return_value=True)
    def test_valid_cuda_index_remains(self, mock_available, mock_count) -> None:
        resolved, remapped = normalise_device("cuda:1")
        self.assertEqual(resolved, "cuda:1")
        self.assertIsNone(remapped)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
