import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    nn = None

from torch_adapter import TorchModelAdapter


if nn is not None:
    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 1)

        def forward(self, x):
            return self.linear(x)


@unittest.skipIf(torch is None, "torch is not installed")
class TorchAdapterTests(unittest.TestCase):
    def test_restore_and_infer_with_state_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = os.path.join(tmpdir, "tiny.pt")
            model = TinyModel()
            torch.save(model.state_dict(), checkpoint_path)

            old_class = os.environ.get("ZEROTGPU_TORCH_MODEL_CLASS")
            old_path = os.environ.get("ZEROTGPU_TORCH_STATE_DICT_PATH")
            old_device = os.environ.get("ZEROTGPU_TORCH_DEVICE")
            try:
                os.environ["ZEROTGPU_TORCH_MODEL_CLASS"] = (
                    "test_torch_adapter:TinyModel"
                )
                os.environ["ZEROTGPU_TORCH_STATE_DICT_PATH"] = checkpoint_path
                os.environ["ZEROTGPU_TORCH_DEVICE"] = "cpu"

                adapter = TorchModelAdapter()
                restored = adapter.restore({"strategy": "hot_resume"})
                result = adapter.infer(
                    function_name="forward",
                    args=[[1.0, 2.0]],
                    kwargs={},
                    execution_context={"job_id": "job-torch"},
                )
            finally:
                self._restore_env("ZEROTGPU_TORCH_MODEL_CLASS", old_class)
                self._restore_env("ZEROTGPU_TORCH_STATE_DICT_PATH", old_path)
                self._restore_env("ZEROTGPU_TORCH_DEVICE", old_device)

        self.assertTrue(restored["restored"])
        self.assertEqual(restored["backend"], "torch")
        self.assertEqual(result["backend"], "torch")
        self.assertEqual(result["function_name"], "forward")
        self.assertEqual(len(result["output"]), 1)
        self.assertEqual(result["execution_context"]["job_id"], "job-torch")

    @staticmethod
    def _restore_env(name: str, value: str | None) -> None:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


if __name__ == "__main__":
    unittest.main()
