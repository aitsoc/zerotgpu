import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_adapter import BaseModelAdapter
from python_worker import PythonWorker


class TestAdapter(BaseModelAdapter):
    def restore(self, restore_plan):
        return {"adapter": "test", "strategy": restore_plan.get("strategy")}

    def infer(self, function_name, args, kwargs, execution_context):
        return {
            "function_name": function_name,
            "args": args,
            "kwargs": kwargs,
            "execution_context": execution_context,
        }


def create_test_adapter():
    return TestAdapter()


class PythonWorkerRestoreTests(unittest.TestCase):
    def test_worker_refuses_to_use_an_unconfigured_synthetic_adapter(self) -> None:
        old_adapter = os.environ.pop("ZEROTGPU_MODEL_ADAPTER", None)
        try:
            worker = object.__new__(PythonWorker)
            with self.assertRaisesRegex(
                RuntimeError,
                "refusing to run the worker with a synthetic adapter",
            ):
                worker._load_model_adapter()
        finally:
            if old_adapter is not None:
                os.environ["ZEROTGPU_MODEL_ADAPTER"] = old_adapter

    def test_restore_plan_merges_checkpoint_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = os.path.join(tmpdir, "job-1.ckpt")
            manifest_path = os.path.join(tmpdir, "restore-plan.json")

            with open(checkpoint_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "job_id": "job-1",
                        "node_id": "node-1",
                        "elapsed_secs": 12.5,
                        "layer_index": 8,
                        "preemption_level": "safe_point",
                        "is_complete": True,
                        "kv_cache_pages": ["kv:job-1:8"],
                        "activation_ranges": [[8, 9]],
                    },
                    handle,
                )

            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "strategy": "hot_resume",
                        "restore_checkpoint_path": checkpoint_path,
                        "replay_from_layer": 8,
                    },
                    handle,
                )

            old_manifest = os.environ.get("ZEROTGPU_RESTORE_MANIFEST")
            old_adapter = os.environ.get("ZEROTGPU_MODEL_ADAPTER")
            try:
                os.environ["ZEROTGPU_RESTORE_MANIFEST"] = manifest_path
                os.environ["ZEROTGPU_MODEL_ADAPTER"] = (
                    "test_python_worker:create_test_adapter"
                )
                worker = PythonWorker(
                    worker_id=1,
                    slice_id="slice-1",
                    socket_path=os.path.join(tmpdir, "worker.sock"),
                    cuda_visible_devices="0",
                )
            finally:
                if old_manifest is None:
                    os.environ.pop("ZEROTGPU_RESTORE_MANIFEST", None)
                else:
                    os.environ["ZEROTGPU_RESTORE_MANIFEST"] = old_manifest
                if old_adapter is None:
                    os.environ.pop("ZEROTGPU_MODEL_ADAPTER", None)
                else:
                    os.environ["ZEROTGPU_MODEL_ADAPTER"] = old_adapter

            self.assertTrue(worker.restore_plan["checkpoint_payload_loaded"])
            self.assertEqual(worker.restore_plan["checkpoint_elapsed_secs"], 12.5)
            self.assertEqual(worker.restore_plan["recovered_kv_cache_pages"], ["kv:job-1:8"])
            self.assertEqual(worker.restore_plan["activation_ranges"], [[8, 9]])

    def test_custom_model_adapter_receives_execution_context(self) -> None:
        old_adapter = os.environ.get("ZEROTGPU_MODEL_ADAPTER")
        try:
            os.environ["ZEROTGPU_MODEL_ADAPTER"] = (
                "test_python_worker:create_test_adapter"
            )
            worker = PythonWorker(
                worker_id=2,
                slice_id="slice-2",
                socket_path=os.path.join(tempfile.gettempdir(), "worker-test.sock"),
                cuda_visible_devices="0",
            )
            response = worker.process_request(
                {
                    "job_id": "job-adapter",
                    "function_name": "generate_text",
                    "args": ["hello"],
                    "kwargs": {"temperature": 0.1},
                }
            )
        finally:
            if old_adapter is None:
                os.environ.pop("ZEROTGPU_MODEL_ADAPTER", None)
            else:
                os.environ["ZEROTGPU_MODEL_ADAPTER"] = old_adapter

        self.assertEqual(response["status"], "success")
        adapter_result = response["result"]["adapter_result"]
        self.assertEqual(adapter_result["function_name"], "generate_text")
        self.assertEqual(adapter_result["args"], ["hello"])
        self.assertEqual(adapter_result["kwargs"]["temperature"], 0.1)
        self.assertEqual(adapter_result["execution_context"]["job_id"], "job-adapter")
        self.assertEqual(response["result"]["model_state"]["adapter"], "test")


if __name__ == "__main__":
    unittest.main()
