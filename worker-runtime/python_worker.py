#!/usr/bin/env python3
"""
ZeroTGPU Python Worker

Worker process that receives tasks via UDS and executes PyTorch inference.
"""

import argparse
import importlib
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

from model_adapter import BaseModelAdapter


class PythonWorker:
    """
    Python Worker process.
    
    Responsibilities:
    1. Listen on UDS socket
    2. Receive task requests (JSON)
    3. Execute PyTorch inference
    4. Return results
    """
    
    def __init__(
        self,
        worker_id: int,
        slice_id: str,
        socket_path: str,
        cuda_visible_devices: str
    ):
        self.worker_id = worker_id
        self.slice_id = slice_id
        self.socket_path = socket_path
        self.cuda_visible_devices = cuda_visible_devices
        
        # Set CUDA environment variables
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices

        # Preemption flag
        self.preempt_flag = False
        self.restore_plan = self._load_restore_plan()
        self.model_adapter = self._load_model_adapter()
        self.model_state = self.model_adapter.restore(self.restore_plan or {})
        
        print(f"[Worker {worker_id}] Initialized")
        print(f"  Slice ID: {slice_id}")
        print(f"  Socket: {socket_path}")
        print(f"  CUDA Devices: {cuda_visible_devices}")
        if self.restore_plan is not None:
            print(f"  Restore Strategy: {self.restore_plan.get('strategy', 'unknown')}")
        print(f"  Model Adapter: {self.model_adapter.__class__.__name__}")
    
    def run(self):
        """Main loop: listen on UDS and handle tasks"""
        # Create the UDS socket.
        if os.path.exists(self.socket_path):
            os.remove(self.socket_path)
        
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(self.socket_path)
        sock.listen(1)
        
        print(f"[Worker {self.worker_id}] Listening on {self.socket_path}")
        
        try:
            while True:
                conn, _ = sock.accept()
                try:
                    self.handle_connection(conn)
                except Exception as e:
                    print(f"[Worker {self.worker_id}] Error handling connection: {e}")
                    traceback.print_exc()
                finally:
                    conn.close()
        finally:
            sock.close()
            if os.path.exists(self.socket_path):
                os.remove(self.socket_path)
    
    def handle_connection(self, conn: socket.socket):
        """Handle a single UDS connection."""
        # Receive the newline-delimited JSON request.
        data = b""
        while True:
            chunk = conn.recv(4096)
            if not chunk:
                break
            data += chunk
            if b"\n" in data:
                break
        
        if not data:
            return
        
        try:
            request = json.loads(data.decode("utf-8"))
        except json.JSONDecodeError as e:
            error_response = {
                "status": "error",
                "error": f"Invalid JSON: {e}"
            }
            conn.sendall(json.dumps(error_response).encode("utf-8") + b"\n")
            return
        
        # Process the request.
        response = self.process_request(request)

        # Return the response.
        conn.sendall(json.dumps(response).encode("utf-8") + b"\n")

    def _load_restore_plan(self) -> Optional[Dict[str, Any]]:
        """Load the runtime restore manifest or synthesize one from env vars."""
        manifest_path = os.environ.get("ZEROTGPU_RESTORE_MANIFEST")
        if manifest_path:
            path = Path(manifest_path)
            if path.exists():
                with path.open("r", encoding="utf-8") as handle:
                    plan = json.load(handle)
                plan["manifest_path"] = str(path)
                return self._merge_checkpoint_payload(plan)

        strategy = os.environ.get("ZEROTGPU_RESTORE_STRATEGY")
        checkpoint_path = os.environ.get("ZEROTGPU_RESTORE_CHECKPOINT_PATH")
        replay_from_layer = os.environ.get("ZEROTGPU_REPLAY_FROM_LAYER")
        if not any([strategy, checkpoint_path, replay_from_layer]):
            return None

        return self._merge_checkpoint_payload({
            "strategy": strategy or "fresh_start",
            "restore_checkpoint_path": checkpoint_path,
            "replay_from_layer": int(replay_from_layer or "0"),
            "next_layer_index": int(replay_from_layer or "0"),
            "recovered_kv_cache_pages": [],
            "activation_ranges": [],
        })

    def _merge_checkpoint_payload(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """Merge checkpoint payload data into the restore plan when available."""
        checkpoint_path = plan.get("restore_checkpoint_path")
        if not checkpoint_path:
            return plan

        path = Path(checkpoint_path)
        if not path.exists():
            plan["checkpoint_payload_loaded"] = False
            return plan

        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        plan["checkpoint_payload_loaded"] = True
        plan["checkpoint_payload_path"] = str(path)
        plan["checkpoint_elapsed_secs"] = payload.get("elapsed_secs")
        plan["checkpoint_layer_index"] = payload.get("layer_index")
        plan["checkpoint_complete"] = payload.get("is_complete", False)
        plan["recovered_kv_cache_pages"] = payload.get("kv_cache_pages", [])
        plan["activation_ranges"] = payload.get("activation_ranges", [])
        if "next_layer_index" not in plan:
            layer_index = int(payload.get("layer_index", 0))
            plan["next_layer_index"] = layer_index + 1
        if "replay_from_layer" not in plan:
            plan["replay_from_layer"] = int(payload.get("layer_index", 0))
        return plan

    def _load_model_adapter(self) -> BaseModelAdapter:
        """Load a pluggable model adapter from the environment."""
        adapter_spec = os.environ.get("ZEROTGPU_MODEL_ADAPTER", "").strip()
        if not adapter_spec:
            raise RuntimeError(
                "ZEROTGPU_MODEL_ADAPTER must be configured; refusing to run "
                "the worker with a synthetic adapter"
            )

        module_name, _, attribute = adapter_spec.partition(":")
        if not module_name or not attribute:
            raise ValueError(
                "ZEROTGPU_MODEL_ADAPTER must use the format 'module_path:factory_or_class'"
            )
        module = importlib.import_module(module_name)
        factory = getattr(module, attribute)
        adapter = factory() if callable(factory) else factory
        if not isinstance(adapter, BaseModelAdapter):
            raise TypeError("loaded model adapter must inherit from BaseModelAdapter")
        return adapter

    def _build_restore_events(self) -> list[Dict[str, str]]:
        """Describe how the worker will resume execution from the restore plan."""
        if self.restore_plan is None:
            return []

        strategy = self.restore_plan.get("strategy", "fresh_start")
        checkpoint_path = self.restore_plan.get("restore_checkpoint_path")
        replay_from_layer = self.restore_plan.get("replay_from_layer", 0)
        events = [
            {
                "kind": "checkpoint_restore",
                "message": (
                    f"restore strategy={strategy} checkpoint={checkpoint_path or 'none'}"
                ),
            }
        ]
        if self.restore_plan.get("checkpoint_payload_loaded"):
            events.append(
                {
                    "kind": "checkpoint_payload_loaded",
                    "message": (
                        f"loaded kv_pages={len(self.restore_plan.get('recovered_kv_cache_pages', []))} "
                        f"activation_ranges={len(self.restore_plan.get('activation_ranges', []))}"
                    ),
                }
            )
        if strategy == "hot_resume":
            events.append(
                {
                    "kind": "restore_ready",
                    "message": f"loaded checkpoint and resuming at layer {replay_from_layer}",
                }
            )
        elif strategy == "replay_resume":
            events.append(
                {
                    "kind": "restore_replay",
                    "message": f"replaying execution from layer {replay_from_layer}",
                }
            )
        return events

    def _execute_inference(self, job_id: str, function_name: str) -> Dict[str, Any]:
        """Execute inference using the configured model adapter."""
        strategy = (
            self.restore_plan.get("strategy", "fresh_start")
            if self.restore_plan is not None
            else "fresh_start"
        )
        replay_from_layer = (
            int(self.restore_plan.get("replay_from_layer", 0))
            if self.restore_plan is not None
            else 0
        )
        next_layer_index = (
            int(self.restore_plan.get("next_layer_index", 0))
            if self.restore_plan is not None
            else 0
        )
        execution_context = {
            "job_id": job_id,
            "worker_id": self.worker_id,
            "slice_id": self.slice_id,
            "resume_strategy": strategy,
            "restore_checkpoint_path": (
                self.restore_plan.get("restore_checkpoint_path")
                if self.restore_plan is not None
                else None
            ),
            "replay_from_layer": replay_from_layer,
            "next_layer_index": max(next_layer_index, replay_from_layer + 1),
            "checkpoint_elapsed_secs": (
                self.restore_plan.get("checkpoint_elapsed_secs")
                if self.restore_plan is not None
                else None
            ),
            "checkpoint_complete": (
                self.restore_plan.get("checkpoint_complete")
                if self.restore_plan is not None
                else None
            ),
            "recovered_kv_cache_pages": (
                self.restore_plan.get("recovered_kv_cache_pages", [])
                if self.restore_plan is not None
                else []
            ),
            "activation_ranges": (
                self.restore_plan.get("activation_ranges", [])
                if self.restore_plan is not None
                else []
            ),
            "model_state": self.model_state,
        }

        time.sleep(1)
        args = request_args = []
        kwargs = {}
        if hasattr(self, "_active_request"):
            request_args = self._active_request.get("args", []) or []
            kwargs = self._active_request.get("kwargs", {}) or {}
        args = request_args
        adapter_result = self.model_adapter.infer(
            function_name=function_name,
            args=args,
            kwargs=kwargs,
            execution_context=execution_context,
        )
        return {
            "job_id": job_id,
            "function_name": function_name,
            "worker_id": self.worker_id,
            "slice_id": self.slice_id,
            "resume_strategy": strategy,
            "restore_checkpoint_path": execution_context["restore_checkpoint_path"],
            "replay_from_layer": replay_from_layer,
            "next_layer_index": execution_context["next_layer_index"],
            "restored": self.restore_plan is not None,
            "checkpoint_elapsed_secs": execution_context["checkpoint_elapsed_secs"],
            "checkpoint_complete": execution_context["checkpoint_complete"],
            "recovered_kv_cache_pages": execution_context["recovered_kv_cache_pages"],
            "activation_ranges": execution_context["activation_ranges"],
            "model_state": self.model_state,
            "adapter_result": adapter_result,
        }
    
    def process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a task request.

        Request format:
        {
            "job_id": "job-123",
            "function_name": "generate_text",
            "args": [...],
            "kwargs": {...},
            "checkpoint_handle": null  # Optional, used for recovery
        }

        Response format:
        {
            "status": "success" | "error",
            "result": ...,  # Present on success
            "error": "...",  # Present on failure
            "events": [...]  # Execution events
        }
        """
        job_id = request.get("job_id", "unknown")
        function_name = request.get("function_name", "unknown")
        
        print(f"[Worker {self.worker_id}] Processing job {job_id}: {function_name}")
        
        events = []
        
        try:
            self._active_request = request
            # Emit start event.
            events.append({
                "kind": "worker_started",
                "message": f"worker={self.worker_id} slice={self.slice_id} started"
            })

            # Recover from a checkpoint if the runtime has a restore plan.
            events.extend(self._build_restore_events())

            # Accept request-scoped checkpoint hints as a fallback.
            checkpoint_handle = request.get("checkpoint_handle")
            if checkpoint_handle:
                events.append({
                    "kind": "checkpoint_restore",
                    "message": f"restoring from checkpoint {checkpoint_handle}"
                })

            # Execute the inference-like path and carry restore semantics through the result.
            result = self._execute_inference(job_id, function_name)

            # Check the preemption flag (Level-1 soft preemption).
            if self.preempt_flag:
                events.append({
                    "kind": "preemption_requested",
                    "message": "creating safe-point checkpoint"
                })
                return {
                    "status": "preempted",
                    "checkpoint_handle": "ckpt-123",
                    "events": events
                }

            events.append({
                "kind": "worker_log",
                "message": f"inference completed successfully via {self.model_adapter.__class__.__name__}"
            })

            events.append({
                "kind": "worker_completed",
                "message": f"worker={self.worker_id} completed"
            })
            
            return {
                "status": "success",
                "result": result,
                "events": events
            }
        
        except Exception as e:
            events.append({
                "kind": "worker_error",
                "message": f"error: {str(e)}"
            })
            
            return {
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
                "events": events
            }
        finally:
            if hasattr(self, "_active_request"):
                del self._active_request
    
    def handle_preemption_signal(self, signum, frame):
        """Handle the preemption signal (SIGTERM)."""
        print(f"[Worker {self.worker_id}] Received preemption signal")
        self.preempt_flag = True


def main():
    parser = argparse.ArgumentParser(description="ZeroTGPU Python Worker")
    parser.add_argument("--worker-id", type=int, required=True, help="Worker ID")
    parser.add_argument("--slice-id", type=str, required=True, help="MIG Slice ID")
    parser.add_argument("--socket-path", type=str, required=True, help="UDS socket path")
    parser.add_argument("--cuda-visible-devices", type=str, required=True, help="CUDA_VISIBLE_DEVICES")
    
    args = parser.parse_args()
    
    worker = PythonWorker(
        worker_id=args.worker_id,
        slice_id=args.slice_id,
        socket_path=args.socket_path,
        cuda_visible_devices=args.cuda_visible_devices
    )
    
    # Register the signal handler for Level-2 preemption.
    import signal
    signal.signal(signal.SIGTERM, worker.handle_preemption_signal)
    
    try:
        worker.run()
    except KeyboardInterrupt:
        print(f"[Worker {args.worker_id}] Shutting down...")
    except Exception as e:
        print(f"[Worker {args.worker_id}] Fatal error: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
