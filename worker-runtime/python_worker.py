#!/usr/bin/env python3
"""
ZeroTGPU Python Worker

Worker process that receives tasks via UDS and executes PyTorch inference.
"""

import argparse
import json
import os
import socket
import sys
import traceback
from pathlib import Path
from typing import Any, Dict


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
        
        print(f"[Worker {worker_id}] Initialized")
        print(f"  Slice ID: {slice_id}")
        print(f"  Socket: {socket_path}")
        print(f"  CUDA Devices: {cuda_visible_devices}")
    
    def run(self):
        """Main loop: listen on UDS and handle tasks"""
        # 创建 UDS socket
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
        """处理单个连接"""
        # 接收请求（JSON）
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
        
        # 处理请求
        response = self.process_request(request)
        
        # 发送响应
        conn.sendall(json.dumps(response).encode("utf-8") + b"\n")
    
    def process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理任务请求。
        
        请求格式：
        {
            "job_id": "job-123",
            "function_name": "generate_text",
            "args": [...],
            "kwargs": {...},
            "checkpoint_handle": null  # 可选，用于恢复
        }
        
        响应格式：
        {
            "status": "success" | "error",
            "result": ...,  # 成功时
            "error": "...",  # 失败时
            "events": [...]  # 执行事件
        }
        """
        job_id = request.get("job_id", "unknown")
        function_name = request.get("function_name", "unknown")
        
        print(f"[Worker {self.worker_id}] Processing job {job_id}: {function_name}")
        
        events = []
        
        try:
            # 发送开始事件
            events.append({
                "kind": "worker_started",
                "message": f"worker={self.worker_id} slice={self.slice_id} started"
            })
            
            # 检查是否需要恢复 checkpoint
            checkpoint_handle = request.get("checkpoint_handle")
            if checkpoint_handle:
                events.append({
                    "kind": "checkpoint_restore",
                    "message": f"restoring from checkpoint {checkpoint_handle}"
                })
                # 实际实现需要加载 checkpoint
            
            # 执行任务（占位实现）
            # 实际实现需要：
            # 1. 反序列化函数和参数
            # 2. 加载 PyTorch 模型
            # 3. 执行推理
            # 4. 序列化结果
            
            import time
            time.sleep(1)  # 模拟推理
            
            # 检查抢占标志（Level-1 soft preemption）
            if self.preempt_flag:
                events.append({
                    "kind": "preemption_requested",
                    "message": "creating safe-point checkpoint"
                })
                # 实际实现需要创建 checkpoint
                return {
                    "status": "preempted",
                    "checkpoint_handle": "ckpt-123",
                    "events": events
                }
            
            result = f"Result for {function_name} (job {job_id})"
            
            events.append({
                "kind": "worker_log",
                "message": f"inference completed successfully"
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
    
    def handle_preemption_signal(self, signum, frame):
        """处理抢占信号（SIGTERM）"""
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
    
    # 注册信号处理器（Level-2 preemption）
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
