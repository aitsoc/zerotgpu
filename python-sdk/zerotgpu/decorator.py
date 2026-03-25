"""
@spaces.GPU Decorator Implementation

HuggingFace Spaces compatible GPU task decorator.
"""

import functools
import os
import time
from typing import Callable, Optional, Any
import requests
import jwt


class GPU:
    """
    GPU task decorator, automatically schedules functions to execute on ZeroTGPU cluster.
    
    Usage:
        @spaces.GPU(duration=30, size="large")
        def generate_image(prompt: str):
            # Code using PyTorch/CUDA
            model = load_model().to('cuda')
            return model(prompt)
    
    Parameters:
        duration: Estimated execution time (seconds), used for scheduling optimization
        size: GPU size, "large" (3g.71gb) or "xlarge" (7g.141gb)
    """
    
    def __init__(self, duration: float = 30.0, size: str = "large"):
        """
        Initialize GPU decorator.
        
        Args:
            duration: Estimated execution time (seconds), default 30 seconds
            size: GPU size, "large" or "xlarge", default "large"
        """
        if size not in ["large", "xlarge"]:
            raise ValueError(f"Invalid GPU size: {size}. Must be 'large' or 'xlarge'")
        
        if duration <= 0:
            raise ValueError(f"Duration must be positive, got {duration}")
        
        self.duration = duration
        self.size = size
        self.gateway_url = os.getenv("ZEROTGPU_GATEWAY_URL", "http://127.0.0.1:8080")
        self.token = os.getenv("ZEROTGPU_TOKEN")
        
    def __call__(self, func: Callable) -> Callable:
        """
        Decorator call, wraps original function.
        
        Args:
            func: Function to decorate
            
        Returns:
            Wrapped function
        """
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # If in local development environment, execute directly (no scheduling)
            if os.getenv("ZEROTGPU_LOCAL_MODE") == "1":
                return func(*args, **kwargs)
            
            # Submit task to scheduler
            job_id = self._submit_task(func, args, kwargs)
            
            # Wait for task completion and get result
            result = self._wait_for_result(job_id)
            
            return result
        
        return wrapper
    
    def _submit_task(self, func: Callable, args: tuple, kwargs: dict) -> str:
        """
        Submit task to ZeroTGPU scheduler.
        
        Args:
            func: Function to execute
            args: Positional arguments
            kwargs: Keyword arguments
            
        Returns:
            job_id: Task ID
        """
        # Parse JWT token to get user information
        user_id, tier = self._parse_token()
        
        # Serialize function and arguments (simplified version, production needs cloudpickle)
        payload = {
            "user_id": user_id,
            "space_id": os.getenv("ZEROTGPU_SPACE_ID", "default-space"),
            "tier": tier,
            "gpu_size": self.size,
            "duration_hint_secs": self.duration,
            "function_name": func.__name__,
            "args": str(args),  # Simplified version; in a real-world scenario, serialization would be required.
            "kwargs": str(kwargs),
        }
        
        headers = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        
        response = requests.post(
            f"{self.gateway_url}/predict",
            json=payload,
            headers=headers,
            timeout=10
        )
        
        if response.status_code == 429:
            raise RuntimeError(f"Task rejected: {response.json().get('reason', 'Too many requests')}")
        
        response.raise_for_status()
        data = response.json()
        
        return data["job_id"]
    
    def _wait_for_result(self, job_id: str, timeout: float = 300.0) -> Any:
        """
        Wait for task completion and get result.
        
        Args:
            job_id: Task ID
            timeout: Timeout (seconds)
            
        Returns:
            Task execution result
        """
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            response = requests.get(
                f"{self.gateway_url}/tasks/{job_id}",
                timeout=5
            )
            response.raise_for_status()
            data = response.json()
            
            status = data.get("status")
            
            if status == "completed":
                # Get task result
                result_response = requests.get(
                    f"{self.gateway_url}/results/{job_id}",
                    timeout=5
                )
                result_response.raise_for_status()
                return result_response.json()["result"]
            
            elif status == "failed":
                error_msg = data.get("error", "Unknown error")
                raise RuntimeError(f"Task failed: {error_msg}")
            
            # Wait and retry after some time
            time.sleep(0.5)
        
        raise TimeoutError(f"Task {job_id} did not complete within {timeout} seconds")
    
    def _parse_token(self) -> tuple[str, str]:
        """
        Parse JWT token to get user information.
        
        Returns:
            (user_id, tier): User ID and tier
        """
        if not self.token:
            # Local development mode, use default values
            return "local-user", "pro"
        
        try:
            # Decode JWT (don't verify signature, production should verify)
            payload = jwt.decode(self.token, options={"verify_signature": False})
            user_id = payload.get("user_id", "unknown-user")
            tier = payload.get("tier", "free")
            return user_id, tier
        except Exception as e:
            raise ValueError(f"Invalid JWT token: {e}")


# HuggingFace Spaces compatible namespace
class spaces:
    """HuggingFace Spaces compatible namespace"""
    GPU = GPU
