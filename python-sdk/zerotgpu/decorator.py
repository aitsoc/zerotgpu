"""
@spaces.GPU decorator implementation.
"""

import asyncio
import functools
import os
from typing import Any, Callable

import jwt

from .client import ZeroTGPUClient


class GPU:
    """Schedule a function on ZeroTGPU."""

    def __init__(self, duration: float = 30.0, size: str = "large"):
        if size not in ["large", "xlarge"]:
            raise ValueError(f"Invalid GPU size: {size}. Must be 'large' or 'xlarge'")
        if duration <= 0:
            raise ValueError(f"Duration must be positive, got {duration}")

        self.duration = duration
        self.size = size
        self.gateway_url = os.getenv("ZEROTGPU_GATEWAY_URL", "http://127.0.0.1:8080")
        self.token = os.getenv("ZEROTGPU_TOKEN")

    def __call__(self, func: Callable) -> Callable:
        if asyncio.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                if os.getenv("ZEROTGPU_LOCAL_MODE") == "1":
                    return await func(*args, **kwargs)
                return await asyncio.to_thread(self._execute_remote, func, args, kwargs)

            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if os.getenv("ZEROTGPU_LOCAL_MODE") == "1":
                return func(*args, **kwargs)
            return self._execute_remote(func, args, kwargs)

        return wrapper

    def _execute_remote(self, func: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        user_id, tier = self._resolve_identity()
        client = ZeroTGPUClient(gateway_url=self.gateway_url, token=self.token)
        job_id = client.submit_task(
            user_id=user_id,
            space_id=os.getenv("ZEROTGPU_SPACE_ID", "default-space"),
            tier=tier,
            gpu_size=self.size,
            duration_hint=self.duration,
            function_name=func.__name__,
            args=list(args),
            kwargs=kwargs,
        )
        result = client.wait_for_completion(job_id)
        return result["result"]

    def _resolve_identity(self) -> tuple[str, str]:
        env_user = os.getenv("ZEROTGPU_USER_ID")
        env_tier = os.getenv("ZEROTGPU_TIER")
        if env_user and env_tier:
            return env_user, env_tier
        if not self.token:
            return "local-user", env_tier or "free"

        secret = os.getenv("ZEROTGPU_JWT_SECRET")
        if secret:
            try:
                payload = jwt.decode(
                    self.token,
                    secret,
                    algorithms=["HS256"],
                    options={"require": []},
                )
                return payload.get("user_id", env_user or "unknown-user"), payload.get(
                    "tier", env_tier or "free"
                )
            except Exception as exc:
                raise ValueError(f"Invalid JWT token: {exc}") from exc

        return env_user or "token-user", env_tier or "free"


class spaces:
    """HuggingFace Spaces compatible namespace."""

    GPU = GPU
