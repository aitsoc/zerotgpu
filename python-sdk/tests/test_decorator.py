"""Test @spaces.GPU decorator."""

import asyncio
import os
from unittest.mock import Mock, patch

import pytest

from zerotgpu.decorator import GPU, spaces


class TestGPUDecorator:
    def test_local_mode_bypass(self):
        with patch.dict(os.environ, {"ZEROTGPU_LOCAL_MODE": "1"}):

            @spaces.GPU()
            def local_task(x):
                return x * 2

            assert local_task(21) == 42

    def test_async_local_mode_bypass(self):
        with patch.dict(os.environ, {"ZEROTGPU_LOCAL_MODE": "1"}):

            @spaces.GPU()
            async def local_task(x):
                return x * 3

            assert asyncio.run(local_task(10)) == 30

    @patch("zerotgpu.decorator.ZeroTGPUClient")
    def test_remote_execution_uses_client(self, mock_client_class):
        mock_client = Mock()
        mock_client.submit_task.return_value = "task-123"
        mock_client.wait_for_completion.return_value = {"result": 42}
        mock_client_class.return_value = mock_client

        with patch.dict(
            os.environ,
            {
                "ZEROTGPU_LOCAL_MODE": "0",
                "ZEROTGPU_USER_ID": "user-1",
                "ZEROTGPU_TIER": "pro",
            },
        ):

            @spaces.GPU(duration=30, size="large")
            def remote_task(x):
                return x * 2

            assert remote_task(21) == 42
            mock_client.submit_task.assert_called_once()
            mock_client.wait_for_completion.assert_called_once_with("task-123")

    def test_preserves_function_metadata(self):
        @spaces.GPU()
        def documented_func(x: int) -> int:
            """This is a documented function."""
            return x

        assert documented_func.__name__ == "documented_func"
        assert documented_func.__doc__ == "This is a documented function."

    def test_invalid_size_raises(self):
        with pytest.raises(ValueError):
            GPU(size="invalid")


class TestSpacesNamespace:
    def test_gpu_decorator_exists(self):
        assert hasattr(spaces, "GPU")
        assert callable(spaces.GPU)

    def test_gpu_decorator_is_class(self):
        assert isinstance(spaces.GPU, type)
        assert spaces.GPU is GPU
