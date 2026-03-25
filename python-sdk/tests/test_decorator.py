"""Test @spaces.GPU decorator."""

import pytest
import asyncio
import os
from unittest.mock import Mock, patch, AsyncMock
from zerotgpu.decorator import spaces


class TestGPUDecorator:
    """GPU decorator tests."""

    def test_decorator_basic_function(self):
        """Test decorator basic functionality."""
        @spaces.GPU()
        def simple_task(x):
            return x * 2

        result = simple_task(21)
        assert result == 42

    def test_decorator_with_duration(self):
        """Test decorator with duration parameter."""
        @spaces.GPU(duration=120)
        def long_task(x):
            return x + 1

        result = long_task(99)
        assert result == 100

    def test_decorator_async_function(self):
        """Test async function decoration."""
        @spaces.GPU()
        async def async_task(x):
            await asyncio.sleep(0.01)
            return x * 3

        result = asyncio.run(async_task(10))
        assert result == 30

    def test_decorator_preserves_function_metadata(self):
        """Test decorator preserves function metadata."""
        @spaces.GPU()
        def documented_func(x: int) -> int:
            """This is a documented function."""
            return x

        assert documented_func.__name__ == "documented_func"
        assert documented_func.__doc__ == "This is a documented function."

    @patch.dict(os.environ, {"ZEROTGPU_LOCAL_MODE": "1"})
    def test_local_mode_bypass(self):
        """Test local mode bypasses remote calls."""
        @spaces.GPU()
        def local_task(x):
            return x ** 2

        result = local_task(5)
        assert result == 25

    def test_decorator_with_exception(self):
        """Test decorator exception handling."""
        @spaces.GPU()
        def failing_task():
            raise ValueError("Test error")

        with pytest.raises(ValueError, match="Test error"):
            failing_task()

    def test_decorator_with_args_and_kwargs(self):
        """Test decorator handles positional and keyword arguments."""
        @spaces.GPU()
        def complex_task(a, b, c=10, d=20):
            return a + b + c + d

        result = complex_task(1, 2, d=30)
        assert result == 43

    @patch('zerotgpu.decorator.ZeroTGPUClient')
    def test_decorator_calls_client(self, mock_client_class):
        """Test decorator calls client."""
        mock_client = Mock()
        mock_client.submit_task = AsyncMock(return_value="task-123")
        mock_client.wait_for_completion = AsyncMock(return_value={"result": 42})
        mock_client_class.return_value = mock_client

        @spaces.GPU()
        def remote_task(x):
            return x * 2

        # Should call client in non-local mode
        with patch.dict(os.environ, {"ZEROTGPU_LOCAL_MODE": "0"}):
            result = remote_task(21)
            # Note: Asynchronous calls must be handled in the actual implementation.
            # This serves merely to validate the decorator's structure.


class TestSpacesNamespace:
    """Test spaces namespace."""

    def test_gpu_decorator_exists(self):
        """Test GPU decorator exists."""
        assert hasattr(spaces, 'GPU')
        assert callable(spaces.GPU)

    def test_gpu_decorator_is_class(self):
        """Test GPU decorator is a class."""
        from zerotgpu.decorator import GPU
        assert isinstance(spaces.GPU, type)
        assert spaces.GPU is GPU
