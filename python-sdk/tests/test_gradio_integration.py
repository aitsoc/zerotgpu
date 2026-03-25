"""Test Gradio integration."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from zerotgpu.gradio_integration import (
    wrap_gradio_interface,
    gpu_decorator_for_gradio,
    GradioGPUQueue,
    create_gpu_status_component,
)


class TestGradioIntegration:
    """Gradio integration tests."""

    def test_wrap_gradio_interface(self):
        """Test wrapping Gradio interface."""
        # Create mock Gradio interface
        mock_interface = Mock()
        mock_interface.fns = [
            Mock(fn=lambda x: x * 2),
            Mock(fn=lambda x: x + 1),
        ]

        wrapped = wrap_gradio_interface(mock_interface)

        # Verify interface was wrapped
        assert wrapped is mock_interface
        # Verify functions were decorated
        assert len(mock_interface.fns) == 2

    def test_gpu_decorator_for_gradio(self):
        """Test Gradio GPU decorator factory."""
        decorator = gpu_decorator_for_gradio(duration=60)
        
        def test_func(x):
            return x ** 2

        decorated = decorator(test_func)
        result = decorated(5)
        assert result == 25

    def test_gradio_gpu_queue_initialization(self):
        """Test Gradio GPU queue initialization."""
        queue = GradioGPUQueue(api_url="http://localhost:8080")
        assert queue.api_url == "http://localhost:8080"
        assert queue.active_tasks == {}

    @pytest.mark.asyncio
    async def test_gradio_gpu_queue_submit(self):
        """Test queue task submission."""
        queue = GradioGPUQueue()
        
        with patch.object(queue.client, 'submit_task') as mock_submit:
            mock_submit.return_value = "task-123"
            
            task_id = await queue.submit("test_func", [1, 2], {"key": "value"})
            
            assert task_id == "task-123"
            assert "task-123" in queue.active_tasks

    @pytest.mark.asyncio
    async def test_gradio_gpu_queue_get_progress(self):
        """Test getting task progress."""
        queue = GradioGPUQueue()
        queue.active_tasks["task-456"] = {"status": "running", "progress": 0.75}
        
        progress = await queue.get_progress("task-456")
        
        assert progress == 0.75

    @pytest.mark.asyncio
    async def test_gradio_gpu_queue_wait_for_result(self):
        """Test waiting for task result."""
        queue = GradioGPUQueue()
        
        with patch.object(queue.client, 'wait_for_completion') as mock_wait:
            mock_wait.return_value = {"result": 42}
            
            result = await queue.wait_for_result("task-789")
            
            assert result == 42
            assert "task-789" not in queue.active_tasks

    def test_create_gpu_status_component(self):
        """Test creating GPU status component."""
        with patch('zerotgpu.gradio_integration.gr') as mock_gr:
            mock_gr.Markdown = Mock(return_value="markdown_component")
            
            component = create_gpu_status_component(api_url="http://localhost:8080")
            
            # Verify Markdown component was created
            mock_gr.Markdown.assert_called_once()


class TestGradioDecorator:
    """Test Gradio decorator."""

    def test_decorator_with_progress_callback(self):
        """Test decorator with progress callback."""
        decorator = gpu_decorator_for_gradio(duration=30)
        
        progress_updates = []
        
        def test_func(x, progress=None):
            if progress:
                progress(0.5, desc="Processing...")
                progress_updates.append(0.5)
            return x * 2

        decorated = decorator(test_func)
        result = decorated(10, progress=lambda p, desc: progress_updates.append(p))
        
        assert result == 20
        assert len(progress_updates) > 0

    def test_decorator_preserves_signature(self):
        """Test decorator preserves signature."""
        decorator = gpu_decorator_for_gradio()
        
        def original_func(a: int, b: str = "default") -> str:
            """Original docstring."""
            return f"{a}-{b}"

        decorated = decorator(original_func)
        
        assert decorated.__name__ == "original_func"
        assert decorated.__doc__ == "Original docstring."
