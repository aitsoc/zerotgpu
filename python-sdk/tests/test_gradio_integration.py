"""Test Gradio integration."""

import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

from zerotgpu.gradio_integration import (
    GradioGPUQueue,
    create_gpu_status_component,
    gpu_decorator_for_gradio,
    wrap_gradio_interface,
)


class TestGradioIntegration:
    def test_wrap_gradio_interface(self):
        mock_interface = SimpleNamespace(
            fn=lambda x: x * 2,
            input_components=[],
            output_components=[],
            examples=None,
            cache_examples=False,
            examples_per_page=10,
            live=False,
            title="t",
            description="d",
            article=None,
            thumbnail=None,
            css=None,
            allow_flagging="never",
            flagging_options=None,
        )

        with patch("zerotgpu.gradio_integration.gr.Interface", return_value="wrapped"):
            wrapped = wrap_gradio_interface(mock_interface)
            assert wrapped == "wrapped"

    def test_gpu_decorator_for_gradio(self):
        with patch.dict(os.environ, {"ZEROTGPU_LOCAL_MODE": "1"}):
            decorator = gpu_decorator_for_gradio(duration=60)

            def test_func(x):
                return x**2

            assert decorator(test_func)(5) == 25

    def test_gradio_gpu_queue_initialization(self):
        queue = GradioGPUQueue(client=Mock())
        assert queue.client is not None

    def test_gradio_gpu_queue_submit_with_progress(self):
        queue = GradioGPUQueue(client=Mock())
        progress_updates = []

        result = queue.submit_with_progress(
            lambda x: x + 1,
            1,
            progress_callback=lambda message, progress: progress_updates.append((message, progress)),
        )

        assert result == 2
        assert progress_updates[-1][1] == 1.0

    def test_create_gpu_status_component(self):
        with patch("zerotgpu.gradio_integration.ZeroTGPUClient") as mock_client_class, patch(
            "zerotgpu.gradio_integration.gr.HTML", return_value="html_component"
        ) as mock_html:
            mock_client = Mock()
            mock_client.get_admission_state.return_value = {
                "backpressure_level": "normal",
                "queue_depth": 0,
                "cluster_load": 0.1,
                "free_admission": "allow",
                "pro_admission": "allow",
                "enterprise_admission": "allow",
            }
            mock_client_class.return_value = mock_client
            component = create_gpu_status_component()
            assert component == "html_component"
            mock_html.assert_called_once()
