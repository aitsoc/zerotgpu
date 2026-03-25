"""
ZeroTGPU Python SDK

Provides HuggingFace Spaces compatible @spaces.GPU decorator and Gradio integration.
"""

from .decorator import GPU
from .client import ZeroTGPUClient
from .gradio_integration import wrap_gradio_interface

__version__ = "0.1.0"
__all__ = ["GPU", "ZeroTGPUClient", "wrap_gradio_interface"]
