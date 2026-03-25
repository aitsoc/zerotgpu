"""
Gradio Integration Module

Automatically wraps Gradio Interface to run on ZeroTGPU.
"""

import functools
from typing import Callable, Any, Optional
import gradio as gr


def wrap_gradio_interface(
    interface: gr.Interface,
    duration: float = 30.0,
    size: str = "large"
) -> gr.Interface:
    """
    Wrap Gradio Interface to automatically schedule functions to GPU.
    
    Usage:
        def generate(prompt):
            model = load_model().to('cuda')
            return model(prompt)
        
        interface = gr.Interface(fn=generate, inputs="text", outputs="text")
        interface = wrap_gradio_interface(interface, duration=30, size="large")
        interface.launch()
    
    Args:
        interface: Original Gradio Interface
        duration: GPU task estimated time (seconds)
        size: GPU size ("large" or "xlarge")
    
    Returns:
        Wrapped Interface
    """
    from .decorator import GPU
    
    # Get original function
    original_fn = interface.fn
    
    # Wrap with @spaces.GPU decorator
    gpu_decorator = GPU(duration=duration, size=size)
    wrapped_fn = gpu_decorator(original_fn)
    
    # Create new Interface (preserve all other parameters)
    new_interface = gr.Interface(
        fn=wrapped_fn,
        inputs=interface.input_components,
        outputs=interface.output_components,
        examples=interface.examples,
        cache_examples=interface.cache_examples,
        examples_per_page=interface.examples_per_page,
        live=interface.live,
        title=interface.title,
        description=interface.description,
        article=interface.article,
        thumbnail=interface.thumbnail,
        css=interface.css,
        allow_flagging=interface.allow_flagging,
        flagging_options=interface.flagging_options,
    )
    
    return new_interface


def gpu_decorator_for_gradio(duration: float = 30.0, size: str = "large"):
    """
    Decorator factory for directly decorating Gradio functions.
    
    Usage:
        @gpu_decorator_for_gradio(duration=30, size="large")
        def generate(prompt):
            model = load_model().to('cuda')
            return model(prompt)
        
        gr.Interface(fn=generate, inputs="text", outputs="text").launch()
    
    Args:
        duration: GPU task estimated time (seconds)
        size: GPU size ("large" or "xlarge")
    
    Returns:
        Decorator function
    """
    from .decorator import GPU
    return GPU(duration=duration, size=size)


class GradioGPUQueue:
    """
    Gradio GPU queue manager.
    
    Provides queue position display, progress bar updates, etc.
    """
    
    def __init__(self, client):
        """
        Initialize queue manager.
        
        Args:
            client: ZeroTGPUClient instance
        """
        self.client = client
    
    def submit_with_progress(
        self,
        fn: Callable,
        *args,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        **kwargs
    ) -> Any:
        """
        Submit task and show progress.
        
        Args:
            fn: Function to execute
            *args: Positional arguments
            progress_callback: Progress callback function (message, progress)
            **kwargs: Keyword arguments
        
        Returns:
            Function execution result
        """
        # Submit task
        if progress_callback:
            progress_callback("Submitting task to GPU cluster...", 0.1)
        
        # Actual implementation needs integration with ZeroTGPU
        # This is a simplified version
        result = fn(*args, **kwargs)
        
        if progress_callback:
            progress_callback("Task completed", 1.0)
        
        return result


def create_gpu_status_component() -> gr.HTML:
    """
    Create GPU status display component.
    
    Display current queue depth, cluster load, etc.
    
    Returns:
        Gradio HTML component
    """
    from .client import ZeroTGPUClient
    
    def get_status_html():
        try:
            client = ZeroTGPUClient()
            admission = client.get_admission_state()
            
            html = f"""
            <div style="padding: 10px; border: 1px solid #ddd; border-radius: 5px;">
                <h3>ZeroTGPU Cluster Status</h3>
                <p><strong>Backpressure Level:</strong> {admission.get('backpressure_level', 'unknown')}</p>
                <p><strong>Queue Depth:</strong> {admission.get('queue_depth', 'N/A')}</p>
                <p><strong>Cluster Load:</strong> {admission.get('cluster_load', 'N/A'):.1%}</p>
                <p><strong>Free Admission:</strong> {admission.get('free_admission', 'unknown')}</p>
                <p><strong>Pro Admission:</strong> {admission.get('pro_admission', 'unknown')}</p>
                <p><strong>Enterprise Admission:</strong> {admission.get('enterprise_admission', 'unknown')}</p>
            </div>
            """
            return html
        except Exception as e:
            return f"<p>Unable to fetch cluster status: {e}</p>"
    
    return gr.HTML(value=get_status_html, every=5)  # Update every 5 seconds


# Convenience aliases
spaces_gpu = gpu_decorator_for_gradio
