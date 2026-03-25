"""
ZeroTGPU + Gradio Example

Demonstrates how to use the @spaces.GPU decorator and Gradio integration.
"""

import os
import gradio as gr
from zerotgpu import spaces

# Set environment variables (development mode)
os.environ["ZEROTGPU_GATEWAY_URL"] = "http://127.0.0.1:8080"
os.environ["ZEROTGPU_LOCAL_MODE"] = "0"  # Set to "1" for local execution (no scheduling)


# ============================================================================
# Example 1: Basic Usage - Using @spaces.GPU decorator
# ============================================================================

@spaces.GPU(duration=10, size="large")
def generate_text(prompt: str) -> str:
    """
    Text generation example (simulating LLM inference).
    
    In real applications, this would load a PyTorch model and perform inference.
    """
    # Simulate GPU computation
    import time
    time.sleep(2)  # Simulate inference delay
    
    # Code for real applications:
    # import torch
    # model = load_model().to('cuda')
    # output = model.generate(prompt)
    # return output
    
    return f"Generated response for: {prompt}\n\n(This is a demo. In production, this would be actual LLM output.)"


# ============================================================================
# Example 2: Image Generation - Stable Diffusion style
# ============================================================================

@spaces.GPU(duration=30, size="xlarge")
def generate_image(prompt: str, steps: int = 20):
    """
    Image generation example (simulating Stable Diffusion).
    
    Uses xlarge GPU (7g.141gb) for better performance.
    """
    import time
    import numpy as np
    from PIL import Image
    
    # Simulate image generation
    time.sleep(3)
    
    # Code for real applications:
    # from diffusers import StableDiffusionPipeline
    # pipe = StableDiffusionPipeline.from_pretrained("...").to("cuda")
    # image = pipe(prompt, num_inference_steps=steps).images[0]
    # return image
    
    # Return placeholder image
    img_array = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    return Image.fromarray(img_array)


# ============================================================================
# Example 3: Batch Processing
# ============================================================================

@spaces.GPU(duration=60, size="large")
def batch_process(texts: str) -> str:
    """
    Batch text processing example.
    
    Demonstrates how to process multiple inputs.
    """
    import time
    
    lines = texts.strip().split('\n')
    results = []
    
    for i, line in enumerate(lines):
        time.sleep(0.5)  # 模拟处理每一行
        results.append(f"{i+1}. Processed: {line}")
    
    return '\n'.join(results)


# ============================================================================
# Creating a Gradio Interface
# ============================================================================

def create_demo():
    """Create a complete Gradio demo interface"""
    
    with gr.Blocks(title="ZeroTGPU Demo") as demo:
        gr.Markdown("""
        # ZeroTGPU + Gradio Demo
        
        This demo shows how to use ZeroTGPU's @spaces.GPU decorator to automatically schedule GPU tasks.
        
        All functions marked with @spaces.GPU will be automatically submitted to the ZeroTGPU cluster for execution.
        """)
        
        # Cluster status display
        from zerotgpu.gradio_integration import create_gpu_status_component
        gr.Markdown("## Cluster Status")
        status_component = create_gpu_status_component()
        
        gr.Markdown("---")
        
        # Tab 1: Text Generation
        with gr.Tab("Text Generation"):
            gr.Markdown("### LLM Text Generation (Large GPU, 10s)")
            text_input = gr.Textbox(
                label="Prompt",
                placeholder="Enter your prompt here...",
                lines=3
            )
            text_output = gr.Textbox(label="Generated Text", lines=5)
            text_button = gr.Button("Generate")
            text_button.click(
                fn=generate_text,
                inputs=text_input,
                outputs=text_output
            )
            
            gr.Examples(
                examples=[
                    ["Explain quantum computing in simple terms"],
                    ["Write a haiku about artificial intelligence"],
                    ["What is the meaning of life?"],
                ],
                inputs=text_input
            )
        
        # Tab 2: Image Generation
        with gr.Tab("Image Generation"):
            gr.Markdown("### Stable Diffusion (XLarge GPU, 30s)")
            img_prompt = gr.Textbox(
                label="Prompt",
                placeholder="A beautiful sunset over mountains...",
                lines=2
            )
            img_steps = gr.Slider(
                minimum=10,
                maximum=50,
                value=20,
                step=1,
                label="Inference Steps"
            )
            img_output = gr.Image(label="Generated Image")
            img_button = gr.Button("Generate Image")
            img_button.click(
                fn=generate_image,
                inputs=[img_prompt, img_steps],
                outputs=img_output
            )
            
            gr.Examples(
                examples=[
                    ["A serene lake at sunset with mountains in the background"],
                    ["A futuristic city with flying cars"],
                    ["A cute robot playing with a cat"],
                ],
                inputs=img_prompt
            )
        
        # Tab 3: Batch Processing   
        with gr.Tab("Batch Processing"):
            gr.Markdown("### Batch Text Processing (Large GPU, 60s)")
            batch_input = gr.Textbox(
                label="Input (one item per line)",
                placeholder="Line 1\nLine 2\nLine 3",
                lines=10
            )
            batch_output = gr.Textbox(label="Processed Output", lines=10)
            batch_button = gr.Button("Process Batch")
            batch_button.click(
                fn=batch_process,
                inputs=batch_input,
                outputs=batch_output
            )
        
        gr.Markdown("""
        ---

        ## Usage Instructions

        1. **Local Development Mode**: Setting `ZEROTGPU_LOCAL_MODE=1` allows running locally (not scheduled to the cluster)
        2. **Production Mode**: Setting `ZEROTGPU_GATEWAY_URL` and `ZEROTGPU_TOKEN` connects to the real cluster
        3. **GPU Size Selection**:
           - `large` (3g.71gb): Suitable for small models, text processing
           - `xlarge` (7g.141gb): Suitable for large models, image generation
        4. **Duration Estimation**: Setting a reasonable duration can improve scheduling efficiency
        
        ## Quota Management
        
        - Free User: Limited daily quota
        - Pro User: Higher quota and priority
        - Enterprise User: Highest quota and highest priority
        """)
    
    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
