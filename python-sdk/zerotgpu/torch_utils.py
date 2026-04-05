"""
PyTorch automatic migration utilities.

Features:
1. Intercept model.to('cuda') calls, automatically serialize model weights
2. Pass Tensor data through shared memory to avoid serialization overhead
3. Support model reconstruction during checkpoint recovery

Design principles:
- Transparent to user code, no need to modify existing PyTorch code
- Minimize serialization overhead, prefer shared memory
- Support multi-GPU and MIG devices
"""

import torch
import torch.nn as nn
import io
import pickle
import mmap
import os
from typing import Any, Dict, Optional, Tuple
from functools import wraps


class TorchMigrationManager:
    """PyTorch model migration manager."""

    def __init__(self):
        self.original_to = nn.Module.to
        self.shared_memory_enabled = os.environ.get("ZEROTGPU_SHARED_MEMORY", "1") == "1"
        self.device_mapping: Dict[str, str] = {}  # logical device -> physical device mapping
        self._installed = False

    def install(self):
        """Install PyTorch monkey patch."""
        if self._installed:
            return

        # Save Original Method
        original_to = nn.Module.to

        @wraps(original_to)
        def patched_to(self, *args, **kwargs):
            """Intercept model.to() calls."""
            # Parse target device
            device = None
            if args:
                if isinstance(args[0], (torch.device, str)):
                    device = str(args[0])
            if 'device' in kwargs:
                device = str(kwargs['device'])

            # If CUDA device, record migration event
            if device and 'cuda' in device:
                self._on_cuda_migration(self, device)
                        
            # Call original method
            return original_to(self, *args, **kwargs)

        # Replace the original method with the patched implementation.
        nn.Module.to = patched_to
        self._installed = True

    def uninstall(self):
        """Uninstall PyTorch monkey patch."""
        if not self._installed:
            return
        nn.Module.to = self.original_to
        self._installed = False

    def _on_cuda_migration(self, model: nn.Module, device: str):
        """CUDA migration event handling."""
        # Record model migration to CUDA
        # Can trigger serialization, shared memory allocation, etc. here
        pass

    def serialize_model(self, model: nn.Module) -> bytes:
        """Serialize model weights.

        Args:
            model: PyTorch model

        Returns:
            Serialized byte data
        """
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        return buffer.getvalue()

    def deserialize_model(self, model_class: type, data: bytes, device: str = 'cpu') -> nn.Module:
        """Deserialize model weights.

        Args:
            model_class: Model class
            data: Serialized data
            device: Target device

        Returns:
            Reconstructed model
        """
        buffer = io.BytesIO(data)
        state_dict = torch.load(buffer, map_location=device)
        model = model_class()
        model.load_state_dict(state_dict)
        return model

    def create_shared_tensor(self, tensor: torch.Tensor, name: str) -> Tuple[str, int]:
        """Create shared memory Tensor.
        
        Args:
            tensor: Source Tensor
            name: Shared memory name
        
        Returns:
            (shared memory name, byte size)
        """
        if not self.shared_memory_enabled:
            raise RuntimeError("Shared memory is disabled")

        # Ensure Tensor is on CPU
        cpu_tensor = tensor.cpu()
        
        # Calculate required memory size
        nbytes = cpu_tensor.element_size() * cpu_tensor.nelement()
        
        # Create shared memory
        shm_name = f"/zerotgpu_{name}_{os.getpid()}"
        shm_fd = os.open(shm_name, os.O_CREAT | os.O_RDWR, 0o600)
        os.ftruncate(shm_fd, nbytes)
        
        # Map shared memory
        shm_map = mmap.mmap(shm_fd, nbytes, mmap.MAP_SHARED, mmap.PROT_WRITE)
        
        # Write Tensor data
        shm_map.write(cpu_tensor.numpy().tobytes())
        shm_map.close()
        os.close(shm_fd)
        
        return shm_name, nbytes

    def load_shared_tensor(
        self, 
        shm_name: str, 
        shape: Tuple[int, ...], 
        dtype: torch.dtype,
        device: str = 'cpu'
    ) -> torch.Tensor:
        """Load Tensor from shared memory.

        Args:
            shm_name: Shared memory name
            shape: Tensor shape
            dtype: Tensor data type
            device: Target device

        Returns:
            Reconstructed Tensor
        """
        # Open shared memory
        shm_fd = os.open(shm_name, os.O_RDONLY)
        
        # Calculate size
        element_size = torch.tensor([], dtype=dtype).element_size()
        nbytes = element_size * torch.Size(shape).numel()
        
        # Map shared memory
        shm_map = mmap.mmap(shm_fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ)
        
        # Read data
        data = shm_map.read(nbytes)
        shm_map.close()
        os.close(shm_fd)
        
        # Reconstruct Tensor
        import numpy as np
        np_dtype = self._torch_to_numpy_dtype(dtype)
        np_array = np.frombuffer(data, dtype=np_dtype).reshape(shape)
        tensor = torch.from_numpy(np_array.copy()).to(device)
        
        return tensor

    def _torch_to_numpy_dtype(self, dtype: torch.dtype):
        """Convert PyTorch dtype to NumPy dtype."""
        import numpy as np
        mapping = {
            torch.float32: np.float32,
            torch.float64: np.float64,
            torch.float16: np.float16,
            torch.int32: np.int32,
            torch.int64: np.int64,
            torch.int16: np.int16,
            torch.int8: np.int8,
            torch.uint8: np.uint8,
            torch.bool: np.bool_,
        }
        return mapping.get(dtype, np.float32)

    def serialize_tensor_metadata(self, tensor: torch.Tensor) -> Dict[str, Any]:
        """Serialize Tensor metadata (without data).

        Args:
            tensor: Source Tensor

        Returns:
            Metadata dictionary
        """
        return {
            'shape': list(tensor.shape),
            'dtype': str(tensor.dtype),
            'device': str(tensor.device),
            'requires_grad': tensor.requires_grad,
        }

    def checkpoint_model_state(self, model: nn.Module) -> Dict[str, Any]:
        """Create model state checkpoint (for Level-1 preemption).

        Args:
            model: PyTorch model

        Returns:
            Checkpoint data
        """
        return {
            'state_dict': model.state_dict(),
            'model_class': model.__class__.__name__,
            'model_module': model.__class__.__module__,
        }

    def restore_model_state(
        self, 
        checkpoint: Dict[str, Any], 
        model: Optional[nn.Module] = None
    ) -> nn.Module:
        """Restore model state from checkpoint.

        Args:
            checkpoint: Checkpoint data
            model: Optional model instance (if None, attempt reconstruction)

        Returns:
            Restored model
        """
        if model is None:
            # Attempt to reconstruct model (requires model class to be importable)
            module_name = checkpoint['model_module']
            class_name = checkpoint['model_class']
            module = __import__(module_name, fromlist=[class_name])
            model_class = getattr(module, class_name)
            model = model_class()
        
        # Load state dictionary
        model.load_state_dict(checkpoint['state_dict'])
        return model


# Global instance
_migration_manager = TorchMigrationManager()


def install_torch_migration():
    """Install PyTorch automatic migration."""
    _migration_manager.install()


def uninstall_torch_migration():
    """Uninstall PyTorch automatic migration."""
    _migration_manager.uninstall()


def get_migration_manager() -> TorchMigrationManager:
    """Get migration manager instance."""
    return _migration_manager


# Auto-install (can be disabled via environment variable)
if os.environ.get("ZEROTGPU_AUTO_MIGRATION", "1") == "1":
    install_torch_migration()
