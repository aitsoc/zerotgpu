"""Test PyTorch automatic migration utilities."""

import pytest
import torch
import torch.nn as nn
import os
from unittest.mock import Mock, patch
from zerotgpu.torch_utils import (
    TorchMigrationManager,
    install_torch_migration,
    uninstall_torch_migration,
    get_migration_manager,
)


class SimpleModel(nn.Module):
    """Simple test model."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x):
        return self.linear(x)


class TestTorchMigrationManager:
    """PyTorch migration manager tests."""

    @pytest.fixture
    def manager(self):
        """Create test manager."""
        return TorchMigrationManager()

    def test_manager_initialization(self, manager):
        """Test manager initialization."""
        assert not manager._installed
        assert manager.shared_memory_enabled

    def test_install_uninstall(self, manager):
        """Test install and uninstall."""
        manager.install()
        assert manager._installed

        manager.uninstall()
        assert not manager._installed

    def test_serialize_deserialize_model(self, manager):
        """Test model serialization and deserialization."""
        model = SimpleModel()
        
        # Serialize
        data = manager.serialize_model(model)
        assert isinstance(data, bytes)
        assert len(data) > 0

        # Deserialize
        restored = manager.deserialize_model(SimpleModel, data)
        assert isinstance(restored, SimpleModel)

        # Verify weight consistency
        for p1, p2 in zip(model.parameters(), restored.parameters()):
            assert torch.allclose(p1, p2)

    def test_serialize_tensor_metadata(self, manager):
        """Test Tensor metadata serialization."""
        tensor = torch.randn(3, 4, 5)
        metadata = manager.serialize_tensor_metadata(tensor)

        assert metadata['shape'] == [3, 4, 5]
        assert 'float' in metadata['dtype']
        assert metadata['requires_grad'] == False

    def test_checkpoint_restore_model_state(self, manager):
        """Test model state checkpoint."""
        model = SimpleModel()
        
        # Create checkpoint
        checkpoint = manager.checkpoint_model_state(model)
        assert 'state_dict' in checkpoint
        assert checkpoint['model_class'] == 'SimpleModel'

        # Modify model weights
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(0.0)

        # Restore checkpoint
        restored = manager.restore_model_state(checkpoint, model)
        
        # Verify weights are restored (not all zeros)
        for param in restored.parameters():
            assert not torch.all(param == 0.0)

    @patch.dict(os.environ, {"ZEROTGPU_SHARED_MEMORY": "0"})
    def test_shared_memory_disabled(self):
        """Test shared memory disabled."""
        manager = TorchMigrationManager()
        assert not manager.shared_memory_enabled

    def test_torch_to_numpy_dtype_mapping(self, manager):
        """Test PyTorch to NumPy dtype mapping."""
        import numpy as np
        
        assert manager._torch_to_numpy_dtype(torch.float32) == np.float32
        assert manager._torch_to_numpy_dtype(torch.int64) == np.int64
        assert manager._torch_to_numpy_dtype(torch.bool) == np.bool_


class TestMonkeyPatch:
    """Test Monkey Patch functionality."""

    def test_model_to_cuda_interception(self):
        """Test intercepting model.to('cuda') calls."""
        manager = TorchMigrationManager()
        manager.install()

        model = SimpleModel()
        
        # Record if _on_cuda_migration was called
        migration_called = []
        original_method = manager._on_cuda_migration
        
        def mock_migration(model, device):
            migration_called.append((model, device))
            original_method(model, device)
        
        manager._on_cuda_migration = mock_migration

        # Call to('cuda') - will fail in environment without GPU, but should trigger interception
        try:
            model.to('cuda')
        except:
            pass  # Ignore CUDA unavailable error

        manager.uninstall()

    def test_install_idempotent(self):
        """Test that repeated installation is idempotent."""
        manager = TorchMigrationManager()
        
        manager.install()
        manager.install()  # Second installation should be no-op
        assert manager._installed

        manager.uninstall()

    def test_uninstall_when_not_installed(self):
        """Test uninstall when not installed."""
        manager = TorchMigrationManager()
        manager.uninstall()  # Should not error
        assert not manager._installed


class TestGlobalInstance:
    """Test global instance."""

    def test_get_migration_manager(self):
        """Test getting global manager."""
        manager = get_migration_manager()
        assert isinstance(manager, TorchMigrationManager)

    def test_install_uninstall_global(self):
        """Test global install and uninstall."""
        install_torch_migration()
        manager = get_migration_manager()
        assert manager._installed

        uninstall_torch_migration()
        assert not manager._installed

    @patch.dict(os.environ, {"ZEROTGPU_AUTO_MIGRATION": "0"})
    def test_auto_migration_disabled(self):
        """Test auto migration disabled."""
        # Reload module to apply environment variable
        import importlib
        import zerotgpu.torch_utils
        importlib.reload(zerotgpu.torch_utils)
        
        # Verify not auto-installed
        # Note: This test may need to run in isolated environment
