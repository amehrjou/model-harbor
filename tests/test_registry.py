"""Tests for registry management."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from model_harbor.config import Settings
from model_harbor.registry import Registry
from model_harbor.types import RegistryEntry


class TestRegistry:
    """Test Registry class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.settings = Settings()
        self.settings.models_dir = Path(self.temp_dir) / "Models"
        self.settings.cache_dir = Path(self.temp_dir) / "cache"
        self.settings.download_cache = Path(self.temp_dir) / "cache" / "downloads"
        self.registry = Registry(self.settings)

    def test_add_alias(self):
        """Test adding an alias."""
        entry = RegistryEntry(
            alias="llama2-7b",
            model_id="meta-llama/Llama-2-7b-chat-hf",
            model_type="huggingface",
            description="Llama 2 7B Chat model"
        )
        
        result = self.registry.add_alias(entry)
        assert result is True
        
        # Verify alias was added
        retrieved = self.registry.get_alias("llama2-7b")
        assert retrieved is not None
        assert retrieved.model_id == "meta-llama/Llama-2-7b-chat-hf"

    def test_add_duplicate_alias(self):
        """Test adding a duplicate alias."""
        entry1 = RegistryEntry(
            alias="test",
            model_id="model1",
            model_type="huggingface",
            description="First model"
        )
        
        entry2 = RegistryEntry(
            alias="test",
            model_id="model2",
            model_type="huggingface",
            description="Second model"
        )
        
        self.registry.add_alias(entry1)
        result = self.registry.add_alias(entry2)
        
        assert result is False

    def test_add_invalid_model_type(self):
        """Test adding alias with invalid model type."""
        entry = RegistryEntry(
            alias="test",
            model_id="model",
            model_type="invalid",
            description="Test model"
        )
        
        result = self.registry.add_alias(entry)
        assert result is False

    def test_remove_alias(self):
        """Test removing an alias."""
        entry = RegistryEntry(
            alias="test",
            model_id="model",
            model_type="huggingface",
            description="Test model"
        )
        
        self.registry.add_alias(entry)
        result = self.registry.remove_alias("test")
        
        assert result is True
        assert self.registry.get_alias("test") is None

    def test_remove_nonexistent_alias(self):
        """Test removing a non-existent alias."""
        result = self.registry.remove_alias("nonexistent")
        assert result is False

    def test_get_alias(self):
        """Test getting an alias."""
        entry = RegistryEntry(
            alias="test",
            model_id="model",
            model_type="huggingface",
            description="Test model"
        )
        
        self.registry.add_alias(entry)
        retrieved = self.registry.get_alias("test")
        
        assert retrieved is not None
        assert retrieved.model_id == "model"

    def test_get_nonexistent_alias(self):
        """Test getting a non-existent alias."""
        result = self.registry.get_alias("nonexistent")
        assert result is None

    def test_resolve_alias(self):
        """Test resolving an alias to model path."""
        entry = RegistryEntry(
            alias="test",
            model_id="model",
            model_type="huggingface",
            description="Test model"
        )
        
        self.registry.add_alias(entry)
        path = self.registry.resolve_alias("test")
        
        expected = self.settings.get_hf_models_dir() / "model"
        assert path == expected

    def test_resolve_nonexistent_alias(self):
        """Test resolving a non-existent alias."""
        result = self.registry.resolve_alias("nonexistent")
        assert result is None

    def test_list_aliases(self):
        """Test listing all aliases."""
        entry1 = RegistryEntry(
            alias="hf-model",
            model_id="model1",
            model_type="huggingface",
            description="HF model"
        )
        
        entry2 = RegistryEntry(
            alias="gguf-model",
            model_id="model2",
            model_type="gguf",
            description="GGUF model"
        )
        
        self.registry.add_alias(entry1)
        self.registry.add_alias(entry2)
        
        aliases = self.registry.list_aliases()
        assert len(aliases) == 2
        assert any(a.alias == "hf-model" for a in aliases)
        assert any(a.alias == "gguf-model" for a in aliases)

    def test_list_aliases_by_type(self):
        """Test listing aliases by type."""
        entry1 = RegistryEntry(
            alias="hf-model",
            model_id="model1",
            model_type="huggingface",
            description="HF model"
        )
        
        entry2 = RegistryEntry(
            alias="gguf-model",
            model_id="model2",
            model_type="gguf",
            description="GGUF model"
        )
        
        self.registry.add_alias(entry1)
        self.registry.add_alias(entry2)
        
        hf_aliases = self.registry.list_aliases(model_type="huggingface")
        assert len(hf_aliases) == 1
        assert hf_aliases[0].alias == "hf-model"
        
        gguf_aliases = self.registry.list_aliases(model_type="gguf")
        assert len(gguf_aliases) == 1
        assert gguf_aliases[0].alias == "gguf-model"

    def test_search_aliases(self):
        """Test searching aliases."""
        entry1 = RegistryEntry(
            alias="llama2-7b",
            model_id="meta-llama/Llama-2-7b-chat-hf",
            model_type="huggingface",
            description="Llama 2 7B Chat model"
        )
        
        entry2 = RegistryEntry(
            alias="mistral",
            model_id="mistralai/Mistral-7B",
            model_type="huggingface",
            description="Mistral model"
        )
        
        self.registry.add_alias(entry1)
        self.registry.add_alias(entry2)
        
        results = self.registry.search_aliases("7b")
        assert len(results) == 2
        assert all("7b" in (a.alias.lower() or a.model_id.lower()) for a in results)

    def test_update_alias(self):
        """Test updating an existing alias."""
        entry = RegistryEntry(
            alias="test",
            model_id="old-model",
            model_type="huggingface",
            description="Old description"
        )
        
        self.registry.add_alias(entry)
        
        updated_entry = RegistryEntry(
            alias="test",
            model_id="new-model",
            model_type="huggingface",
            description="New description"
        )
        
        result = self.registry.update_alias("test", updated_entry)
        assert result is True
        
        retrieved = self.registry.get_alias("test")
        assert retrieved.model_id == "new-model"
        assert retrieved.description == "New description"

    def test_update_nonexistent_alias(self):
        """Test updating a non-existent alias."""
        entry = RegistryEntry(
            alias="test",
            model_id="model",
            model_type="huggingface",
            description="Test model"
        )
        
        result = self.registry.update_alias("nonexistent", entry)
        assert result is False

    def test_get_aliases_for_model(self):
        """Test getting aliases for a specific model."""
        entry1 = RegistryEntry(
            alias="alias1",
            model_id="model",
            model_type="huggingface",
            description="First alias"
        )
        
        entry2 = RegistryEntry(
            alias="alias2",
            model_id="model",
            model_type="huggingface",
            description="Second alias"
        )
        
        self.registry.add_alias(entry1)
        self.registry.add_alias(entry2)
        
        aliases = self.registry.get_aliases_for_model("model", "huggingface")
        assert len(aliases) == 2
        assert any(a.alias == "alias1" for a in aliases)
        assert any(a.alias == "alias2" for a in aliases)

    def test_clear_registry(self):
        """Test clearing the registry."""
        entry = RegistryEntry(
            alias="test",
            model_id="model",
            model_type="huggingface",
            description="Test model"
        )
        
        self.registry.add_alias(entry)
        self.registry.clear_registry()
        
        aliases = self.registry.list_aliases()
        assert len(aliases) == 0

    def test_export_registry(self):
        """Test exporting registry data."""
        entry = RegistryEntry(
            alias="test",
            model_id="model",
            model_type="huggingface",
            description="Test model"
        )
        
        self.registry.add_alias(entry)
        data = self.registry.export_registry()
        
        assert "aliases" in data
        assert len(data["aliases"]) == 1
        assert data["aliases"][0]["alias"] == "test"

    def test_import_registry(self):
        """Test importing registry data."""
        data = {
            "aliases": [
                {
                    "alias": "test",
                    "model_id": "model",
                    "model_type": "huggingface",
                    "description": "Test model"
                }
            ]
        }
        
        result = self.registry.import_registry(data)
        assert result is True
        
        aliases = self.registry.list_aliases()
        assert len(aliases) == 1
        assert aliases[0].alias == "test"

    def test_import_registry_with_overwrite(self):
        """Test importing registry data with overwrite."""
        # Add existing alias
        existing_entry = RegistryEntry(
            alias="test",
            model_id="old-model",
            model_type="huggingface",
            description="Old model"
        )
        self.registry.add_alias(existing_entry)
        
        # Import new data
        data = {
            "aliases": [
                {
                    "alias": "test",
                    "model_id": "new-model",
                    "model_type": "huggingface",
                    "description": "New model"
                }
            ]
        }
        
        result = self.registry.import_registry(data, overwrite=True)
        assert result is True
        
        retrieved = self.registry.get_alias("test")
        assert retrieved.model_id == "new-model"

    def test_get_registry_stats(self):
        """Test getting registry statistics."""
        entry1 = RegistryEntry(
            alias="hf-model",
            model_id="model1",
            model_type="huggingface",
            description="HF model"
        )
        
        entry2 = RegistryEntry(
            alias="gguf-model",
            model_id="model2",
            model_type="gguf",
            description="GGUF model"
        )
        
        self.registry.add_alias(entry1)
        self.registry.add_alias(entry2)
        
        stats = self.registry.get_registry_stats()
        
        assert stats["total_aliases"] == 2
        assert stats["hf_aliases"] == 1
        assert stats["gguf_aliases"] == 1

    def test_validate_aliases(self):
        """Test alias validation."""
        # Valid alias
        valid_entry = RegistryEntry(
            alias="valid",
            model_id="model",
            model_type="huggingface",
            description="Valid model"
        )
        
        # Invalid alias (empty)
        invalid_entry = RegistryEntry(
            alias="",
            model_id="model",
            model_type="huggingface",
            description="Invalid model"
        )
        
        self.registry.add_alias(valid_entry)
        self.registry.add_alias(invalid_entry)
        
        invalid_aliases = self.registry.validate_aliases()
        assert len(invalid_aliases) == 1
        assert invalid_aliases[0] == ""
