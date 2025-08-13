"""Tests for layout management."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from model_harbor.config import Settings
from model_harbor.layout import ModelLayout
from model_harbor.types import HuggingFaceManifest, GGUFManifest


class TestModelLayout:
    """Test ModelLayout class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.settings = Settings()
        self.settings.models_dir = Path(self.temp_dir) / "Models"
        self.settings.cache_dir = Path(self.temp_dir) / "cache"
        self.settings.download_cache = Path(self.temp_dir) / "cache" / "downloads"
        self.layout = ModelLayout(self.settings)

    def test_ensure_directories(self):
        """Test directory creation."""
        self.layout.ensure_directories()
        
        assert self.layout.hf_dir.exists()
        assert self.layout.gguf_dir.exists()
        assert self.layout.cache_dir.exists()
        assert self.layout.download_cache.exists()

    def test_get_hf_model_path(self):
        """Test HF model path generation."""
        model_id = "test/model"
        revision = "abc123"
        
        path = self.layout.get_hf_model_path(model_id, revision)
        expected = self.layout.hf_dir / "test_model_abc123"
        
        assert path == expected

    def test_get_gguf_model_path(self):
        """Test GGUF model path generation."""
        filename = "model.gguf"
        
        path = self.layout.get_gguf_model_path(filename)
        expected = self.layout.gguf_dir / filename
        
        assert path == expected

    def test_list_hf_models_empty(self):
        """Test listing HF models when directory is empty."""
        self.layout.ensure_directories()
        models = self.layout.list_hf_models()
        
        assert models == []

    def test_list_gguf_models_empty(self):
        """Test listing GGUF models when directory is empty."""
        self.layout.ensure_directories()
        models = self.layout.list_gguf_models()
        
        assert models == []

    def test_save_and_load_hf_manifest(self):
        """Test saving and loading HF manifest."""
        self.layout.ensure_directories()
        
        manifest = HuggingFaceManifest(
            model_id="test/model",
            revision="abc123",
            downloaded_at="2023-01-01T00:00:00Z",
            checksum="test_checksum",
            files=["config.json", "model.safetensors"]
        )
        
        model_path = self.layout.get_hf_model_path("test/model", "abc123")
        model_path.mkdir(parents=True)
        
        self.layout.save_hf_manifest(model_path, manifest)
        loaded_manifest = self.layout.load_hf_manifest(model_path)
        
        assert loaded_manifest is not None
        assert loaded_manifest.model_id == manifest.model_id
        assert loaded_manifest.revision == manifest.revision
        assert loaded_manifest.checksum == manifest.checksum

    def test_save_and_load_gguf_manifest(self):
        """Test saving and loading GGUF manifest."""
        self.layout.ensure_directories()
        
        manifest = GGUFManifest(
            filename="model.gguf",
            original_path="/path/to/original.gguf",
            imported_at="2023-01-01T00:00:00Z",
            checksum="test_checksum",
            size_bytes=1024,
            metadata={"version": "1.0"}
        )
        
        model_path = self.layout.get_gguf_model_path("model.gguf")
        model_path.parent.mkdir(parents=True)
        
        self.layout.save_gguf_manifest(model_path, manifest)
        loaded_manifest = self.layout.load_gguf_manifest(model_path)
        
        assert loaded_manifest is not None
        assert loaded_manifest.filename == manifest.filename
        assert loaded_manifest.checksum == manifest.checksum
        assert loaded_manifest.size_bytes == manifest.size_bytes

    def test_create_checksums_file_single_file(self):
        """Test creating checksums file for a single file."""
        self.layout.ensure_directories()
        
        # Create a test file
        test_file = self.layout.hf_dir / "test.txt"
        test_file.write_text("test content")
        
        checksums_file = self.layout.create_checksums_file(test_file)
        
        assert checksums_file.exists()
        content = checksums_file.read_text()
        assert "test.txt" in content
        assert len(content.strip().split("\n")) == 1

    def test_create_checksums_file_directory(self):
        """Test creating checksums file for a directory."""
        self.layout.ensure_directories()
        
        # Create test directory with files
        test_dir = self.layout.hf_dir / "test_model"
        test_dir.mkdir()
        
        (test_dir / "config.json").write_text('{"test": true}')
        (test_dir / "model.safetensors").write_text("model data")
        
        checksums_file = self.layout.create_checksums_file(test_dir)
        
        assert checksums_file.exists()
        content = checksums_file.read_text()
        assert "config.json" in content
        assert "model.safetensors" in content
        assert len(content.strip().split("\n")) == 2

    def test_verify_checksums_success(self):
        """Test successful checksum verification."""
        self.layout.ensure_directories()
        
        # Create a test file
        test_file = self.layout.hf_dir / "test.txt"
        test_file.write_text("test content")
        
        # Create checksums file
        checksums_file = self.layout.create_checksums_file(test_file)
        
        # Verify checksums
        result = self.layout.verify_checksums(test_file)
        assert result is True

    def test_verify_checksums_failure(self):
        """Test checksum verification failure."""
        self.layout.ensure_directories()
        
        # Create a test file
        test_file = self.layout.hf_dir / "test.txt"
        test_file.write_text("test content")
        
        # Create checksums file
        checksums_file = self.layout.create_checksums_file(test_file)
        
        # Modify the file
        test_file.write_text("modified content")
        
        # Verify checksums
        result = self.layout.verify_checksums(test_file)
        assert result is False

    def test_verify_checksums_missing_file(self):
        """Test checksum verification with missing file."""
        self.layout.ensure_directories()
        
        # Create checksums file for non-existent file
        checksums_file = self.layout.hf_dir / "SHA256SUMS.txt"
        checksums_file.write_text("invalid_hash  missing_file.txt\n")
        
        # Verify checksums
        result = self.layout.verify_checksums(self.layout.hf_dir)
        assert result is False

    def test_get_storage_stats(self):
        """Test getting storage statistics."""
        self.layout.ensure_directories()
        
        # Create some test models
        hf_model_path = self.layout.get_hf_model_path("test/model", "abc123")
        hf_model_path.mkdir(parents=True)
        (hf_model_path / "config.json").write_text('{"test": true}')
        (hf_model_path / "model.safetensors").write_text("model data")
        
        gguf_model_path = self.layout.get_gguf_model_path("test.gguf")
        gguf_model_path.parent.mkdir(parents=True)
        gguf_model_path.write_text("gguf model data")
        
        stats = self.layout.get_storage_stats()
        
        assert stats["total_models_count"] == 2
        assert stats["hf_models_count"] == 1
        assert stats["gguf_models_count"] == 1
        assert stats["total_size"] > 0
        assert "total_size_human" in stats

    def test_cleanup_empty_directories(self):
        """Test cleanup of empty directories."""
        self.layout.ensure_directories()
        
        # Create empty subdirectories
        empty_dir1 = self.layout.hf_dir / "empty1"
        empty_dir1.mkdir()
        
        empty_dir2 = self.layout.hf_dir / "empty2"
        empty_dir2.mkdir()
        
        # Create a non-empty directory
        non_empty_dir = self.layout.hf_dir / "non_empty"
        non_empty_dir.mkdir()
        (non_empty_dir / "file.txt").write_text("content")
        
        # Run cleanup
        removed_count = self.layout.cleanup_empty_directories()
        
        assert removed_count == 2
        assert not empty_dir1.exists()
        assert not empty_dir2.exists()
        assert non_empty_dir.exists()
