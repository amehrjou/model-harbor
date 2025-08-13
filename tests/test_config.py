"""Tests for configuration management."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from model_harbor.config import Settings, get_settings, reset_settings


class TestSettings:
    """Test Settings class."""

    def test_default_settings(self):
        """Test default settings values."""
        settings = Settings()
        
        assert settings.models_dir == Path.home() / "Models"
        assert settings.cache_dir == Path.home() / ".cache" / "model-harbor"
        assert settings.download_cache == Path.home() / ".cache" / "model-harbor" / "downloads"
        assert settings.max_concurrent_downloads == 3
        assert settings.chunk_size == 8192
        assert settings.verify_downloads is True
        assert settings.verify_on_startup is False
        assert settings.log_level == "INFO"
        assert settings.log_file is None
        assert settings.hf_token is None
        assert settings.hf_use_accelerated_downloads is True
        assert settings.hf_trust_remote_code is False

    def test_custom_models_dir(self):
        """Test custom models directory path."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            with patch.dict(os.environ, {"MODEL_HARBOR_MODELS_DIR": str(temp_path)}):
                settings = Settings()
                assert settings.models_dir == temp_path

    def test_log_level_validation(self):
        """Test log level validation."""
        with patch.dict(os.environ, {"MODEL_HARBOR_LOG_LEVEL": "DEBUG"}):
            settings = Settings()
            assert settings.log_level == "DEBUG"
        
        with patch.dict(os.environ, {"MODEL_HARBOR_LOG_LEVEL": "INVALID"}):
            with pytest.raises(ValueError, match="Invalid log level"):
                Settings()

    def test_ensure_directories(self):
        """Test directory creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / "test_models"
            
            settings = Settings()
            settings.models_dir = temp_path
            settings.ensure_directories()
            
            assert temp_path.exists()
            assert (temp_path / "hf").exists()
            assert (temp_path / "gguf").exists()

    def test_hf_token_environment(self):
        """Test HF token from environment."""
        with patch.dict(os.environ, {"MODEL_HARBOR_HF_TOKEN": "hf_test_token"}):
            settings = Settings()
            assert settings.hf_token == "hf_test_token"

    def test_hf_token_validation(self):
        """Test HF token validation."""
        with patch.dict(os.environ, {"MODEL_HARBOR_HF_TOKEN": "invalid_token"}):
            with pytest.raises(ValueError, match="must start with 'hf_'"):
                Settings()

    def test_hf_token_fallback(self):
        """Test HF token fallback to HUGGINGFACE_TOKEN."""
        with patch.dict(os.environ, {"HUGGINGFACE_TOKEN": "hf_fallback_token"}):
            settings = Settings()
            assert settings.hf_token == "hf_fallback_token"

    def test_is_hf_authenticated(self):
        """Test HF authentication check."""
        settings = Settings()
        assert settings.is_hf_authenticated() is False
        
        settings.hf_token = "hf_test_token"
        assert settings.is_hf_authenticated() is True
        
        settings.hf_token = ""
        assert settings.is_hf_authenticated() is False


class TestGetSettings:
    """Test get_settings function."""

    def test_singleton_behavior(self):
        """Test that get_settings returns the same instance."""
        reset_settings()
        
        settings1 = get_settings()
        settings2 = get_settings()
        
        assert settings1 is settings2

    def test_directory_creation(self):
        """Test that get_settings creates directories."""
        reset_settings()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            with patch.dict(os.environ, {"MODEL_HARBOR_MODELS_DIR": str(temp_path)}):
                settings = get_settings()
                
                assert settings.models_dir.exists()
                assert (settings.models_dir / "hf").exists()
                assert (settings.models_dir / "gguf").exists()

    def test_reset_settings(self):
        """Test reset_settings function."""
        settings1 = get_settings()
        reset_settings()
        settings2 = get_settings()
        
        assert settings1 is not settings2
