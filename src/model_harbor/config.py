"""Configuration management for Model Harbor."""

import os
import logging
from pathlib import Path
from typing import Optional
from pydantic import Field, validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Global settings instance
_settings = None


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="MODEL_HARBOR_",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Base directories
    models_dir: Path = Field(
        default=Path.home() / "Models",
        description="Base directory for storing models"
    )
    cache_dir: Path = Field(
        default=Path.home() / ".cache" / "model-harbor",
        description="Cache directory for downloads and temporary files"
    )
    
    # Download settings
    download_cache: Path = Field(
        default=Path.home() / ".cache" / "model-harbor" / "downloads",
        description="Directory for caching downloads"
    )
    max_concurrent_downloads: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum concurrent downloads"
    )
    chunk_size: int = Field(
        default=8192,
        ge=1024,
        le=65536,
        description="Download chunk size in bytes"
    )
    
    # Verification settings
    verify_downloads: bool = Field(
        default=True,
        description="Verify downloaded files with checksums"
    )
    verify_on_startup: bool = Field(
        default=False,
        description="Verify all models on startup"
    )
    
    # Logging settings
    log_level: str = Field(
        default="INFO",
        description="Logging level"
    )
    log_file: Optional[Path] = Field(
        default=None,
        description="Log file path (optional)"
    )
    
    # Hugging Face settings
    hf_token: Optional[str] = Field(
        default=None,
        description="Hugging Face API token for authenticated downloads"
    )
    hf_use_accelerated_downloads: bool = Field(
        default=True,
        description="Use accelerated downloads with hf_transfer when available"
    )
    hf_trust_remote_code: bool = Field(
        default=False,
        description="Trust remote code when downloading models"
    )
    
    @validator("log_level")
    def validate_log_level(cls, v):
        """Validate log level."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"Invalid log level: {v}. Must be one of {valid_levels}")
        return v.upper()
    
    @validator("hf_token", pre=True)
    def validate_hf_token(cls, v):
        """Validate Hugging Face token format and support multiple env var names."""
        # Support both HUGGINGFACE_TOKEN and MODEL_HARBOR_HF_TOKEN
        if v is None:
            # Check for HUGGINGFACE_TOKEN if MODEL_HARBOR_HF_TOKEN is not set
            import os
            v = os.environ.get("HUGGINGFACE_TOKEN")
        
        if v is not None:
            if not v.startswith("hf_"):
                raise ValueError("Hugging Face token must start with 'hf_'")
            if len(v) < 10:
                raise ValueError("Hugging Face token appears to be too short")
        return v
    
    def expand_paths(self) -> None:
        """Expand user paths and environment variables."""
        self.models_dir = Path(self.models_dir).expanduser().resolve()
        self.cache_dir = Path(self.cache_dir).expanduser().resolve()
        self.download_cache = Path(self.download_cache).expanduser().resolve()
        if self.log_file:
            self.log_file = Path(self.log_file).expanduser().resolve()
    
    def ensure_directories(self) -> None:
        """Ensure all required directories exist."""
        directories = [
            self.models_dir,
            self.cache_dir,
            self.download_cache,
            self.get_hf_models_dir(),
            self.get_gguf_models_dir(),
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {directory}")
    
    def get_hf_models_dir(self) -> Path:
        """Get Hugging Face models directory."""
        return self.models_dir / "hf"
    
    def get_gguf_models_dir(self) -> Path:
        """Get GGUF models directory."""
        return self.models_dir / "gguf"
    
    def get_config_dir(self) -> Path:
        """Get configuration directory."""
        return Path.home() / ".config" / "model-harbor"
    
    def get_registry_file(self) -> Path:
        """Get registry file path."""
        return self.get_config_dir() / "registry.yaml"
    
    def is_hf_authenticated(self) -> bool:
        """Check if Hugging Face authentication is configured."""
        return self.hf_token is not None and len(self.hf_token) > 0


def get_settings() -> Settings:
    """Get or create settings singleton."""
    global _settings
    
    if _settings is None:
        # Load .env file if it exists (this will pick up environment variables)
        load_dotenv()
        
        _settings = Settings()
        _settings.expand_paths()
        _settings.ensure_directories()
        
        # Log authentication status
        if _settings.is_hf_authenticated():
            logger.info("Hugging Face authentication configured")
        else:
            logger.warning("Hugging Face authentication not configured. Some models may not be accessible.")
    
    return _settings


def reset_settings() -> None:
    """Reset settings singleton (mainly for testing)."""
    global _settings
    _settings = None
