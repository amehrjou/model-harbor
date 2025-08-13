"""Type definitions and Pydantic models for Model Harbor."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, validator


class ModelFile(BaseModel):
    """Represents a file within a model."""
    
    path: str = Field(..., description="Relative path within the model")
    size: int = Field(..., description="File size in bytes")
    sha256: str = Field(..., description="SHA256 hash of the file")
    
    @validator("sha256")
    def validate_sha256(cls, v: str) -> str:
        """Validate SHA256 hash format."""
        if not v or len(v) != 64 or not all(c in "0123456789abcdef" for c in v.lower()):
            raise ValueError("SHA256 must be a 64-character hexadecimal string")
        return v.lower()


class HuggingFaceManifest(BaseModel):
    """Manifest for Hugging Face models."""
    
    model_id: str = Field(..., description="Hugging Face model ID")
    revision: str = Field(..., description="Git commit SHA or branch/tag")
    downloaded_at: datetime = Field(..., description="When the model was downloaded")
    size_bytes: int = Field(..., description="Total size of all files")
    files: List[ModelFile] = Field(default_factory=list, description="List of model files")
    config: Dict[str, Any] = Field(default_factory=dict, description="Model configuration")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
        }


class GGUFManifest(BaseModel):
    """Manifest for GGUF files."""
    
    filename: str = Field(..., description="GGUF filename")
    imported_at: datetime = Field(..., description="When the file was imported")
    size_bytes: int = Field(..., description="File size in bytes")
    sha256: str = Field(..., description="SHA256 hash of the file")
    source_path: Optional[str] = Field(None, description="Original source path")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    @validator("sha256")
    def validate_sha256(cls, v: str) -> str:
        """Validate SHA256 hash format."""
        if not v or len(v) != 64 or not all(c in "0123456789abcdef" for c in v.lower()):
            raise ValueError("SHA256 must be a 64-character hexadecimal string")
        return v.lower()


class RegistryEntry(BaseModel):
    """Entry in the model registry."""
    
    alias: str = Field(..., description="Short alias for the model")
    model_id: str = Field(..., description="Full model identifier")
    model_type: str = Field(..., description="Type: 'hf' or 'gguf'")
    description: Optional[str] = Field(None, description="Optional description")
    created_at: datetime = Field(default_factory=datetime.now, description="When alias was created")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
        }


class DownloadProgress(BaseModel):
    """Download progress information."""
    
    filename: str
    downloaded_bytes: int
    total_bytes: int
    percentage: float
    speed: Optional[float] = None  # bytes per second
    eta: Optional[float] = None  # estimated time remaining in seconds


class ModelInfo(BaseModel):
    """Information about a model."""
    
    name: str = Field(..., description="Model name")
    model_type: str = Field(..., description="Type: 'hf' or 'gguf'")
    path: Path = Field(..., description="Path to the model")
    size_bytes: int = Field(..., description="Total size in bytes")
    created_at: datetime = Field(..., description="When the model was created")
    manifest: Optional[Union[HuggingFaceManifest, GGUFManifest]] = Field(
        None, description="Model manifest if available"
    )
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
            Path: str,
        }


class PruneOptions(BaseModel):
    """Options for pruning models."""
    
    older_than_days: Optional[int] = Field(None, description="Remove models older than N days")
    size_limit_gb: Optional[float] = Field(None, description="Keep total size under N GB")
    dry_run: bool = Field(False, description="Show what would be removed without actually removing")
    interactive: bool = Field(True, description="Ask for confirmation before removing")
    
    @validator("size_limit_gb")
    def validate_size_limit(cls, v: Optional[float]) -> Optional[float]:
        """Validate size limit is positive."""
        if v is not None and v <= 0:
            raise ValueError("Size limit must be positive")
        return v


# Type aliases for convenience
ModelPath = Union[str, Path]
ModelIdentifier = Union[str, Path]
