"""Directory layout management for Model Harbor."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import yaml

from .config import get_settings
from .types import GGUFManifest, HuggingFaceManifest, ModelInfo
from .utils import (
    calculate_sha256,
    ensure_directory,
    format_bytes,
    get_directory_size,
    get_file_size,
    is_gguf_file,
    is_hf_model_directory,
    sanitize_filename,
)
from .config import Settings

logger = logging.getLogger(__name__)


class ModelLayout:
    """Manages the directory layout and organization of models."""
    
    def __init__(self, settings: Settings):
        """Initialize ModelLayout with settings."""
        self.settings = settings
        self.hf_dir = self.settings.get_hf_models_dir()
        self.gguf_dir = self.settings.get_gguf_models_dir()
        self.cache_dir = self.settings.cache_dir
        self.download_cache = self.settings.download_cache
        self.registry_file = self.settings.get_registry_file()
        
        # Backward compatibility
        self.hf_models_dir = self.hf_dir
        self.gguf_models_dir = self.gguf_dir
        
        # Ensure directories exist
        self._ensure_directories()
    
    def _ensure_directories(self) -> None:
        """Ensure all required directories exist."""
        ensure_directory(self.hf_dir)
        ensure_directory(self.gguf_dir)
        self.registry_file.parent.mkdir(parents=True, exist_ok=True)
    
    def get_hf_model_path(self, model_id: str, revision: str) -> Path:
        """Get the path for a Hugging Face model."""
        # Sanitize model_id for filesystem
        safe_model_id = sanitize_filename(model_id.replace("/", "_"))
        model_dir = self.hf_dir / safe_model_id
        revision_dir = model_dir / revision
        
        return revision_dir
    
    def get_gguf_model_path(self, filename: str) -> Path:
        """Get the path for a GGUF model."""
        safe_filename = sanitize_filename(filename)
        return self.gguf_dir / safe_filename
    
    def list_hf_models(self) -> List[ModelInfo]:
        """List all Hugging Face models."""
        models = []
        
        if not self.hf_dir.exists():
            return models
        
        for model_dir in self.hf_dir.iterdir():
            if not model_dir.is_dir():
                continue
            
            # Look for revision directories
            for revision_dir in model_dir.iterdir():
                if not revision_dir.is_dir():
                    continue
                
                # Check if this is a valid HF model
                if not is_hf_model_directory(revision_dir):
                    continue
                
                # Try to load manifest
                manifest = self._load_hf_manifest(revision_dir)
                
                model_info = ModelInfo(
                    name=f"{model_dir.name}/{revision_dir.name}",
                    model_type="hf",
                    path=revision_dir,
                    size_bytes=get_directory_size(revision_dir),
                    created_at=datetime.fromtimestamp(revision_dir.stat().st_ctime),
                    manifest=manifest,
                )
                models.append(model_info)
        
        return models
    
    def list_gguf_models(self) -> List[ModelInfo]:
        """List all GGUF models."""
        models = []
        
        if not self.gguf_dir.exists():
            return models
        
        for file_path in self.gguf_dir.iterdir():
            if not file_path.is_file() or not is_gguf_file(file_path):
                continue
            
            # Try to load manifest
            manifest = self._load_gguf_manifest(file_path)
            
            model_info = ModelInfo(
                name=file_path.name,
                model_type="gguf",
                path=file_path,
                size_bytes=get_file_size(file_path),
                created_at=datetime.fromtimestamp(file_path.stat().st_ctime),
                manifest=manifest,
            )
            models.append(model_info)
        
        return models
    
    def list_all_models(self) -> List[ModelInfo]:
        """List all models (both HF and GGUF)."""
        hf_models = self.list_hf_models()
        gguf_models = self.list_gguf_models()
        return hf_models + gguf_models
    
    def get_model_info(self, model_path: Union[str, Path]) -> Optional[ModelInfo]:
        """Get information about a specific model."""
        model_path = Path(model_path)
        
        if not model_path.exists():
            return None
        
        if model_path.is_file() and is_gguf_file(model_path):
            manifest = self._load_gguf_manifest(model_path)
            return ModelInfo(
                name=model_path.name,
                model_type="gguf",
                path=model_path,
                size_bytes=get_file_size(model_path),
                created_at=datetime.fromtimestamp(model_path.stat().st_ctime),
                manifest=manifest,
            )
        elif model_path.is_dir() and is_hf_model_directory(model_path):
            manifest = self._load_hf_manifest(model_path)
            return ModelInfo(
                name=model_path.name,
                model_type="hf",
                path=model_path,
                size_bytes=get_directory_size(model_path),
                created_at=datetime.fromtimestamp(model_path.stat().st_ctime),
                manifest=manifest,
            )
        
        return None
    
    def save_hf_manifest(self, model_path: Path, manifest: HuggingFaceManifest) -> None:
        """Save Hugging Face manifest."""
        manifest_path = model_path / "manifest.yaml"
        
        with open(manifest_path, "w", encoding="utf-8") as f:
            yaml.dump(manifest.dict(), f, default_flow_style=False, sort_keys=False)
        
        logger.debug(f"Saved HF manifest to {manifest_path}")
    
    def save_gguf_manifest(self, model_path: Path, manifest: GGUFManifest) -> None:
        """Save GGUF manifest."""
        manifest_path = model_path.with_suffix(model_path.suffix + ".manifest.yaml")
        
        with open(manifest_path, "w", encoding="utf-8") as f:
            yaml.dump(manifest.dict(), f, default_flow_style=False, sort_keys=False)
        
        logger.debug(f"Saved GGUF manifest to {manifest_path}")
    
    def _load_hf_manifest(self, model_path: Path) -> Optional[HuggingFaceManifest]:
        """Load Hugging Face manifest."""
        manifest_path = model_path / "manifest.yaml"
        
        if not manifest_path.exists():
            return None
        
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                return HuggingFaceManifest(**data)
        except Exception as e:
            logger.warning(f"Failed to load HF manifest from {manifest_path}: {e}")
            return None
    
    def _load_gguf_manifest(self, model_path: Path) -> Optional[GGUFManifest]:
        """Load GGUF manifest."""
        manifest_path = model_path.with_suffix(model_path.suffix + ".manifest.yaml")
        
        if not manifest_path.exists():
            return None
        
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                return GGUFManifest(**data)
        except Exception as e:
            logger.warning(f"Failed to load GGUF manifest from {manifest_path}: {e}")
            return None
    
    def create_checksums_file(self, model_path: Path) -> Path:
        """Create SHA256SUMS.txt file for a model."""
        checksums_path = model_path.with_suffix(model_path.suffix + ".SHA256SUMS.txt")
        
        if model_path.is_file():
            # Single file
            sha256 = calculate_sha256(model_path)
            with open(checksums_path, "w", encoding="utf-8") as f:
                f.write(f"{sha256}  {model_path.name}\n")
        else:
            # Directory (for HF models)
            checksums = []
            for file_path in sorted(model_path.rglob("*")):
                if file_path.is_file() and file_path.name != "manifest.yaml":
                    relative_path = file_path.relative_to(model_path)
                    sha256 = calculate_sha256(file_path)
                    checksums.append(f"{sha256}  {relative_path}")
            
            with open(checksums_path, "w", encoding="utf-8") as f:
                f.write("\n".join(checksums) + "\n")
        
        logger.debug(f"Created checksums file: {checksums_path}")
        return checksums_path
    
    def verify_checksums(self, model_path: Path) -> bool:
        """Verify checksums for a model."""
        checksums_path = model_path.with_suffix(model_path.suffix + ".SHA256SUMS.txt")
        
        if not checksums_path.exists():
            logger.warning(f"No checksums file found: {checksums_path}")
            return False
        
        try:
            with open(checksums_path, "r", encoding="utf-8") as f:
                checksums = f.read().strip().split("\n")
            
            for line in checksums:
                if not line.strip():
                    continue
                
                parts = line.split("  ", 1)
                if len(parts) != 2:
                    logger.warning(f"Invalid checksum line: {line}")
                    continue
                
                expected_sha256, file_path = parts
                full_path = model_path / file_path if model_path.is_dir() else model_path
                
                if not full_path.exists():
                    logger.error(f"File not found: {full_path}")
                    return False
                
                actual_sha256 = calculate_sha256(full_path)
                if actual_sha256 != expected_sha256:
                    logger.error(f"Checksum mismatch for {file_path}")
                    return False
            
            logger.info(f"Checksums verified for {model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to verify checksums for {model_path}: {e}")
            return False
    
    def get_storage_stats(self) -> Dict[str, Union[int, str]]:
        """Get storage statistics."""
        total_size = 0
        hf_count = 0
        gguf_count = 0
        
        # Count HF models
        hf_models = self.list_hf_models()
        hf_count = len(hf_models)
        total_size += sum(model.size_bytes for model in hf_models)
        
        # Count GGUF models
        gguf_models = self.list_gguf_models()
        gguf_count = len(gguf_models)
        total_size += sum(model.size_bytes for model in gguf_models)
        
        return {
            "total_size_bytes": total_size,
            "total_size_human": format_bytes(total_size),
            "hf_models_count": hf_count,
            "gguf_models_count": gguf_count,
            "total_models_count": hf_count + gguf_count,
        }
    
    def cleanup_empty_directories(self) -> int:
        """Remove empty directories and return count of removed directories."""
        removed_count = 0
        
        # Clean up HF directory
        if self.hf_dir.exists():
            for model_dir in self.hf_dir.iterdir():
                if model_dir.is_dir():
                    # Remove empty revision directories
                    for revision_dir in list(model_dir.iterdir()):
                        if revision_dir.is_dir() and not any(revision_dir.iterdir()):
                            revision_dir.rmdir()
                            removed_count += 1
                    
                    # Remove empty model directories
                    if not any(model_dir.iterdir()):
                        model_dir.rmdir()
                        removed_count += 1
        
        return removed_count
