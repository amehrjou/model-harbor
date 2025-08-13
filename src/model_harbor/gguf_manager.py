"""GGUF file manager for Model Harbor."""

import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from .config import get_settings
from .layout import ModelLayout
from .types import GGUFManifest, ModelInfo
from .utils import (
    calculate_sha256,
    format_bytes,
    get_file_size,
    is_gguf_file,
    sanitize_filename,
)

logger = logging.getLogger(__name__)


class GGUFManager:
    """Manages GGUF files in Model Harbor."""
    
    def __init__(self, settings=None, layout=None):
        self.settings = settings or get_settings()
        self.layout = layout or ModelLayout(settings)
    
    def import_file(
        self,
        source_path: Path,
        filename: Optional[str] = None,
        overwrite: bool = False,
        create_manifest: bool = True,
    ) -> Path:
        """Import a GGUF file into Model Harbor."""
        source_path = Path(source_path)
        
        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")
        
        if not is_gguf_file(source_path):
            raise ValueError(f"File is not a valid GGUF file: {source_path}")
        
        # Determine target filename
        if filename is None:
            filename = source_path.name
        else:
            # Ensure .gguf extension
            if not filename.endswith(".gguf"):
                filename += ".gguf"
        
        # Sanitize filename
        safe_filename = sanitize_filename(filename)
        target_path = self.layout.get_gguf_model_path(safe_filename)
        
        # Check if target already exists
        if target_path.exists() and not overwrite:
            raise FileExistsError(
                f"GGUF file already exists: {target_path}. Use --overwrite to replace."
            )
        
        logger.info(f"Importing GGUF file: {source_path} -> {target_path}")
        
        # Copy the file
        try:
            shutil.copy2(source_path, target_path)
            logger.info(f"Successfully imported {source_path.name}")
        except Exception as e:
            logger.error(f"Failed to copy file: {e}")
            raise
        
        # Create manifest if requested
        if create_manifest and self.settings.create_manifests:
            self._create_manifest(target_path, source_path)
        
        # Create checksums if verification is enabled
        if self.settings.verify_checksums:
            self.layout.create_checksums_file(target_path)
        
        return target_path
    
    def _create_manifest(self, gguf_path: Path, source_path: Optional[Path] = None) -> GGUFManifest:
        """Create a manifest for the GGUF file."""
        file_size = get_file_size(gguf_path)
        file_hash = calculate_sha256(gguf_path)
        
        manifest = GGUFManifest(
            filename=gguf_path.name,
            imported_at=datetime.now(),
            size_bytes=file_size,
            sha256=file_hash,
            source_path=str(source_path) if source_path else None,
            metadata={
                "imported_by": "model-harbor",
                "original_filename": source_path.name if source_path else None,
            },
        )
        
        # Save manifest
        self.layout.save_gguf_manifest(gguf_path, manifest)
        
        return manifest
    
    def list_models(self) -> List[ModelInfo]:
        """List all GGUF models."""
        return self.layout.list_gguf_models()
    
    def get_model_info(self, filename: str) -> Optional[ModelInfo]:
        """Get information about a specific GGUF model."""
        model_path = self.layout.get_gguf_model_path(filename)
        return self.layout.get_model_info(model_path)
    
    def verify_model(self, filename: str) -> bool:
        """Verify a GGUF model's integrity."""
        model_path = self.layout.get_gguf_model_path(filename)
        
        if not model_path.exists():
            logger.error(f"GGUF model not found: {model_path}")
            return False
        
        return self.layout.verify_checksums(model_path)
    
    def remove_model(self, filename: str) -> bool:
        """Remove a GGUF model."""
        model_path = self.layout.get_gguf_model_path(filename)
        
        if not model_path.exists():
            logger.warning(f"GGUF model not found: {model_path}")
            return False
        
        try:
            # Remove the main file
            model_path.unlink()
            
            # Remove associated files
            manifest_path = model_path.with_suffix(model_path.suffix + ".manifest.yaml")
            if manifest_path.exists():
                manifest_path.unlink()
            
            checksums_path = model_path.with_suffix(model_path.suffix + ".SHA256SUMS.txt")
            if checksums_path.exists():
                checksums_path.unlink()
            
            logger.info(f"Removed GGUF model: {filename}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to remove GGUF model {filename}: {e}")
            return False
    
    def create_symlink(self, filename: str, target_path: Path) -> bool:
        """Create a symlink to a GGUF model."""
        model_path = self.layout.get_gguf_model_path(filename)
        
        if not model_path.exists():
            logger.error(f"GGUF model not found: {model_path}")
            return False
        
        from .utils import create_symlink
        return create_symlink(model_path, target_path)
    
    def get_model_size(self, filename: str) -> Optional[int]:
        """Get the size of a GGUF model."""
        model_path = self.layout.get_gguf_model_path(filename)
        
        if not model_path.exists():
            return None
        
        return get_file_size(model_path)
    
    def search_models(self, query: str) -> List[ModelInfo]:
        """Search for GGUF models by name."""
        query = query.lower()
        models = self.list_models()
        
        return [
            model for model in models
            if query in model.name.lower()
        ]
    
    def get_storage_stats(self) -> Dict[str, str]:
        """Get GGUF storage statistics."""
        models = self.list_models()
        total_size = sum(model.size_bytes for model in models)
        
        return {
            "total_models": str(len(models)),
            "total_size_bytes": str(total_size),
            "total_size_human": format_bytes(total_size),
        }
    
    def cleanup_orphaned_files(self) -> int:
        """Remove orphaned manifest and checksum files."""
        cleaned_count = 0
        
        if not self.layout.gguf_dir.exists():
            return cleaned_count
        
        for file_path in self.layout.gguf_dir.iterdir():
            if not file_path.is_file():
                continue
            
            # Check for orphaned manifest files
            if file_path.name.endswith(".manifest.yaml"):
                base_name = file_path.name[:-15]  # Remove .manifest.yaml
                base_path = file_path.with_name(base_name)
                
                if not base_path.exists():
                    try:
                        file_path.unlink()
                        cleaned_count += 1
                        logger.info(f"Removed orphaned manifest: {file_path.name}")
                    except Exception as e:
                        logger.warning(f"Failed to remove {file_path}: {e}")
            
            # Check for orphaned checksum files
            elif file_path.name.endswith(".SHA256SUMS.txt"):
                base_name = file_path.name[:-13]  # Remove .SHA256SUMS.txt
                base_path = file_path.with_name(base_name)
                
                if not base_path.exists():
                    try:
                        file_path.unlink()
                        cleaned_count += 1
                        logger.info(f"Removed orphaned checksums: {file_path.name}")
                    except Exception as e:
                        logger.warning(f"Failed to remove {file_path}: {e}")
        
        return cleaned_count
    
    def validate_gguf_file(self, file_path: Path) -> bool:
        """Validate that a file is a proper GGUF file."""
        if not file_path.exists():
            return False
        
        if not is_gguf_file(file_path):
            return False
        
        # Basic GGUF file validation
        try:
            with open(file_path, "rb") as f:
                # Check for GGUF magic number
                magic = f.read(4)
                if magic != b"GGUF":
                    return False
                
                # Check for valid version
                version = int.from_bytes(f.read(4), byteorder="little")
                if version < 1:
                    return False
                
                return True
                
        except Exception:
            return False
    
    def get_model_metadata(self, filename: str) -> Optional[Dict]:
        """Get metadata for a GGUF model."""
        model_path = self.layout.get_gguf_model_path(filename)
        
        if not model_path.exists():
            return None
        
        # Try to load manifest
        manifest = self.layout._load_gguf_manifest(model_path)
        if manifest:
            return manifest.dict()
        
        # Fallback to basic info
        return {
            "filename": filename,
            "size_bytes": get_file_size(model_path),
            "sha256": calculate_sha256(model_path),
            "imported_at": datetime.fromtimestamp(model_path.stat().st_ctime).isoformat(),
        }
    
    def update_manifest(self, filename: str, metadata: Dict) -> bool:
        """Update metadata for a GGUF model."""
        model_path = self.layout.get_gguf_model_path(filename)
        
        if not model_path.exists():
            logger.error(f"GGUF model not found: {model_path}")
            return False
        
        try:
            # Load existing manifest or create new one
            manifest = self.layout._load_gguf_manifest(model_path)
            if manifest is None:
                manifest = self._create_manifest(model_path)
            
            # Update metadata
            manifest.metadata.update(metadata)
            
            # Save updated manifest
            self.layout.save_gguf_manifest(model_path, manifest)
            
            logger.info(f"Updated manifest for {filename}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update manifest for {filename}: {e}")
            return False
