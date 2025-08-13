"""Hugging Face model downloader and manager."""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Any

from huggingface_hub import HfApi, snapshot_download, hf_hub_download
from huggingface_hub.utils import LocalEntryNotFoundError

from .config import get_settings
from .layout import ModelLayout
from .types import HuggingFaceManifest, ModelFile, ModelInfo, DownloadProgress
from .utils import (
    calculate_sha256,
    create_progress_callback,
    format_bytes,
    get_default_progress,
    get_file_size,
    is_hf_model_directory,
    ensure_directory,
)

logger = logging.getLogger(__name__)


class HuggingFaceDownloader:
    """Download and manage Hugging Face models."""
    
    def __init__(self):
        self.settings = get_settings()
        self.api = HfApi()
    
    def download_model(
        self,
        model_id: str,
        revision: Optional[str] = None,
        allow_patterns: Optional[List[str]] = None,
        ignore_patterns: Optional[List[str]] = None,
        progress_callback: Optional[DownloadProgress] = None
    ) -> Optional[Path]:
        """
        Download a Hugging Face model.
        
        Args:
            model_id: Hugging Face model identifier
            revision: Git revision (commit SHA) to download
            allow_patterns: Patterns to include in download
            ignore_patterns: Patterns to exclude from download
            progress_callback: Callback for download progress
            
        Returns:
            Path to downloaded model directory or None if failed
        """
        try:
            # Prepare download directory
            model_dir = self._get_model_path(model_id, revision)
            ensure_directory(model_dir)
            
            # Set up authentication
            token = self.settings.hf_token
            if not token:
                logger.warning("No Hugging Face token provided. Some models may not be accessible.")
            
            # Download parameters
            download_params = {
                "repo_id": model_id,
                "local_dir": str(model_dir),
                "local_dir_use_symlinks": False,
                "resume_download": True,
                "allow_patterns": allow_patterns,
                "ignore_patterns": ignore_patterns,
                "token": token,
            }
            
            if revision:
                download_params["revision"] = revision
                logger.info(f"Downloading {model_id} at revision {revision}")
            else:
                logger.info(f"Downloading {model_id} (latest)")
            
            # Set up progress callback
            if progress_callback:
                download_params["tqdm_class"] = create_progress_callback(progress_callback)
            
            # Download the model
            snapshot_download(**download_params)
            
            # Create manifest
            manifest = self._create_manifest(model_id, revision, model_dir)
            self._save_manifest(manifest, model_dir)
            
            # Verify download if enabled
            if self.settings.verify_downloads:
                if self.verify_model(model_dir):
                    logger.info(f"Model {model_id} downloaded and verified successfully")
                else:
                    logger.error(f"Model {model_id} verification failed")
                    return None
            else:
                logger.info(f"Model {model_id} downloaded successfully")
            
            return model_dir
            
        except Exception as e:
            logger.error(f"Failed to download model {model_id}: {e}")
            return None
    
    def list_models(self) -> List[ModelInfo]:
        """List all downloaded Hugging Face models."""
        models = []
        hf_dir = self.settings.get_hf_models_dir()
        
        if not hf_dir.exists():
            return models
        
        for model_dir in hf_dir.iterdir():
            if model_dir.is_dir():
                manifest = self._load_manifest(model_dir)
                if manifest:
                    models.append(ModelInfo(
                        name=manifest.model_id,
                        path=model_dir,
                        size=self._get_directory_size(model_dir),
                        type="huggingface",
                        revision=manifest.revision,
                        downloaded_at=manifest.downloaded_at,
                        checksum=manifest.checksum
                    ))
        
        return models
    
    def get_model_info(self, model_id: str, revision: Optional[str] = None) -> Optional[ModelInfo]:
        """Get information about a specific model."""
        model_dir = self._get_model_path(model_id, revision)
        
        if not model_dir.exists():
            return None
        
        manifest = self._load_manifest(model_dir)
        if not manifest:
            return None
        
        return ModelInfo(
            name=manifest.model_id,
            path=model_dir,
            size=self._get_directory_size(model_dir),
            type="huggingface",
            revision=manifest.revision,
            downloaded_at=manifest.downloaded_at,
            checksum=manifest.checksum
        )
    
    def verify_model(self, model_path: Path) -> bool:
        """Verify a downloaded model's integrity."""
        try:
            manifest = self._load_manifest(model_path)
            if not manifest:
                logger.error(f"No manifest found for {model_path}")
                return False
            
            # Calculate current checksum
            current_checksum = calculate_sha256(model_path)
            
            if current_checksum != manifest.checksum:
                logger.error(f"Checksum mismatch for {model_path}")
                logger.error(f"Expected: {manifest.checksum}")
                logger.error(f"Got: {current_checksum}")
                return False
            
            logger.info(f"Model {model_path.name} verification passed")
            return True
            
        except Exception as e:
            logger.error(f"Failed to verify model {model_path}: {e}")
            return False
    
    def remove_model(self, model_id: str, revision: Optional[str] = None) -> bool:
        """Remove a downloaded model."""
        try:
            model_dir = self._get_model_path(model_id, revision)
            
            if not model_dir.exists():
                logger.warning(f"Model directory {model_dir} does not exist")
                return False
            
            # Remove the directory
            import shutil
            shutil.rmtree(model_dir)
            logger.info(f"Removed model {model_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to remove model {model_id}: {e}")
            return False
    
    def create_symlink(self, model_id: str, target_path: Path, revision: Optional[str] = None) -> bool:
        """Create a symlink to a model."""
        try:
            model_dir = self._get_model_path(model_id, revision)
            
            if not model_dir.exists():
                logger.error(f"Model {model_id} not found")
                return False
            
            # Create symlink
            if target_path.exists():
                if target_path.is_symlink():
                    target_path.unlink()
                else:
                    logger.error(f"Target path {target_path} already exists and is not a symlink")
                    return False
            
            target_path.symlink_to(model_dir, target_is_directory=True)
            logger.info(f"Created symlink: {target_path} -> {model_dir}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create symlink for {model_id}: {e}")
            return False
    
    def _get_model_path(self, model_id: str, revision: Optional[str] = None) -> Path:
        """Get the local path for a model."""
        hf_dir = self.settings.get_hf_models_dir()
        
        # Sanitize model ID for filesystem
        safe_model_id = model_id.replace("/", "_")
        
        if revision:
            return hf_dir / f"{safe_model_id}_{revision[:8]}"
        else:
            return hf_dir / safe_model_id
    
    def _create_manifest(self, model_id: str, revision: Optional[str], model_dir: Path) -> HuggingFaceManifest:
        """Create a manifest for a downloaded model."""
        from datetime import datetime
        
        return HuggingFaceManifest(
            model_id=model_id,
            revision=revision,
            downloaded_at=datetime.utcnow(),
            checksum=calculate_sha256(model_dir),
            files=self._list_model_files(model_dir)
        )
    
    def _save_manifest(self, manifest: HuggingFaceManifest, model_dir: Path) -> None:
        """Save manifest to model directory."""
        import yaml
        
        manifest_path = model_dir / "manifest.yaml"
        with open(manifest_path, 'w') as f:
            yaml.dump(manifest.dict(), f, default_flow_style=False)
    
    def _load_manifest(self, model_dir: Path) -> Optional[HuggingFaceManifest]:
        """Load manifest from model directory."""
        import yaml
        
        manifest_path = model_dir / "manifest.yaml"
        if not manifest_path.exists():
            return None
        
        try:
            with open(manifest_path, 'r') as f:
                data = yaml.safe_load(f)
                return HuggingFaceManifest(**data)
        except Exception as e:
            logger.error(f"Failed to load manifest from {manifest_path}: {e}")
            return None
    
    def _list_model_files(self, model_dir: Path) -> List[str]:
        """List all files in a model directory."""
        files = []
        for file_path in model_dir.rglob("*"):
            if file_path.is_file():
                files.append(str(file_path.relative_to(model_dir)))
        return sorted(files)
    
    def _get_directory_size(self, directory: Path) -> int:
        """Calculate the size of a directory."""
        total_size = 0
        for file_path in directory.rglob("*"):
            if file_path.is_file():
                total_size += file_path.stat().st_size
        return total_size
    
    def get_model_size(self, model_id: str, revision: str) -> Optional[int]:
        """Get the size of a model on Hugging Face Hub."""
        try:
            model_info = self.api.model_info(model_id, revision=revision)
            return model_info.safetensors_files_size or model_info.pytorch_files_size
        except Exception as e:
            logger.warning(f"Failed to get size for {model_id}@{revision}: {e}")
            return None
    
    def search_models(self, query: str, limit: int = 10) -> List[Dict]:
        """Search for models on Hugging Face Hub."""
        try:
            models = self.api.list_models(search=query, limit=limit)
            return [
                {
                    "id": model.id,
                    "author": model.author,
                    "downloads": model.downloads,
                    "likes": model.likes,
                    "tags": model.tags,
                }
                for model in models
            ]
        except Exception as e:
            logger.error(f"Failed to search models: {e}")
            return []
    
    def get_model_revisions(self, model_id: str) -> List[str]:
        """Get available revisions for a model."""
        try:
            refs = self.api.list_repo_refs(model_id)
            revisions = []
            
            # Add main branch
            revisions.append("main")
            
            # Add tags
            for tag in refs.tags:
                revisions.append(tag.name)
            
            # Add commits (limit to recent ones)
            for commit in refs.commits[:10]:  # Limit to 10 recent commits
                revisions.append(commit.commit_id)
            
            return sorted(revisions)
        except Exception as e:
            logger.warning(f"Failed to get revisions for {model_id}: {e}")
            return ["main"]
    
    def get_download_stats(self) -> Dict[str, int]:
        """Get download statistics."""
        models = self.list_models()
        total_size = sum(model.size_bytes for model in models)
        
        return {
            "total_models": len(models),
            "total_size_bytes": total_size,
            "total_size_human": format_bytes(total_size),
        }
    
    def cleanup_incomplete_downloads(self) -> int:
        """Remove incomplete downloads."""
        cleaned_count = 0
        
        for model_dir in self.settings.get_hf_models_dir().iterdir():
            if not model_dir.is_dir():
                continue
            
            for revision_dir in model_dir.iterdir():
                if not revision_dir.is_dir():
                    continue
                
                # Check if this is an incomplete download
                if not is_hf_model_directory(revision_dir):
                    try:
                        import shutil
                        shutil.rmtree(revision_dir)
                        cleaned_count += 1
                        logger.info(f"Cleaned incomplete download: {revision_dir}")
                    except Exception as e:
                        logger.warning(f"Failed to clean {revision_dir}: {e}")
        
        return cleaned_count
