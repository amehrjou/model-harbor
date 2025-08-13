"""Utility functions for Model Harbor."""

import hashlib
import logging
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional, Union

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .types import DownloadProgress

# Global console instance
console = Console()


def setup_logging(level: str = "INFO", log_file: Optional[Path] = None) -> logging.Logger:
    """Set up logging configuration."""
    logger = logging.getLogger("model_harbor")
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level.upper()))
    
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def calculate_sha256(file_path: Union[str, Path], chunk_size: int = 8192) -> str:
    """Calculate SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256_hash.update(chunk)
    
    return sha256_hash.hexdigest()


def format_bytes(bytes_value: int) -> str:
    """Format bytes into human-readable string."""
    if bytes_value == 0:
        return "0 B"
    
    size_names = ["B", "KB", "MB", "GB", "TB", "PB"]
    i = 0
    while bytes_value >= 1024 and i < len(size_names) - 1:
        bytes_value /= 1024.0
        i += 1
    
    return f"{bytes_value:.1f} {size_names[i]}"


def format_duration(seconds: float) -> str:
    """Format duration in seconds to human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.0f}s"
    else:
        hours = int(seconds // 3600)
        remaining_minutes = int((seconds % 3600) // 60)
        return f"{hours}h {remaining_minutes}m"


def get_file_size(file_path: Union[str, Path]) -> int:
    """Get file size in bytes."""
    return Path(file_path).stat().st_size


def get_directory_size(directory: Union[str, Path]) -> int:
    """Get total size of directory in bytes."""
    total_size = 0
    directory = Path(directory)
    
    for file_path in directory.rglob("*"):
        if file_path.is_file():
            total_size += file_path.stat().st_size
    
    return total_size


def safe_remove(path: Union[str, Path]) -> bool:
    """Safely remove a file or directory."""
    try:
        path = Path(path)
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
        return True
    except (OSError, PermissionError) as e:
        logging.warning(f"Failed to remove {path}: {e}")
        return False


def create_symlink(target: Union[str, Path], link_path: Union[str, Path]) -> bool:
    """Create a symbolic link."""
    try:
        target = Path(target).resolve()
        link_path = Path(link_path)
        
        # Remove existing link if it exists
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        
        # Create parent directories if needed
        link_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create symlink
        link_path.symlink_to(target)
        return True
    except (OSError, PermissionError) as e:
        logging.error(f"Failed to create symlink {link_path} -> {target}: {e}")
        return False


def parse_duration(duration_str: str) -> timedelta:
    """Parse duration string (e.g., '30d', '2w', '1h') into timedelta."""
    duration_str = duration_str.lower().strip()
    
    if duration_str.endswith("d"):
        try:
            days = int(duration_str[:-1])
            return timedelta(days=days)
        except ValueError:
            raise ValueError(f"Invalid duration format: {duration_str}")
    elif duration_str.endswith("w"):
        try:
            weeks = int(duration_str[:-1])
            return timedelta(weeks=weeks)
        except ValueError:
            raise ValueError(f"Invalid duration format: {duration_str}")
    elif duration_str.endswith("h"):
        try:
            hours = int(duration_str[:-1])
            return timedelta(hours=hours)
        except ValueError:
            raise ValueError(f"Invalid duration format: {duration_str}")
    elif duration_str.endswith("m"):
        try:
            minutes = int(duration_str[:-1])
            return timedelta(minutes=minutes)
        except ValueError:
            raise ValueError(f"Invalid duration format: {duration_str}")
    else:
        # Try to parse as number of days
        try:
            days = int(duration_str)
            return timedelta(days=days)
        except ValueError:
            raise ValueError(f"Invalid duration format: {duration_str}")


def sanitize_filename(filename: str) -> str:
    """Sanitize filename for safe filesystem usage."""
    # Replace problematic characters
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, "_")
    
    # Remove leading/trailing spaces and dots
    filename = filename.strip(" .")
    
    # Ensure filename is not empty
    if not filename:
        filename = "unnamed"
    
    return filename


def is_gguf_file(file_path: Union[str, Path]) -> bool:
    """Check if file is a GGUF file."""
    return Path(file_path).suffix.lower() == ".gguf"


def is_hf_model_directory(directory: Union[str, Path]) -> bool:
    """Check if directory contains a Hugging Face model."""
    directory = Path(directory)
    
    # Check for common HF model files
    hf_files = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    model_files = ["pytorch_model.bin", "model.safetensors", "flax_model.msgpack"]
    
    has_config = any((directory / f).exists() for f in hf_files)
    has_model = any((directory / f).exists() for f in model_files)
    
    return has_config and has_model


def create_progress_callback(
    progress: Progress, task_id: int
) -> Callable[[DownloadProgress], None]:
    """Create a progress callback function for downloads."""
    
    def callback(progress_data: DownloadProgress) -> None:
        progress.update(
            task_id,
            completed=progress_data.downloaded_bytes,
            total=progress_data.total_bytes,
            description=f"Downloading {progress_data.filename}",
        )
    
    return callback


def get_default_progress() -> Progress:
    """Get a default progress bar instance."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    )


def confirm_action(prompt: str, default: bool = False) -> bool:
    """Ask user for confirmation."""
    while True:
        response = input(f"{prompt} ({'Y/n' if default else 'y/N'}): ").strip().lower()
        if not response:
            return default
        if response in ("y", "yes"):
            return True
        if response in ("n", "no"):
            return False
        print("Please enter 'y' or 'n'.")


def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure directory exists and return Path object."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_relative_path(path: Union[str, Path], base: Union[str, Path]) -> str:
    """Get relative path from base directory."""
    try:
        return str(Path(path).relative_to(Path(base)))
    except ValueError:
        return str(Path(path))


def is_subpath(path: Union[str, Path], base: Union[str, Path]) -> bool:
    """Check if path is a subpath of base directory."""
    try:
        Path(path).relative_to(Path(base))
        return True
    except ValueError:
        return False
