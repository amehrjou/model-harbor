"""Tests for utility functions."""

import tempfile
from datetime import timedelta
from pathlib import Path

import pytest

from model_harbor.utils import (
    calculate_sha256,
    format_bytes,
    format_duration,
    get_file_size,
    is_gguf_file,
    parse_duration,
    sanitize_filename,
)


class TestFormatBytes:
    """Test format_bytes function."""
    
    def test_zero_bytes(self):
        """Test formatting zero bytes."""
        assert format_bytes(0) == "0 B"
    
    def test_bytes(self):
        """Test formatting bytes."""
        assert format_bytes(1023) == "1023.0 B"
    
    def test_kilobytes(self):
        """Test formatting kilobytes."""
        assert format_bytes(1024) == "1.0 KB"
        assert format_bytes(1536) == "1.5 KB"
    
    def test_megabytes(self):
        """Test formatting megabytes."""
        assert format_bytes(1024 * 1024) == "1.0 MB"
        assert format_bytes(2.5 * 1024 * 1024) == "2.5 MB"
    
    def test_gigabytes(self):
        """Test formatting gigabytes."""
        assert format_bytes(1024 * 1024 * 1024) == "1.0 GB"
        assert format_bytes(13.8 * 1024 * 1024 * 1024) == "13.8 GB"


class TestFormatDuration:
    """Test format_duration function."""
    
    def test_seconds(self):
        """Test formatting seconds."""
        assert format_duration(30.5) == "30.5s"
        assert format_duration(59.9) == "59.9s"
    
    def test_minutes(self):
        """Test formatting minutes."""
        assert format_duration(60) == "1m 0s"
        assert format_duration(125) == "2m 5s"
    
    def test_hours(self):
        """Test formatting hours."""
        assert format_duration(3600) == "1h 0m"
        assert format_duration(7325) == "2h 2m"


class TestParseDuration:
    """Test parse_duration function."""
    
    def test_days(self):
        """Test parsing days."""
        assert parse_duration("30d") == timedelta(days=30)
        assert parse_duration("1d") == timedelta(days=1)
    
    def test_weeks(self):
        """Test parsing weeks."""
        assert parse_duration("2w") == timedelta(weeks=2)
        assert parse_duration("1w") == timedelta(weeks=1)
    
    def test_hours(self):
        """Test parsing hours."""
        assert parse_duration("24h") == timedelta(hours=24)
        assert parse_duration("1h") == timedelta(hours=1)
    
    def test_minutes(self):
        """Test parsing minutes."""
        assert parse_duration("60m") == timedelta(minutes=60)
        assert parse_duration("30m") == timedelta(minutes=30)
    
    def test_numeric_days(self):
        """Test parsing numeric days."""
        assert parse_duration("7") == timedelta(days=7)
        assert parse_duration("30") == timedelta(days=30)
    
    def test_invalid_format(self):
        """Test invalid duration format."""
        with pytest.raises(ValueError, match="Invalid duration format"):
            parse_duration("invalid")


class TestSanitizeFilename:
    """Test sanitize_filename function."""
    
    def test_valid_filename(self):
        """Test valid filename remains unchanged."""
        assert sanitize_filename("model.gguf") == "model.gguf"
        assert sanitize_filename("my_model") == "my_model"
    
    def test_invalid_characters(self):
        """Test invalid characters are replaced."""
        assert sanitize_filename("model<>:\"/\\|?*.gguf") == "model_________.gguf"
        assert sanitize_filename("file with spaces") == "file with spaces"
    
    def test_leading_trailing_spaces(self):
        """Test leading and trailing spaces are removed."""
        assert sanitize_filename("  model.gguf  ") == "model.gguf"
        assert sanitize_filename("  ") == "unnamed"
    
    def test_empty_filename(self):
        """Test empty filename becomes 'unnamed'."""
        assert sanitize_filename("") == "unnamed"
        assert sanitize_filename(".") == "unnamed"


class TestIsGgufFile:
    """Test is_gguf_file function."""
    
    def test_gguf_files(self):
        """Test GGUF file detection."""
        assert is_gguf_file("model.gguf") is True
        assert is_gguf_file("my_model.gguf") is True
        assert is_gguf_file(Path("model.gguf")) is True
    
    def test_non_gguf_files(self):
        """Test non-GGUF file detection."""
        assert is_gguf_file("model.bin") is False
        assert is_gguf_file("model.safetensors") is False
        assert is_gguf_file("model") is False
        assert is_gguf_file("model.gguf.txt") is False
    
    def test_case_insensitive(self):
        """Test case insensitive detection."""
        assert is_gguf_file("model.GGUF") is True
        assert is_gguf_file("model.GgUf") is True


class TestCalculateSha256:
    """Test calculate_sha256 function."""
    
    def test_file_hash(self):
        """Test SHA256 calculation for a file."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("test content")
            f.flush()
            
            hash_value = calculate_sha256(f.name)
            assert len(hash_value) == 64
            assert all(c in "0123456789abcdef" for c in hash_value)
            
            # Clean up
            Path(f.name).unlink()
    
    def test_empty_file(self):
        """Test SHA256 calculation for empty file."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            hash_value = calculate_sha256(f.name)
            # Empty file SHA256
            expected = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            assert hash_value == expected
            
            # Clean up
            Path(f.name).unlink()


class TestGetFileSize:
    """Test get_file_size function."""
    
    def test_file_size(self):
        """Test getting file size."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
            f.write("test content")
            f.flush()
            
            size = get_file_size(f.name)
            assert size == len("test content")
            
            # Clean up
            Path(f.name).unlink()
    
    def test_empty_file(self):
        """Test getting size of empty file."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            size = get_file_size(f.name)
            assert size == 0
            
            # Clean up
            Path(f.name).unlink()
    
    def test_nonexistent_file(self):
        """Test getting size of nonexistent file."""
        with pytest.raises(FileNotFoundError):
            get_file_size("nonexistent_file.txt")
