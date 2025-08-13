"""Model registry for managing aliases and shortcuts."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .config import get_settings
from .types import RegistryEntry
from .config import Settings

logger = logging.getLogger(__name__)


class Registry:
    """Manages model aliases and shortcuts."""
    
    def __init__(self, settings: Settings):
        """Initialize Registry with settings."""
        self.settings = settings
        self.registry_file = self.settings.get_registry_file()
        self._entries: Dict[str, RegistryEntry] = {}
        self._load_registry()
    
    def _load_registry(self) -> None:
        """Load registry from file."""
        if not self.registry_file.exists():
            logger.debug(f"Registry file does not exist: {self.registry_file}")
            return
        
        try:
            with open(self.registry_file, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            
            entries = data.get("entries", [])
            for entry_data in entries:
                entry = RegistryEntry(**entry_data)
                self._entries[entry.alias] = entry
            
            logger.debug(f"Loaded {len(self._entries)} registry entries")
            
        except Exception as e:
            logger.error(f"Failed to load registry from {self.registry_file}: {e}")
    
    def _save_registry(self) -> None:
        """Save registry to file."""
        try:
            # Ensure parent directory exists
            self.registry_file.parent.mkdir(parents=True, exist_ok=True)
            
            data = {
                "entries": [entry.dict() for entry in self._entries.values()],
                "updated_at": datetime.now().isoformat(),
            }
            
            with open(self.registry_file, "w", encoding="utf-8") as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False)
            
            logger.debug(f"Saved registry to {self.registry_file}")
            
        except Exception as e:
            logger.error(f"Failed to save registry to {self.registry_file}: {e}")
            raise
    
    def add_alias(
        self, 
        alias: str, 
        model_id: str, 
        model_type: str, 
        description: Optional[str] = None
    ) -> RegistryEntry:
        """Add a new alias to the registry."""
        if alias in self._entries:
            raise ValueError(f"Alias '{alias}' already exists")
        
        if model_type not in ("hf", "gguf"):
            raise ValueError("Model type must be 'hf' or 'gguf'")
        
        entry = RegistryEntry(
            alias=alias,
            model_id=model_id,
            model_type=model_type,
            description=description,
        )
        
        self._entries[alias] = entry
        self._save_registry()
        
        logger.info(f"Added alias '{alias}' -> {model_id} ({model_type})")
        return entry
    
    def remove_alias(self, alias: str) -> bool:
        """Remove an alias from the registry."""
        if alias not in self._entries:
            logger.warning(f"Alias '{alias}' not found in registry")
            return False
        
        del self._entries[alias]
        self._save_registry()
        
        logger.info(f"Removed alias '{alias}' from registry")
        return True
    
    def get_alias(self, alias: str) -> Optional[RegistryEntry]:
        """Get an alias entry."""
        return self._entries.get(alias)
    
    def resolve_alias(self, alias: str) -> Optional[str]:
        """Resolve an alias to a model ID."""
        entry = self.get_alias(alias)
        return entry.model_id if entry else None
    
    def list_aliases(self, model_type: Optional[str] = None) -> List[RegistryEntry]:
        """List all aliases, optionally filtered by model type."""
        entries = list(self._entries.values())
        
        if model_type:
            entries = [entry for entry in entries if entry.model_type == model_type]
        
        return sorted(entries, key=lambda x: x.alias)
    
    def search_aliases(self, query: str) -> List[RegistryEntry]:
        """Search aliases by query string."""
        query = query.lower()
        results = []
        
        for entry in self._entries.values():
            if (query in entry.alias.lower() or 
                query in entry.model_id.lower() or
                (entry.description and query in entry.description.lower())):
                results.append(entry)
        
        return sorted(results, key=lambda x: x.alias)
    
    def update_alias(
        self, 
        alias: str, 
        model_id: Optional[str] = None,
        description: Optional[str] = None
    ) -> bool:
        """Update an existing alias."""
        if alias not in self._entries:
            logger.warning(f"Alias '{alias}' not found in registry")
            return False
        
        entry = self._entries[alias]
        
        if model_id is not None:
            entry.model_id = model_id
        
        if description is not None:
            entry.description = description
        
        self._save_registry()
        
        logger.info(f"Updated alias '{alias}'")
        return True
    
    def get_aliases_for_model(self, model_id: str, model_type: str) -> List[str]:
        """Get all aliases for a specific model."""
        aliases = []
        
        for entry in self._entries.values():
            if entry.model_id == model_id and entry.model_type == model_type:
                aliases.append(entry.alias)
        
        return sorted(aliases)
    
    def clear_registry(self) -> None:
        """Clear all aliases from the registry."""
        self._entries.clear()
        self._save_registry()
        logger.info("Cleared registry")
    
    def export_registry(self, output_file: Path) -> None:
        """Export registry to a file."""
        try:
            data = {
                "entries": [entry.dict() for entry in self._entries.values()],
                "exported_at": datetime.now().isoformat(),
                "total_entries": len(self._entries),
            }
            
            with open(output_file, "w", encoding="utf-8") as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False)
            
            logger.info(f"Exported registry to {output_file}")
            
        except Exception as e:
            logger.error(f"Failed to export registry to {output_file}: {e}")
            raise
    
    def import_registry(self, input_file: Path, overwrite: bool = False) -> int:
        """Import registry from a file."""
        try:
            with open(input_file, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            
            entries = data.get("entries", [])
            imported_count = 0
            
            for entry_data in entries:
                entry = RegistryEntry(**entry_data)
                
                if entry.alias in self._entries and not overwrite:
                    logger.warning(f"Skipping existing alias '{entry.alias}' (use --overwrite to force)")
                    continue
                
                self._entries[entry.alias] = entry
                imported_count += 1
            
            if imported_count > 0:
                self._save_registry()
            
            logger.info(f"Imported {imported_count} entries from {input_file}")
            return imported_count
            
        except Exception as e:
            logger.error(f"Failed to import registry from {input_file}: {e}")
            raise
    
    def get_registry_stats(self) -> Dict[str, int]:
        """Get registry statistics."""
        hf_count = sum(1 for entry in self._entries.values() if entry.model_type == "hf")
        gguf_count = sum(1 for entry in self._entries.values() if entry.model_type == "gguf")
        
        return {
            "total_aliases": len(self._entries),
            "hf_aliases": hf_count,
            "gguf_aliases": gguf_count,
        }
    
    def validate_aliases(self) -> List[str]:
        """Validate that all aliases point to valid models."""
        invalid_aliases = []
        
        for entry in self._entries.values():
            # Basic validation - could be extended to check if models actually exist
            if not entry.model_id or not entry.model_type:
                invalid_aliases.append(entry.alias)
        
        return invalid_aliases
