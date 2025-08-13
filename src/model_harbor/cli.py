"""Command-line interface for Model Harbor."""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from . import __version__
from .config import get_settings, reset_settings
from .gguf_manager import GGUFManager
from .hf_downloader import HuggingFaceDownloader
from .layout import ModelLayout
from .registry import Registry
from .types import PruneOptions
from .utils import (
    confirm_action,
    format_bytes,
    parse_duration,
    setup_logging,
)

# Create Typer app
app = typer.Typer(
    name="model-harbor",
    help="A production-ready tool for managing LLM weights from Hugging Face and GGUF ecosystems",
    add_completion=False,
)

# Create console for rich output
console = Console()


@app.callback()
def main(
    version: bool = typer.Option(
        None, "--version", "-v", help="Show version and exit"
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Enable verbose logging"),
    quiet: bool = typer.Option(False, "--quiet", help="Suppress output"),
) -> None:
    """Model Harbor - Manage your LLM weights efficiently."""
    if version:
        console.print(f"[bold blue]Model Harbor v{__version__}[/bold blue]")
        raise typer.Exit()
    
    # Set up logging
    log_level = "DEBUG" if verbose else "INFO"
    if quiet:
        log_level = "WARNING"
    
    settings = get_settings()
    setup_logging(log_level, settings.log_file)


@app.command()
def init():
    """Initialize Model Harbor directory structure."""
    from rich.console import Console
    
    console = Console()
    settings = get_settings()
    layout = ModelLayout(settings)
    
    console.print(f"[green]✓[/green] Initialized Model Harbor")
    console.print(f"  Models directory: {settings.models_dir}")
    console.print(f"  HF models: {settings.get_hf_models_dir()}")
    console.print(f"  GGUF models: {settings.get_gguf_models_dir()}")
    console.print(f"  Registry: {settings.get_registry_file()}")
    console.print(f"  Cache: {settings.cache_dir}")
    
    if settings.is_hf_authenticated():
        console.print(f"  [green]✓[/green] Hugging Face authentication configured")
    else:
        console.print(f"  [yellow]⚠[/yellow] Hugging Face authentication not configured")
        console.print(f"    Set HUGGINGFACE_TOKEN environment variable for full access")


@app.command()
def doctor():
    """Check system health and configuration."""
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    
    console = Console()
    settings = get_settings()
    
    # Create status table
    table = Table(title="Model Harbor Health Check")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details", style="white")
    
    # Check directories
    directories = [
        ("Models Directory", settings.models_dir),
        ("Cache Directory", settings.cache_dir),
        ("Download Cache", settings.download_cache),
        ("Config Directory", settings.get_config_dir()),
    ]
    
    for name, path in directories:
        if path.exists():
            table.add_row(name, "✅ OK", str(path))
        else:
            table.add_row(name, "❌ Missing", str(path))
    
    # Check Hugging Face authentication
    if settings.is_hf_authenticated():
        table.add_row("HF Authentication", "✅ Configured", "Token available")
    else:
        table.add_row("HF Authentication", "⚠️  Not configured", "Some models may not be accessible")
    
    # Check registry
    registry_file = settings.get_registry_file()
    if registry_file.exists():
        table.add_row("Registry", "✅ Found", str(registry_file))
    else:
        table.add_row("Registry", "ℹ️  Not found", "Will be created on first use")
    
    console.print(table)
    
    # Additional recommendations
    recommendations = []
    
    if not settings.is_hf_authenticated():
        recommendations.append(
            "• Set HUGGINGFACE_TOKEN environment variable for full model access"
        )
    
    if not settings.models_dir.exists():
        recommendations.append(
            "• Run 'model-harbor init' to create required directories"
        )
    
    if recommendations:
        console.print("\n[bold yellow]Recommendations:[/bold yellow]")
        for rec in recommendations:
            console.print(rec)
    
    # Test HF API if token is available
    if settings.is_hf_authenticated():
        console.print("\n[bold]Testing Hugging Face API...[/bold]")
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            # Try to get user info to test token
            user_info = api.whoami()
            console.print(f"✅ HF API working - authenticated as: {user_info.get('name', 'Unknown')}")
        except Exception as e:
            console.print(f"❌ HF API error: {e}")
    
    console.print("\n[green]Health check complete![/green]")


@app.command()
def status() -> None:
    """Show storage and model status."""
    settings = get_settings()
    layout = ModelLayout(settings)
    registry = Registry(settings)
    
    # Get statistics
    stats = layout.get_storage_stats()
    reg_stats = registry.get_registry_stats()
    
    console.print("[bold]Model Harbor Status[/bold]")
    console.print()
    
    # Storage table
    table = Table(title="Storage Usage")
    table.add_column("Type", style="cyan")
    table.add_column("Count", style="magenta")
    table.add_column("Size", style="green")
    
    hf_models = layout.list_hf_models()
    gguf_models = layout.list_gguf_models()
    
    hf_size = sum(m.size_bytes for m in hf_models)
    gguf_size = sum(m.size_bytes for m in gguf_models)
    
    table.add_row("Hugging Face", str(len(hf_models)), format_bytes(hf_size))
    table.add_row("GGUF", str(len(gguf_models)), format_bytes(gguf_size))
    table.add_row("Total", str(len(hf_models) + len(gguf_models)), stats["total_size_human"])
    
    console.print(table)
    console.print()
    
    # Registry table
    if reg_stats["total_aliases"] > 0:
        table = Table(title="Registry Aliases")
        table.add_column("Alias", style="cyan")
        table.add_column("Model", style="magenta")
        table.add_column("Type", style="green")
        
        for entry in registry.list_aliases():
            table.add_row(entry.alias, entry.model_id, entry.model_type)
        
        console.print(table)


# Hugging Face commands
hf_app = typer.Typer(help="Manage Hugging Face models")
app.add_typer(hf_app, name="hf")


@hf_app.command()
def pull(
    model_id: str = typer.Argument(..., help="Model ID or alias to download"),
    revision: str = typer.Option("main", "--revision", "-r", help="Git revision (commit SHA)"),
    allow_patterns: List[str] = typer.Option([], "--allow", help="Patterns to include"),
    ignore_patterns: List[str] = typer.Option([], "--ignore", help="Patterns to exclude"),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="Resume interrupted downloads"),
) -> None:
    """Download a Hugging Face model."""
    # Check if model_id is an alias
    settings = get_settings()
    registry = Registry(settings)
    resolved_id = registry.resolve_alias(model_id)
    if resolved_id:
        model_id = resolved_id
        console.print(f"Resolved alias '{model_id}' to '{resolved_id}'")
    
    downloader = HuggingFaceDownloader()
    
    try:
        with console.status(f"Downloading {model_id}@{revision}..."):
            path = downloader.download_model(
                model_id=model_id,
                revision=revision,
                allow_patterns=allow_patterns if allow_patterns else None,
                ignore_patterns=ignore_patterns if ignore_patterns else None,
            )
        
        console.print(f"[green]✓[/green] Downloaded {model_id}@{revision} to {path}")
        
    except Exception as e:
        console.print(f"[red]✗[/red] Failed to download {model_id}@{revision}: {e}")
        raise typer.Exit(1)


@hf_app.command()
def list() -> None:
    """List downloaded Hugging Face models."""
    settings = get_settings()
    downloader = HuggingFaceDownloader()
    models = downloader.list_models()
    
    if not models:
        console.print("No Hugging Face models found.")
        return
    
    table = Table(title="Hugging Face Models")
    table.add_column("Model", style="cyan")
    table.add_column("Revision", style="magenta")
    table.add_column("Size", style="green")
    table.add_column("Created", style="yellow")
    
    for model in models:
        # Extract revision from path
        revision = model.path.name
        model_name = model.path.parent.name.replace("_", "/")
        
        table.add_row(
            model_name,
            revision,
            format_bytes(model.size_bytes),
            model.created_at.strftime("%Y-%m-%d %H:%M"),
        )
    
    console.print(table)


@hf_app.command()
def info(
    model_id: str = typer.Argument(..., help="Model ID or alias"),
    revision: str = typer.Option("main", "--revision", "-r", help="Model revision"),
) -> None:
    """Show detailed information about a Hugging Face model."""
    # Check if model_id is an alias
    settings = get_settings()
    registry = Registry(settings)
    resolved_id = registry.resolve_alias(model_id)
    if resolved_id:
        model_id = resolved_id
    
    downloader = HuggingFaceDownloader()
    model_info = downloader.get_model_info(model_id, revision)
    
    if not model_info:
        console.print(f"[red]Model not found: {model_id}@{revision}[/red]")
        raise typer.Exit(1)
    
    console.print(f"[bold]Model:[/bold] {model_id}@{revision}")
    console.print(f"[bold]Path:[/bold] {model_info.path}")
    console.print(f"[bold]Size:[/bold] {format_bytes(model_info.size_bytes)}")
    console.print(f"[bold]Created:[/bold] {model_info.created_at}")
    
    if model_info.manifest:
        console.print(f"[bold]Files:[/bold] {len(model_info.manifest.files)}")
        if model_info.manifest.config:
            console.print(f"[bold]Architecture:[/bold] {model_info.manifest.config.get('architectures', ['Unknown'])[0]}")


@hf_app.command()
def verify(
    model_id: str = typer.Argument(..., help="Model ID or alias"),
    revision: str = typer.Option("main", "--revision", "-r", help="Model revision"),
) -> None:
    """Verify the integrity of a Hugging Face model."""
    # Check if model_id is an alias
    settings = get_settings()
    registry = Registry(settings)
    resolved_id = registry.resolve_alias(model_id)
    if resolved_id:
        model_id = resolved_id
    
    downloader = HuggingFaceDownloader()
    
    with console.status(f"Verifying {model_id}@{revision}..."):
        is_valid = downloader.verify_model(model_id, revision)
    
    if is_valid:
        console.print(f"[green]✓[/green] {model_id}@{revision} is valid")
    else:
        console.print(f"[red]✗[/red] {model_id}@{revision} verification failed")
        raise typer.Exit(1)


@hf_app.command()
def remove(
    model_id: str = typer.Argument(..., help="Model ID or alias"),
    revision: str = typer.Option("main", "--revision", "-r", help="Model revision"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
) -> None:
    """Remove a Hugging Face model."""
    # Check if model_id is an alias
    settings = get_settings()
    registry = Registry(settings)
    resolved_id = registry.resolve_alias(model_id)
    if resolved_id:
        model_id = resolved_id
    
    if not force:
        if not confirm_action(f"Remove {model_id}@{revision}?"):
            console.print("Operation cancelled.")
            return
    
    downloader = HuggingFaceDownloader()
    
    if downloader.remove_model(model_id, revision):
        console.print(f"[green]✓[/green] Removed {model_id}@{revision}")
    else:
        console.print(f"[red]✗[/red] Failed to remove {model_id}@{revision}")
        raise typer.Exit(1)


@hf_app.command()
def link(
    model_id: str = typer.Argument(..., help="Model ID or alias"),
    target_path: Path = typer.Argument(..., help="Target path for symlink"),
    revision: str = typer.Option("main", "--revision", "-r", help="Model revision"),
) -> None:
    """Create a symlink to a Hugging Face model."""
    # Check if model_id is an alias
    settings = get_settings()
    registry = Registry(settings)
    resolved_id = registry.resolve_alias(model_id)
    if resolved_id:
        model_id = resolved_id
    
    downloader = HuggingFaceDownloader()
    
    if downloader.create_symlink(model_id, revision, target_path):
        console.print(f"[green]✓[/green] Created symlink: {target_path} -> {model_id}@{revision}")
    else:
        console.print(f"[red]✗[/red] Failed to create symlink")
        raise typer.Exit(1)


# GGUF commands
gguf_app = typer.Typer(help="Manage GGUF models")
app.add_typer(gguf_app, name="gguf")


@gguf_app.command()
def import_file(
    source_path: Path = typer.Argument(..., help="Path to GGUF file"),
    filename: Optional[str] = typer.Option(None, "--name", "-n", help="Target filename"),
    overwrite: bool = typer.Option(False, "--overwrite", "-f", help="Overwrite existing file"),
) -> None:
    """Import a GGUF file into Model Harbor."""
    manager = GGUFManager()
    
    try:
        with console.status(f"Importing {source_path.name}..."):
            path = manager.import_file(
                source_path=source_path,
                filename=filename,
                overwrite=overwrite,
            )
        
        console.print(f"[green]✓[/green] Imported {source_path.name} to {path}")
        
    except Exception as e:
        console.print(f"[red]✗[/red] Failed to import {source_path.name}: {e}")
        raise typer.Exit(1)


@gguf_app.command()
def list() -> None:
    """List imported GGUF models."""
    manager = GGUFManager()
    models = manager.list_models()
    
    if not models:
        console.print("No GGUF models found.")
        return
    
    table = Table(title="GGUF Models")
    table.add_column("Filename", style="cyan")
    table.add_column("Size", style="green")
    table.add_column("Created", style="yellow")
    table.add_column("SHA256", style="magenta", width=16)
    
    for model in models:
        sha256 = "N/A"
        if model.manifest:
            sha256 = model.manifest.sha256[:16] + "..."
        
        table.add_row(
            model.name,
            format_bytes(model.size_bytes),
            model.created_at.strftime("%Y-%m-%d %H:%M"),
            sha256,
        )
    
    console.print(table)


@gguf_app.command()
def verify(
    filename: str = typer.Argument(..., help="GGUF filename"),
) -> None:
    """Verify the integrity of a GGUF model."""
    manager = GGUFManager()
    
    with console.status(f"Verifying {filename}..."):
        is_valid = manager.verify_model(filename)
    
    if is_valid:
        console.print(f"[green]✓[/green] {filename} is valid")
    else:
        console.print(f"[red]✗[/red] {filename} verification failed")
        raise typer.Exit(1)


@gguf_app.command()
def remove(
    filename: str = typer.Argument(..., help="GGUF filename"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
) -> None:
    """Remove a GGUF model."""
    if not force:
        if not confirm_action(f"Remove {filename}?"):
            console.print("Operation cancelled.")
            return
    
    manager = GGUFManager()
    
    if manager.remove_model(filename):
        console.print(f"[green]✓[/green] Removed {filename}")
    else:
        console.print(f"[red]✗[/red] Failed to remove {filename}")
        raise typer.Exit(1)


@gguf_app.command()
def link(
    filename: str = typer.Argument(..., help="GGUF filename"),
    target_path: Path = typer.Argument(..., help="Target path for symlink"),
) -> None:
    """Create a symlink to a GGUF model."""
    manager = GGUFManager()
    
    if manager.create_symlink(filename, target_path):
        console.print(f"[green]✓[/green] Created symlink: {target_path} -> {filename}")
    else:
        console.print(f"[red]✗[/red] Failed to create symlink")
        raise typer.Exit(1)


# Registry commands
registry_app = typer.Typer(help="Manage model aliases")
app.add_typer(registry_app, name="registry")


@registry_app.command()
def add(
    alias: str = typer.Argument(..., help="Short alias name"),
    model_id: str = typer.Argument(..., help="Full model identifier"),
    model_type: str = typer.Argument(..., help="Model type: hf or gguf"),
    description: Optional[str] = typer.Option(None, "--description", "-d", help="Optional description"),
) -> None:
    """Add a model alias to the registry."""
    settings = get_settings()
    registry = Registry(settings)
    
    try:
        entry = registry.add_alias(alias, model_id, model_type, description)
        console.print(f"[green]✓[/green] Added alias '{alias}' -> {model_id} ({model_type})")
    except ValueError as e:
        console.print(f"[red]✗[/red] {e}")
        raise typer.Exit(1)


@registry_app.command()
def list() -> None:
    """List all registered aliases."""
    settings = get_settings()
    registry = Registry(settings)
    entries = registry.list_aliases()
    
    if not entries:
        console.print("No aliases registered.")
        return
    
    table = Table(title="Model Aliases")
    table.add_column("Alias", style="cyan")
    table.add_column("Model", style="magenta")
    table.add_column("Type", style="green")
    table.add_column("Description", style="yellow")
    
    for entry in entries:
        desc = entry.description or ""
        table.add_row(entry.alias, entry.model_id, entry.model_type, desc)
    
    console.print(table)


@registry_app.command()
def remove(
    alias: str = typer.Argument(..., help="Alias to remove"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
) -> None:
    """Remove an alias from the registry."""
    if not force:
        if not confirm_action(f"Remove alias '{alias}'?"):
            console.print("Operation cancelled.")
            return
    
    settings = get_settings()
    registry = Registry(settings)
    
    if registry.remove_alias(alias):
        console.print(f"[green]✓[/green] Removed alias '{alias}'")
    else:
        console.print(f"[red]✗[/red] Alias '{alias}' not found")
        raise typer.Exit(1)


@registry_app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
) -> None:
    """Search for aliases."""
    settings = get_settings()
    registry = Registry(settings)
    entries = registry.search_aliases(query)
    
    if not entries:
        console.print(f"No aliases found matching '{query}'.")
        return
    
    table = Table(title=f"Aliases matching '{query}'")
    table.add_column("Alias", style="cyan")
    table.add_column("Model", style="magenta")
    table.add_column("Type", style="green")
    table.add_column("Description", style="yellow")
    
    for entry in entries:
        desc = entry.description or ""
        table.add_row(entry.alias, entry.model_id, entry.model_type, desc)
    
    console.print(table)


# Maintenance commands
@app.command()
def prune(
    older_than: Optional[str] = typer.Option(None, "--older-than", help="Remove models older than (e.g., 30d, 2w)"),
    size_limit: Optional[float] = typer.Option(None, "--size-limit", help="Keep total size under N GB"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be removed without removing"),
    interactive: bool = typer.Option(True, "--interactive/--no-interactive", help="Ask for confirmation"),
) -> None:
    """Prune old or excess models."""
    layout = ModelLayout()
    all_models = layout.list_all_models()
    
    # Filter models to remove
    to_remove = []
    
    if older_than:
        cutoff_date = datetime.now() - parse_duration(older_than)
        for model in all_models:
            if model.created_at < cutoff_date:
                to_remove.append(model)
    
    if size_limit:
        # Sort by creation date (oldest first)
        all_models.sort(key=lambda m: m.created_at)
        total_size = 0
        size_limit_bytes = int(size_limit * 1024**3)  # Convert GB to bytes
        
        for model in all_models:
            total_size += model.size_bytes
            if total_size > size_limit_bytes:
                to_remove.append(model)
    
    if not to_remove:
        console.print("No models to remove.")
        return
    
    # Show what would be removed
    console.print(f"Models to remove ({len(to_remove)}):")
    total_size = sum(m.size_bytes for m in to_remove)
    
    table = Table()
    table.add_column("Model", style="cyan")
    table.add_column("Type", style="magenta")
    table.add_column("Size", style="green")
    table.add_column("Created", style="yellow")
    
    for model in to_remove:
        table.add_row(
            model.name,
            model.model_type,
            format_bytes(model.size_bytes),
            model.created_at.strftime("%Y-%m-%d"),
        )
    
    console.print(table)
    console.print(f"Total size to free: {format_bytes(total_size)}")
    
    if dry_run:
        console.print("[yellow]Dry run - no models were removed[/yellow]")
        return
    
    # Confirm removal
    if interactive:
        if not confirm_action("Remove these models?"):
            console.print("Operation cancelled.")
            return
    
    # Remove models
    removed_count = 0
    for model in to_remove:
        try:
            if model.model_type == "hf":
                # Extract model_id and revision from path
                parts = model.path.parts
                revision = parts[-1]
                model_id = "/".join(parts[-3:-1]).replace("_", "/")
                
                downloader = HuggingFaceDownloader()
                if downloader.remove_model(model_id, revision):
                    removed_count += 1
            else:  # gguf
                manager = GGUFManager()
                if manager.remove_model(model.name):
                    removed_count += 1
        except Exception as e:
            console.print(f"[red]Failed to remove {model.name}: {e}[/red]")
    
    console.print(f"[green]✓[/green] Removed {removed_count} models")


@app.command()
def verify() -> None:
    """Verify integrity of all models."""
    layout = ModelLayout()
    all_models = layout.list_all_models()
    
    if not all_models:
        console.print("No models to verify.")
        return
    
    console.print(f"Verifying {len(all_models)} models...")
    
    valid_count = 0
    invalid_count = 0
    
    with console.status("Verifying models..."):
        for model in all_models:
            is_valid = layout.verify_checksums(model.path)
            if is_valid:
                valid_count += 1
            else:
                invalid_count += 1
                console.print(f"[red]✗[/red] {model.name} verification failed")
    
    console.print(f"[green]✓[/green] {valid_count} models valid")
    if invalid_count > 0:
        console.print(f"[red]✗[/red] {invalid_count} models invalid")
        raise typer.Exit(1)


@app.command()
def cleanup() -> None:
    """Clean up orphaned files and empty directories."""
    layout = ModelLayout()
    gguf_manager = GGUFManager()
    
    console.print("Cleaning up...")
    
    # Clean up empty directories
    empty_dirs = layout.cleanup_empty_directories()
    console.print(f"Removed {empty_dirs} empty directories")
    
    # Clean up orphaned GGUF files
    orphaned_files = gguf_manager.cleanup_orphaned_files()
    console.print(f"Removed {orphaned_files} orphaned files")
    
    # Clean up incomplete HF downloads
    hf_downloader = HuggingFaceDownloader()
    incomplete_downloads = hf_downloader.cleanup_incomplete_downloads()
    console.print(f"Cleaned {incomplete_downloads} incomplete downloads")
    
    console.print("[green]✓[/green] Cleanup completed")


if __name__ == "__main__":
    app()
