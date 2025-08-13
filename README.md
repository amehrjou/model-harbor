# Model Harbor

A production-ready Python tool for managing LLM weights from both Hugging Face (Transformers) and GGUF ecosystems. Model Harbor provides a unified command-line interface to download, organize, verify, and manage your local model collection.

## Features

- **Unified Management**: Single CLI tool for both Hugging Face and GGUF models
- **Centralized Storage**: Organized layout under `$HOME/Models/`
  - Hugging Face models: `$HOME/Models/hf/...`
  - GGUF files: `$HOME/Models/gguf/...`
- **Safe Downloads**: Resumable downloads with pinned revisions (commit SHAs) for Hugging Face
- **Verification**: SHA256 checksums and manifests for all models
- **Registry System**: Aliases and shortcuts for common models
- **Offline Mode**: Work with local models without internet access

## Quick Start

### Prerequisites

- Python 3.11+
- Poetry (for dependency management)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/amehrjou/model-harbor.git
   cd model-harbor
   ```

2. **Configure Poetry for in-project virtual environment**:
   ```bash
   poetry config virtualenvs.in-project true
   ```

3. **Install dependencies**:
   ```bash
   poetry install
   ```

4. **Activate the virtual environment**:
   ```bash
   source .venv/bin/activate
   ```

5. **Initialize Model Harbor**:
   ```bash
   poetry run model-harbor init
   ```

## Usage

### Basic Commands

```bash
# Initialize Model Harbor (creates directory structure)
model-harbor init

# Show help
model-harbor --help

# Check system status
model-harbor doctor
```

### Hugging Face Models

```bash
# Download a model with pinned revision
model-harbor hf pull meta-llama/Llama-2-7b-chat-hf --revision abc123def456

# List downloaded HF models
model-harbor hf list

# Show model details
model-harbor hf info meta-llama/Llama-2-7b-chat-hf

# Create symlink for a project
model-harbor hf link meta-llama/Llama-2-7b-chat-hf ./my-project/models/
```

### GGUF Files

```bash
# Import a GGUF file
model-harbor gguf import /path/to/model.gguf

# List GGUF models
model-harbor gguf list

# Verify GGUF file integrity
model-harbor gguf verify llama-2-7b-chat.gguf

# Create symlink for a project
model-harbor gguf link llama-2-7b-chat.gguf ./my-project/models/
```

### Registry Management

```bash
# Add model aliases
model-harbor registry add llama2-7b meta-llama/Llama-2-7b-chat-hf
model-harbor registry add llama2-13b meta-llama/Llama-2-13b-chat-hf

# Use aliases
model-harbor hf pull llama2-7b --revision abc123def456

# List aliases
model-harbor registry list
```

### Maintenance

```bash
# Prune unused models (interactive)
model-harbor prune

# Prune with specific criteria
model-harbor prune --older-than 30d --size-limit 10GB

# Verify all models
model-harbor verify

# Show storage usage
model-harbor status
```

## Configuration

Model Harbor supports configuration through environment variables and a `.env` file. The following settings can be configured:

### Environment Variables

Set these in your shell or `.env` file:

```bash
# Base directories
MODEL_HARBOR_MODELS_DIR=$HOME/Models
MODEL_HARBOR_CACHE_DIR=$HOME/.cache/model-harbor

# Download settings
MODEL_HARBOR_MAX_CONCURRENT_DOWNLOADS=3
MODEL_HARBOR_CHUNK_SIZE=8192

# Verification settings
MODEL_HARBOR_VERIFY_DOWNLOADS=true
MODEL_HARBOR_VERIFY_ON_STARTUP=false

# Logging
MODEL_HARBOR_LOG_LEVEL=INFO
MODEL_HARBOR_LOG_FILE=

# Hugging Face settings
HUGGINGFACE_TOKEN=hf_your_token_here
# OR use the prefixed version:
# MODEL_HARBOR_HF_TOKEN=hf_your_token_here
MODEL_HARBOR_HF_USE_ACCELERATED_DOWNLOADS=true
MODEL_HARBOR_HF_TRUST_REMOTE_CODE=false
```

### Authentication

#### Hugging Face Token

For accessing private models or models with download restrictions, you need a Hugging Face token:

1. **Get a token**: Visit [Hugging Face Settings > Access Tokens](https://huggingface.co/settings/tokens)
2. **Set the token**: Add it to your `.env` file:
   ```bash
   HUGGINGFACE_TOKEN=hf_your_token_here
   ```

   Or set it as an environment variable:
   ```bash
   export HUGGINGFACE_TOKEN=hf_your_token_here
   ```

   You can also use the prefixed version:
   ```bash
   export MODEL_HARBOR_HF_TOKEN=hf_your_token_here
   ```

3. **Verify authentication**: Run `model-harbor doctor` to check if authentication is working.

**Security Note**: Never commit your `.env` file to version control. It's already included in `.gitignore`.

### Configuration File

You can also create a configuration file at `~/.config/model-harbor/config.yaml`:

```yaml
models_dir: ~/Models
cache_dir: ~/.cache/model-harbor
max_concurrent_downloads: 3
verify_downloads: true
log_level: INFO
hf_use_accelerated_downloads: true
hf_trust_remote_code: false
```

## Directory Structure

After initialization, Model Harbor creates this structure:

```
$HOME/Models/
├── hf/                          # Hugging Face models
│   ├── meta-llama/
│   │   └── Llama-2-7b-chat-hf/
│   │       ├── abc123def456/    # Pinned revision
│   │       │   ├── config.json
│   │       │   ├── model.safetensors
│   │       │   └── ...
│   │       └── manifest.yaml    # Model metadata
│   └── ...
├── gguf/                        # GGUF files
│   ├── llama-2-7b-chat.gguf
│   ├── llama-2-7b-chat.gguf.manifest.yaml
│   └── SHA256SUMS.txt
└── registry.yaml               # Global registry
```

## Model Manifests

Each model includes a `manifest.yaml` with metadata:

```yaml
# For Hugging Face models
model_id: meta-llama/Llama-2-7b-chat-hf
revision: abc123def456
downloaded_at: 2024-01-15T10:30:00Z
size_bytes: 13800000000
files:
  - path: config.json
    size: 1234
    sha256: abc123...
  - path: model.safetensors
    size: 13800000000
    sha256: def456...

# For GGUF files
filename: llama-2-7b-chat.gguf
imported_at: 2024-01-15T10:30:00Z
size_bytes: 13800000000
sha256: abc123def456...
source_path: /original/path/to/model.gguf
```

## Time Machine Exclusion

Since models can be re-downloaded, consider excluding the models directory from Time Machine:

```bash
# Add to Time Machine exclusions
sudo tmutil addexclusion ~/Models

# Or manually in System Preferences > Time Machine > Options
```

## Development

### Running Tests

```bash
# Run all tests
poetry run pytest

# Run with coverage
poetry run pytest --cov=src/model_harbor

# Run specific test file
poetry run pytest tests/test_cli.py
```

### Code Quality

```bash
# Format code
poetry run black src/ tests/

# Lint code
poetry run ruff check src/ tests/

# Type checking
poetry run mypy src/
```

### Pre-commit Hooks

```bash
# Install pre-commit hooks
poetry run pre-commit install

# Run manually
poetry run pre-commit run --all-files
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## Author

**Arash Mehrjou** - [GitHub](https://github.com/amehrjou) - [Email](mailto:mehrjou.arash@gmail.com)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Hugging Face](https://huggingface.co/) for the model hub
- [llama.cpp](https://github.com/ggerganov/llama.cpp) for GGUF format
- [Ollama](https://ollama.ai/) for GGUF ecosystem
