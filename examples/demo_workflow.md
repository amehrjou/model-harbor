# Model Harbor Demo Workflow

This document demonstrates how to use Model Harbor for managing LLM weights efficiently.

## Initial Setup

### 1. Install and Initialize

```bash
# Install dependencies
poetry install

# Activate virtual environment
source .venv/bin/activate

# Initialize Model Harbor
model-harbor init
```

### 2. Configure Authentication

For accessing private models or models with download restrictions, set up your Hugging Face token:

```bash
# Create .env file
echo "HUGGINGFACE_TOKEN=hf_your_token_here" > .env

# Or set as environment variable
export HUGGINGFACE_TOKEN=hf_your_token_here
```

### 3. Verify Setup

```bash
# Check system health
model-harbor doctor
```

This will verify:
- Directory structure
- Authentication status
- Registry availability
- Hugging Face API connectivity

## Hugging Face Model Management

### Downloading Models

```bash
# Download a model with default revision (main)
model-harbor hf pull meta-llama/Llama-2-7b-chat-hf

# Download with specific revision (commit SHA)
model-harbor hf pull meta-llama/Llama-2-7b-chat-hf --revision abc123def456

# Download with file filters
model-harbor hf pull meta-llama/Llama-2-7b-chat-hf \
  --allow "*.safetensors" \
  --ignore "*.bin"

# Resume interrupted download
model-harbor hf pull meta-llama/Llama-2-7b-chat-hf --resume
```

### Managing HF Models

```bash
# List downloaded models
model-harbor hf list

# Get detailed information
model-harbor hf info meta-llama/Llama-2-7b-chat-hf

# Verify model integrity
model-harbor hf verify meta-llama/Llama-2-7b-chat-hf

# Create symlink for a project
model-harbor hf link meta-llama/Llama-2-7b-chat-hf ./my-project/models/llama2-7b

# Remove a model
model-harbor hf remove meta-llama/Llama-2-7b-chat-hf --force
```

## Working with GGUF Files

### Importing GGUF Models

```bash
# Import a GGUF file
model-harbor gguf import /path/to/llama-2-7b-chat.gguf

# Import with custom filename
model-harbor gguf import /path/to/model.gguf --name my-model.gguf

# Overwrite existing file
model-harbor gguf import /path/to/model.gguf --overwrite
```

### Managing GGUF Models

```bash
# List imported models
model-harbor gguf list

# Verify model integrity
model-harbor gguf verify llama-2-7b-chat.gguf

# Create symlink for a project
model-harbor gguf link llama-2-7b-chat.gguf ./my-project/models/

# Remove a model
model-harbor gguf remove llama-2-7b-chat.gguf --force
```

## Registry Management

### Creating Aliases

```bash
# Add HF model aliases
model-harbor registry add llama2-7b meta-llama/Llama-2-7b-chat-hf hf "7B Llama 2 model"
model-harbor registry add llama2-13b meta-llama/Llama-2-13b-chat-hf hf "13B Llama 2 model"

# Add GGUF model aliases
model-harbor registry add llama2-7b-gguf llama-2-7b-chat.gguf gguf "7B Llama 2 GGUF"

# List all aliases
model-harbor registry list

# Search aliases
model-harbor registry search llama2
```

### Using Aliases

```bash
# Download using alias
model-harbor hf pull llama2-7b --revision abc123def456

# Remove alias
model-harbor registry remove llama2-7b --force
```

## Maintenance Operations

### Pruning Models

```bash
# Show what would be removed (dry run)
model-harbor prune --older-than 30d --dry-run

# Remove models older than 30 days
model-harbor prune --older-than 30d

# Keep total size under 50GB
model-harbor prune --size-limit 50

# Non-interactive mode
model-harbor prune --older-than 30d --no-interactive
```

### Verification and Cleanup

```bash
# Verify all models
model-harbor verify

# Clean up orphaned files
model-harbor cleanup

# Check system status
model-harbor doctor
```

## Project Integration

### Creating Project Symlinks

```bash
# Create a project directory
mkdir -p my-llm-project/models

# Link HF models
model-harbor hf link meta-llama/Llama-2-7b-chat-hf my-llm-project/models/llama2-7b

# Link GGUF models
model-harbor gguf link llama-2-7b-chat.gguf my-llm-project/models/

# Your project structure now looks like:
# my-llm-project/
# ├── models/
# │   ├── llama2-7b -> ~/Models/hf/meta-llama_Llama-2-7b-chat-hf/main/
# │   └── llama-2-7b-chat.gguf -> ~/Models/gguf/llama-2-7b-chat.gguf
```

### Using in Python Scripts

```python
# Example: Load a model using the symlinked path
from transformers import AutoTokenizer, AutoModelForCausalLM

# Use the symlinked path
model_path = "./my-llm-project/models/llama2-7b"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)
```

## Advanced Usage

### Configuration

Create `~/.config/model-harbor/config.yaml`:

```yaml
models_root: ~/Models
download_cache: ~/.cache/model-harbor
max_concurrent_downloads: 5
verify_checksums: true
create_manifests: true
log_level: INFO
hf_token: your_hf_token_here
```

### Environment Variables

```bash
# Override configuration
export MODEL_HARBOR_MODELS_ROOT=/custom/path
export MODEL_HARBOR_LOG_LEVEL=DEBUG
export MODEL_HARBOR_HF_TOKEN=your_token_here
```

### Batch Operations

```bash
# Download multiple models
for model in "meta-llama/Llama-2-7b-chat-hf" "meta-llama/Llama-2-13b-chat-hf"; do
    model-harbor hf pull "$model"
done

# Import multiple GGUF files
for file in *.gguf; do
    model-harbor gguf import "$file"
done
```

## Troubleshooting

### Common Issues

1. **Permission denied**: Ensure you have write permissions to the models directory
2. **Download failures**: Check your internet connection and HF token
3. **Disk space**: Use `model-harbor prune` to free up space
4. **Corrupted files**: Use `model-harbor verify` to check integrity

### Debug Mode

```bash
# Enable verbose logging
model-harbor --verbose hf pull meta-llama/Llama-2-7b-chat-hf

# Check logs
tail -f ~/.cache/model-harbor/model-harbor.log
```

This workflow demonstrates the core features of Model Harbor for managing both Hugging Face and GGUF models efficiently.
