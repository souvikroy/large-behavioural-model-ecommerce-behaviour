# Quick Start: Push to Hugging Face Hub

## Files Needed for Hugging Face Hub

### Required Files (5 files minimum):
1. ✅ **`config.json`** - Model configuration
2. ✅ **`pytorch_model.bin`** or **`model.safetensors`** - Model weights  
3. ✅ **`tokenizer_config.json`** - Tokenizer settings
4. ✅ **`encodings.json`** - Vocabulary mappings
5. ✅ **`README.md`** - Model documentation (highly recommended)

### Optional Files:
- `.gitignore` - Git ignore rules (prevents uploading unnecessary files)
- `.gitattributes` - Git LFS config (for large models >100MB)

## Quick Push (Recommended)

The easiest way - automatically handles file filtering:

```bash
# 1. Prepare model (if you have a checkpoint)
python scripts/prepare_for_hub.py --checkpoint models/checkpoints/best_model.pt

# 2. Push to Hub (automatically creates clean repo)
python scripts/push_to_hub.py --repo-id your-username/lbm-model
```

This automatically:
- ✅ Filters out unnecessary files
- ✅ Copies only essential model files
- ✅ Creates proper `.gitignore`
- ✅ Uploads to Hugging Face Hub

## Manual Push (If you want more control)

```bash
# 1. Prepare model
python scripts/prepare_for_hub.py --checkpoint models/checkpoints/best_model.pt

# 2. Create clean repository
python scripts/prepare_hf_repo.py --model-dir models/hf_model --output-dir models/hf_repo

# 3. Review files in models/hf_repo/
# Should contain: config.json, pytorch_model.bin, tokenizer_config.json, encodings.json, README.md

# 4. Push to Hub
python scripts/push_to_hub.py --repo-id your-username/lbm-model --output-dir models/hf_repo --no-clean
```

## Using .gitignore for Hugging Face

If you're manually managing the HF repository, copy `.huggingface_gitignore` to `.gitignore`:

```bash
# In your HF model repository directory
cp .huggingface_gitignore .gitignore
```

The `.gitignore` ensures only these files are tracked:
- ✅ `config.json`
- ✅ `pytorch_model.bin` / `model.safetensors`
- ✅ `tokenizer_config.json`
- ✅ `encodings.json`
- ✅ `README.md`
- ✅ `.gitattributes`

Everything else (source code, data, logs, etc.) is ignored.

## What Gets Excluded?

The `.gitignore` automatically excludes:
- ❌ Source code (`src/`, `scripts/`, `examples/`)
- ❌ Data files (`data/`, `*.csv`, `*.parquet`)
- ❌ Checkpoints (`*.pt`, `*.pth`, `*.ckpt`)
- ❌ Config files (`config.yaml`, `requirements.txt`)
- ❌ Logs and temp files (`logs/`, `*.log`, `__pycache__/`)
- ❌ Development files (`.vscode/`, `*.ipynb`)

## Verify After Push

Check your repository at: `https://huggingface.co/your-username/lbm-model/tree/main`

You should see:
```
📁 your-username/lbm-model/
├── 📄 config.json
├── 📄 pytorch_model.bin (or model.safetensors)
├── 📄 tokenizer_config.json
├── 📄 encodings.json
├── 📄 README.md
└── 📄 .gitignore (optional)
```

## Troubleshooting

**Problem**: Too many files uploaded
- **Solution**: Use `--clean-repo` flag (default) or run `prepare_hf_repo.py` first

**Problem**: Missing files
- **Solution**: Make sure you ran `prepare_for_hub.py` first to generate HF format files

**Problem**: Large file upload fails
- **Solution**: Use `.gitattributes` for Git LFS (automatically created if model >100MB)

## Summary

**Easiest method:**
```bash
python scripts/push_to_hub.py --repo-id your-username/lbm-model --checkpoint models/checkpoints/best_model.pt
```

This handles everything automatically! 🚀
