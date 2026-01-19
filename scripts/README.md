# Deployment Scripts

Scripts for deploying the Large Behavioral Model (LBM) to Hugging Face Hub.

## Scripts

### `create_dummy_checkpoint.py`

Creates a dummy/initialized model checkpoint for testing deployment without training.

**Usage:**
```bash
python scripts/create_dummy_checkpoint.py --output models/checkpoints/dummy_model.pt
```

**Options:**
- `--output`: Output path for checkpoint (default: `models/checkpoints/dummy_model.pt`)
- `--config`: Path to config.yaml (default: `config.yaml`)
- `--encodings`: Path to encodings.json (default: `data/processed/encodings.json`)

### `prepare_for_hub.py`

Prepares model artifacts for Hugging Face Hub upload. Converts checkpoint to Hugging Face format.

**Usage:**
```bash
python scripts/prepare_for_hub.py --checkpoint models/checkpoints/best_model.pt --output-dir models/hf_model
```

**Options:**
- `--checkpoint`: Path to model checkpoint (default: `models/checkpoints/best_model.pt`)
- `--output-dir`: Output directory for prepared model (default: `models/hf_model`)
- `--config`: Path to config.yaml (default: `config.yaml`)
- `--encodings`: Path to encodings.json (default: `data/processed/encodings.json`)

### `push_to_hub.py`

Pushes prepared model to Hugging Face Hub.

**Usage:**
```bash
python scripts/push_to_hub.py --repo-id your-username/lbm-model
```

**Options:**
- `--repo-id`: Hugging Face repository ID (required, e.g., `username/model-name`)
- `--checkpoint`: Path to model checkpoint (default: `models/checkpoints/best_model.pt`)
- `--output-dir`: Temporary directory for prepared model (default: `models/hf_model`)
- `--config`: Path to config.yaml (default: `config.yaml`)
- `--encodings`: Path to encodings.json (default: `data/processed/encodings.json`)
- `--token`: Hugging Face token (optional, will use cached token if not provided)
- `--private`: Make repository private
- `--prepare-only`: Only prepare model, don't push to Hub

## Workflow

1. **Create a checkpoint** (if you don't have one):
   ```bash
   python scripts/create_dummy_checkpoint.py
   ```

2. **Prepare model for Hub**:
   ```bash
   python scripts/prepare_for_hub.py --checkpoint models/checkpoints/best_model.pt
   ```

3. **Push to Hub**:
   ```bash
   python scripts/push_to_hub.py --repo-id your-username/lbm-model
   ```

   Or combine steps 2 and 3:
   ```bash
   python scripts/push_to_hub.py --repo-id your-username/lbm-model --checkpoint models/checkpoints/best_model.pt
   ```

## Authentication

To push to Hugging Face Hub, you need to authenticate:

1. Install `huggingface-hub`:
   ```bash
   pip install huggingface-hub
   ```

2. Login:
   ```bash
   huggingface-cli login
   ```

   Or set your token as an environment variable:
   ```bash
   export HUGGING_FACE_HUB_TOKEN=your_token_here
   ```

## Notes

- Make sure you have a trained checkpoint or create a dummy one first
- The model will be saved in Hugging Face format in the output directory
- After uploading, you can enable Inference API on your model page
- Model files include: `config.json`, `pytorch_model.bin`, `tokenizer_config.json`, `encodings.json`
