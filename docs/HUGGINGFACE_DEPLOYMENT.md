# Hugging Face Deployment Guide

This guide explains how to deploy the Large Behavioral Model (LBM) to Hugging Face Hub.

## Overview

The LBM has been converted to be compatible with Hugging Face Transformers. This allows you to:
- Upload the model to Hugging Face Hub
- Use the Inference API for online predictions
- Share the model with others
- Load the model easily with `from_pretrained()`

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install `huggingface-hub` and `transformers`.

### 2. Authenticate with Hugging Face

```bash
huggingface-cli login
```

Enter your Hugging Face token when prompted. Get your token from https://huggingface.co/settings/tokens

### 3. Create a Model Checkpoint (if needed)

If you don't have a trained checkpoint yet, create a dummy one for testing:

```bash
python scripts/create_dummy_checkpoint.py
```

### 4. Prepare and Push Model

```bash
# Prepare model for Hub
python scripts/prepare_for_hub.py --checkpoint models/checkpoints/best_model.pt

# Push to Hub
python scripts/push_to_hub.py --repo-id your-username/lbm-model
```

Or do both in one step:

```bash
python scripts/push_to_hub.py --repo-id your-username/lbm-model --checkpoint models/checkpoints/best_model.pt
```

### 5. Enable Inference API

After uploading:
1. Go to your model page on Hugging Face Hub
2. Click on "Inference" tab
3. Enable the Inference API

## Usage Examples

### Loading from Hub

```python
from src.models.hf_lbm import LBMModel
from src.models.hf_tokenizer import LBMTokenizer
from src.models.hf_pipeline import LBMPipeline

# Load model and tokenizer
model = LBMModel.from_pretrained("your-username/lbm-model")
tokenizer = LBMTokenizer.from_pretrained("your-username/lbm-model")

# Or use pipeline
pipeline = LBMPipeline(model="your-username/lbm-model")
```

### Making Predictions

```python
inputs = {
    'product_ids': ['1000978', '1001588', '1001606'],
    'event_types': ['view', 'view', 'cart'],
    'category_ids': ['cat1', 'cat1', 'cat2'],
    'hours': [10, 14, 18],
    'days': [0, 0, 1],
    'prices': [29.99, 49.99, 79.99],
    'segment_id': 0
}

# Predict next action
next_action = pipeline.predict_next_action(**inputs)

# Predict next products
next_products = pipeline.predict_next_product(**inputs, top_k=10)

# Predict purchase timing
days_until_purchase = pipeline.predict_next_purchase(**inputs)
```

### Using Inference API

```python
import requests

API_URL = "https://api-inference.huggingface.co/models/your-username/lbm-model"
headers = {"Authorization": f"Bearer {YOUR_TOKEN}"}

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()

output = query({
    "inputs": {
        "product_ids": ["1000978", "1001588"],
        "event_types": ["view", "cart"],
        "task": "all"
    }
})
```

## File Structure

After preparation, the model directory contains:

```
models/hf_model/
├── config.json              # Model configuration
├── pytorch_model.bin        # Model weights
├── tokenizer_config.json    # Tokenizer configuration
└── encodings.json          # Product/event encodings
```

## Model Components

### LBMModel

Hugging Face compatible wrapper for the LBM. Inherits from `PreTrainedModel`.

**Key Methods:**
- `from_pretrained()`: Load from Hub or local directory
- `save_pretrained()`: Save model in HF format
- `forward()`: Forward pass with Hugging Face compatible inputs
- `predict_next()`: Convenience method for predictions

### LBMTokenizer

Preprocessor for converting raw inputs to model format.

**Key Methods:**
- `encode_sequence()`: Encode user sequence
- `decode_sequence()`: Decode predictions
- `from_pretrained()`: Load from Hub or local directory
- `save_pretrained()`: Save tokenizer

### LBMPipeline

Easy-to-use inference pipeline.

**Key Methods:**
- `predict_next_action()`: Predict next user action
- `predict_next_product()`: Get product recommendations
- `predict_next_purchase()`: Predict purchase timing

## Troubleshooting

### Checkpoint Not Found

If you get an error about missing checkpoint:
```bash
python scripts/create_dummy_checkpoint.py
```

### Authentication Issues

Make sure you're logged in:
```bash
huggingface-cli login
```

Check your token:
```bash
huggingface-cli whoami
```

### Model Upload Fails

- Check your internet connection
- Verify repository name is correct (format: `username/model-name`)
- Make sure repository exists or use `--create-repo-if-not-exists` flag
- Check file sizes (large models may take time)

### Inference API Not Working

- Make sure Inference API is enabled on your model page
- Check that your model files are complete
- Verify your token has proper permissions

## Advanced Usage

### Custom Model Configuration

You can customize the model configuration:

```python
from src.models.hf_lbm import LBMConfig, LBMModel

config = LBMConfig(
    product_vocab_size=50000,
    hidden_dim=1024,
    num_layers=6,
    # ... other parameters
)

model = LBMModel(config)
```

### Loading from Local Checkpoint

```python
from src.models.hf_lbm import LBMModel

model = LBMModel.from_pretrained_lbm_checkpoint(
    checkpoint_path="models/checkpoints/best_model.pt",
    config_path="config.yaml",
    encodings_path="data/processed/encodings.json"
)
```

### Batch Processing

The pipeline supports batch processing:

```python
user_sequences = [
    {'product_ids': [...], 'event_types': [...], ...},
    {'product_ids': [...], 'event_types': [...], ...},
    # ...
]

for inputs in user_sequences:
    results = pipeline(inputs)
    # Process results
```

## Next Steps

1. Train your model (if not already done)
2. Evaluate model performance
3. Upload to Hugging Face Hub
4. Enable Inference API
5. Integrate into your application

For more examples, see `examples/hf_usage.py`.
