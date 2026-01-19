# Large Behavioral Model (LBM)

## Model Description

The Large Behavioral Model (LBM) is a transformer-based neural network designed for e-commerce behavioral prediction. It predicts user actions, product recommendations, and purchase timing based on sequential user behavior patterns.

### Architecture

- **Model Type**: Transformer Encoder
- **Parameters**: 1M-2M+ parameters
- **Architecture Components**:
  - Multi-modal embedding layers (product, event, category, segment, temporal)
  - Transformer encoder with 4-6 layers
  - Multi-task output heads (action prediction, product ranking, timing regression)

### Key Features

- **Next Action Prediction**: Predicts user's next action (view/cart/purchase)
- **Product Recommendation**: Recommends top-K products with probability scores
- **Purchase Timing**: Predicts days until next purchase
- **User Segmentation**: Incorporates user segment information for personalized predictions

## Model Details

### Model Information

- **Developed by**: E-commerce LBM Team
- **Model Type**: Behavioral Transformer
- **Language**: Python/PyTorch
- **License**: MIT

### Training Data

- **Dataset**: E-commerce transaction data (October 2019)
- **Preprocessing**: User sequences, RFM features, product encodings
- **Training Split**: 70% train, 15% validation, 15% test

### Training Procedure

#### Pre-training
- **Task**: Masked Language Modeling (MLM)
- **Objective**: Predict masked products and events in sequences
- **Epochs**: 5

#### Fine-tuning
- **Task**: Next item prediction
- **Objective**: Multi-task learning (action + product + timing)
- **Epochs**: 5-10
- **Learning Rate**: 5e-5
- **Batch Size**: 16 (with gradient accumulation)

### Model Architecture

```
Input Embeddings:
├── Product Embedding (vocab_size × 256)
├── Event Embedding (3 × 16)
├── Category Embedding (vocab_size × 32)
├── Segment Embedding (8 × 32)
├── Hour Embedding (24 × 16)
├── Day Embedding (7 × 16)
└── Price Projection (1 × 16)

Transformer Encoder:
├── 4-6 Transformer Layers
│   ├── Multi-head Attention (8 heads)
│   └── Feed-forward Network (2048 dim)
└── Layer Normalization

Output Heads:
├── Action Head (hidden_dim × event_vocab_size)
├── Product Head (hidden_dim × product_vocab_size)
└── Timing Head (hidden_dim × 1)
```

## Usage

### Installation

```bash
pip install transformers huggingface-hub torch
```

### Loading from Hugging Face Hub

```python
from src.models.hf_lbm import LBMModel
from src.models.hf_tokenizer import LBMTokenizer
from src.models.hf_pipeline import LBMPipeline

# Load model and tokenizer
model = LBMModel.from_pretrained("your-username/lbm-model")
tokenizer = LBMTokenizer.from_pretrained("your-username/lbm-model")

# Or use pipeline for easy inference
pipeline = LBMPipeline(model="your-username/lbm-model")
```

### Basic Usage

```python
# Prepare inputs
inputs = {
    'product_ids': ['1000978', '1001588', '1001606'],
    'event_types': ['view', 'view', 'cart'],
    'category_ids': ['cat1', 'cat1', 'cat2'],  # optional
    'hours': [10, 14, 18],  # optional
    'days': [0, 0, 1],  # optional (0=Monday)
    'prices': [29.99, 49.99, 79.99],  # optional
    'segment_id': 0  # optional
}

# Predict next action
next_action = pipeline.predict_next_action(**inputs)
print(f"Next action: {next_action['predicted']}")
print(f"Probabilities: {next_action['probabilities']}")

# Predict next products
next_products = pipeline.predict_next_product(**inputs, top_k=10)
for product in next_products:
    print(f"Product {product['product_id']}: {product['score']:.4f}")

# Predict purchase timing
days_until_purchase = pipeline.predict_next_purchase(**inputs)
print(f"Days until next purchase: {days_until_purchase:.2f}")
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

## Performance

### Target Metrics

- **Next Action Accuracy**: > 65%
- **Product Recommendation NDCG@10**: > 0.45
- **Purchase Timing RMSE**: < 20% of mean LTV
- **API Response Time**: < 300ms

### Evaluation Metrics

- Accuracy, F1-score for action prediction
- NDCG@K, Recall@K, Precision@K for product ranking
- MAE, RMSE for timing prediction

## Limitations

- **Sequence Length**: Maximum 100 events per sequence
- **Vocabulary**: Fixed product/category vocabularies from training data
- **Temporal**: Predictions based on historical patterns, may not capture sudden trends
- **Cold Start**: Limited performance for users/products with minimal history

## Ethical Considerations

- **Privacy**: Model uses anonymized user IDs and product IDs
- **Bias**: May reflect biases in training data
- **Fairness**: Should be evaluated across different user segments

## Citation

```bibtex
@misc{lbm-model,
  title={Large Behavioral Model for E-commerce},
  author={E-commerce LBM Team},
  year={2024},
  howpublished={\url{https://huggingface.co/your-username/lbm-model}}
}
```

## Contact

For questions or issues, please open an issue on the repository or contact the maintainers.
