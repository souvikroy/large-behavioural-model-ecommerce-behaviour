"""
Examples of using LBM model with Hugging Face.

This script demonstrates:
1. Loading model from local checkpoint
2. Loading model from Hugging Face Hub
3. Using the pipeline for inference
4. Using Inference API
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.hf_lbm import LBMModel, LBMConfig
from src.models.hf_tokenizer import LBMTokenizer
from src.models.hf_pipeline import LBMPipeline


def example_1_load_from_checkpoint():
    """Example 1: Load model from local checkpoint."""
    print("=" * 80)
    print("Example 1: Loading from Local Checkpoint")
    print("=" * 80)
    
    checkpoint_path = "models/checkpoints/best_model.pt"
    
    if not Path(checkpoint_path).exists():
        print(f"Checkpoint not found at {checkpoint_path}")
        print("Create a dummy checkpoint first:")
        print("  python scripts/create_dummy_checkpoint.py")
        return
    
    # Load model
    model = LBMModel.from_pretrained_lbm_checkpoint(checkpoint_path)
    print(f"✓ Model loaded successfully")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Load tokenizer
    tokenizer = LBMTokenizer()
    print(f"✓ Tokenizer loaded")
    
    return model, tokenizer


def example_2_load_from_hub():
    """Example 2: Load model from Hugging Face Hub."""
    print("\n" + "=" * 80)
    print("Example 2: Loading from Hugging Face Hub")
    print("=" * 80)
    
    # Replace with your actual repo ID after uploading
    repo_id = "your-username/lbm-model"
    
    print(f"Loading model from {repo_id}...")
    print("(This will work after you upload the model to Hub)")
    
    try:
        model = LBMModel.from_pretrained(repo_id)
        tokenizer = LBMTokenizer.from_pretrained(repo_id)
        print("✓ Model and tokenizer loaded from Hub")
        return model, tokenizer
    except Exception as e:
        print(f"✗ Error: {e}")
        print("Make sure you've uploaded the model to Hugging Face Hub first")
        return None, None


def example_3_using_pipeline():
    """Example 3: Using the pipeline for easy inference."""
    print("\n" + "=" * 80)
    print("Example 3: Using Pipeline")
    print("=" * 80)
    
    # Create pipeline (will use local checkpoint if available)
    checkpoint_path = "models/checkpoints/best_model.pt"
    
    if not Path(checkpoint_path).exists():
        print(f"Checkpoint not found. Creating pipeline with initialized model...")
        # Create model from config
        config = LBMConfig()
        model = LBMModel(config)
        pipeline = LBMPipeline(model=model)
    else:
        model = LBMModel.from_pretrained_lbm_checkpoint(checkpoint_path)
        pipeline = LBMPipeline(model=model)
    
    # Prepare sample inputs
    inputs = {
        'product_ids': ['1000978', '1001588', '1001606'],
        'event_types': ['view', 'view', 'cart'],
        'category_ids': ['cat1', 'cat1', 'cat2'],
        'hours': [10, 14, 18],
        'days': [0, 0, 1],  # Monday, Monday, Tuesday
        'prices': [29.99, 49.99, 79.99],
        'segment_id': 0
    }
    
    print("\nInput sequence:")
    for i, (pid, et) in enumerate(zip(inputs['product_ids'], inputs['event_types'])):
        print(f"  Step {i+1}: {et} product {pid}")
    
    # Make predictions
    print("\nMaking predictions...")
    results = pipeline(inputs)
    
    print("\nPredictions:")
    print(f"  Next Action: {results['next_action']['predicted']}")
    print(f"    Probabilities:")
    for action, prob in results['next_action']['probabilities'].items():
        print(f"      {action}: {prob:.4f}")
    
    print(f"\n  Top 5 Products:")
    for i, product in enumerate(results['next_products'][:5], 1):
        print(f"    {i}. Product {product['product_id']}: {product['score']:.4f}")
    
    print(f"\n  Days until next purchase: {results['next_purchase_days']:.2f}")
    
    return pipeline


def example_4_inference_api():
    """Example 4: Using Hugging Face Inference API."""
    print("\n" + "=" * 80)
    print("Example 4: Using Inference API")
    print("=" * 80)
    
    print("""
To use the Inference API, you need to:

1. Upload your model to Hugging Face Hub:
   python scripts/push_to_hub.py --repo-id your-username/lbm-model

2. Enable Inference API on your model page

3. Use the API:
   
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
   
   print(output)
    """)


def example_5_batch_processing():
    """Example 5: Batch processing multiple users."""
    print("\n" + "=" * 80)
    print("Example 5: Batch Processing")
    print("=" * 80)
    
    # Create pipeline
    checkpoint_path = "models/checkpoints/best_model.pt"
    if Path(checkpoint_path).exists():
        model = LBMModel.from_pretrained_lbm_checkpoint(checkpoint_path)
        pipeline = LBMPipeline(model=model)
    else:
        config = LBMConfig()
        model = LBMModel(config)
        pipeline = LBMPipeline(model=model)
    
    # Multiple user sequences
    user_sequences = [
        {
            'product_ids': ['1000978', '1001588'],
            'event_types': ['view', 'view'],
            'segment_id': 0
        },
        {
            'product_ids': ['1001606', '1002042', '1002062'],
            'event_types': ['view', 'cart', 'purchase'],
            'segment_id': 1
        },
        {
            'product_ids': ['1002098', '1002099'],
            'event_types': ['view', 'cart'],
            'segment_id': 2
        }
    ]
    
    print(f"Processing {len(user_sequences)} user sequences...\n")
    
    for i, inputs in enumerate(user_sequences, 1):
        print(f"User {i}:")
        results = pipeline(inputs)
        print(f"  Next action: {results['next_action']['predicted']}")
        print(f"  Top product: {results['next_products'][0]['product_id']}")
        print(f"  Days until purchase: {results['next_purchase_days']:.2f}\n")


def main():
    """Run all examples."""
    print("\n" + "=" * 80)
    print("LBM Hugging Face Usage Examples")
    print("=" * 80)
    
    # Example 1: Load from checkpoint
    model, tokenizer = example_1_load_from_checkpoint()
    
    # Example 2: Load from Hub (commented out until model is uploaded)
    # example_2_load_from_hub()
    
    # Example 3: Using pipeline
    pipeline = example_3_using_pipeline()
    
    # Example 4: Inference API instructions
    example_4_inference_api()
    
    # Example 5: Batch processing
    example_5_batch_processing()
    
    print("\n" + "=" * 80)
    print("Examples completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
