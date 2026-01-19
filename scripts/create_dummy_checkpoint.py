"""
Script to create a dummy/initialized model checkpoint for testing.
"""

import argparse
import json
from pathlib import Path
import torch
import yaml

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models.lbm import LargeBehavioralModel


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_dummy_checkpoint(
    output_path: str,
    config_path: str = "config.yaml",
    encodings_path: str = "data/processed/encodings.json"
):
    """
    Create a dummy checkpoint with initialized (untrained) model.
    
    Args:
        output_path: Path to save checkpoint
        config_path: Path to config.yaml
        encodings_path: Path to encodings.json
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("CREATING DUMMY MODEL CHECKPOINT")
    print("=" * 80)
    
    # Load config
    print(f"\n1. Loading config from {config_path}...")
    config = load_config(config_path)
    model_config = config['model']['lbm']
    
    # Load encodings
    print(f"\n2. Loading encodings from {encodings_path}...")
    if not Path(encodings_path).exists():
        print(f"Warning: Encodings file not found at {encodings_path}")
        print("Using default vocabulary sizes...")
        product_vocab_size = 50000
        event_vocab_size = 3
        category_vocab_size = 1000
    else:
        with open(encodings_path, 'r') as f:
            encodings = json.load(f)
        product_vocab_size = len(encodings.get('product', {}))
        event_vocab_size = len(encodings.get('event_type', {}))
        category_vocab_size = len(encodings.get('category', {}))
    
    print(f"   Product vocab size: {product_vocab_size:,}")
    print(f"   Event vocab size: {event_vocab_size}")
    print(f"   Category vocab size: {category_vocab_size:,}")
    
    # Create model
    print(f"\n3. Creating model...")
    model = LargeBehavioralModel(
        product_vocab_size=product_vocab_size,
        event_vocab_size=event_vocab_size,
        category_vocab_size=max(category_vocab_size, 1000),
        segment_vocab_size=model_config['num_segments'],
        embedding_dim=model_config['embedding_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_layers=model_config['num_layers'],
        num_heads=model_config['num_heads'],
        ff_dim=model_config['ff_dim'],
        dropout=model_config['dropout'],
        max_seq_length=model_config['max_seq_length'],
        num_segments=model_config['num_segments']
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    # Create checkpoint
    print(f"\n4. Saving checkpoint to {output_path}...")
    checkpoint = {
        'epoch': 0,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': None,  # No optimizer state for dummy checkpoint
        'scheduler_state_dict': None,
        'train_losses': [],
        'val_losses': [],
        'best_val_loss': float('inf'),
        'config': config
    }
    
    torch.save(checkpoint, output_path)
    
    print(f"\n✓ Dummy checkpoint created successfully!")
    print(f"\nNote: This is an untrained model. Use it for testing deployment.")
    print(f"To use a trained model, train first with:")
    print(f"  python -m src.training.train_lbm finetune")


def main():
    parser = argparse.ArgumentParser(description="Create dummy model checkpoint")
    parser.add_argument(
        "--output",
        type=str,
        default="models/checkpoints/dummy_model.pt",
        help="Output path for checkpoint"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml"
    )
    parser.add_argument(
        "--encodings",
        type=str,
        default="data/processed/encodings.json",
        help="Path to encodings.json"
    )
    
    args = parser.parse_args()
    
    try:
        create_dummy_checkpoint(
            output_path=args.output,
            config_path=args.config,
            encodings_path=args.encodings
        )
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
