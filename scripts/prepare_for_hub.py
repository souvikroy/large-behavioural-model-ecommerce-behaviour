"""
Script to prepare model artifacts for Hugging Face Hub upload.
"""

import argparse
import json
from pathlib import Path
import yaml

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models.hf_lbm import LBMModel, LBMConfig
from src.models.hf_tokenizer import LBMTokenizer


def validate_model_structure(model_dir: str) -> bool:
    """
    Validate that model directory has required files.
    
    Args:
        model_dir: Path to model directory
        
    Returns:
        True if valid, False otherwise
    """
    model_path = Path(model_dir)
    required_files = [
        "config.json",
        "pytorch_model.bin",
        "tokenizer_config.json",
        "encodings.json"
    ]
    
    missing_files = []
    for file in required_files:
        if not (model_path / file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"Missing required files: {missing_files}")
        return False
    
    print("Model structure is valid")
    return True


def prepare_model(
    checkpoint_path: str,
    output_dir: str,
    config_path: str = "config.yaml",
    encodings_path: str = "data/processed/encodings.json"
):
    """
    Prepare model for Hub upload.
    
    Args:
        checkpoint_path: Path to checkpoint
        output_dir: Output directory
        config_path: Path to config.yaml
        encodings_path: Path to encodings.json
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("PREPARING MODEL FOR HUGGING FACE HUB")
    print("=" * 80)
    
    # Check inputs
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    encodings_file = Path(encodings_path)
    if not encodings_file.exists():
        raise FileNotFoundError(f"Encodings not found: {encodings_path}")
    
    print(f"\n1. Loading model from checkpoint: {checkpoint_path}")
    model = LBMModel.from_pretrained_lbm_checkpoint(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        encodings_path=encodings_path
    )
    
    print(f"\n2. Saving model to: {output_dir}")
    model.save_pretrained(output_dir)
    
    print(f"\n3. Saving tokenizer to: {output_dir}")
    tokenizer = LBMTokenizer(encodings_path=encodings_path)
    tokenizer.save_pretrained(output_dir)
    
    print(f"\n4. Validating model structure...")
    if validate_model_structure(output_dir):
        print("\n✓ Model successfully prepared for Hugging Face Hub!")
        print(f"\nNext steps:")
        print(f"  1. Review files in {output_dir}")
        print(f"  2. Run: python scripts/push_to_hub.py --repo-id YOUR_USERNAME/YOUR_MODEL_NAME")
        print(f"     Or upload manually to https://huggingface.co/new")
    else:
        print("\n✗ Model preparation incomplete. Please check errors above.")
    
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Prepare LBM model for Hugging Face Hub")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/checkpoints/best_model.pt",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/hf_model",
        help="Output directory for prepared model"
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
        prepare_model(
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
            config_path=args.config,
            encodings_path=args.encodings
        )
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
