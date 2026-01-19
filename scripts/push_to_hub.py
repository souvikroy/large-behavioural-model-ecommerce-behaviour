"""
Script to push LBM model to Hugging Face Hub.
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Optional
import torch
import yaml
from huggingface_hub import HfApi, upload_folder, create_repo
from huggingface_hub.utils import RepositoryNotFoundError

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models.hf_lbm import LBMModel, LBMConfig
from src.models.hf_tokenizer import LBMTokenizer


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def prepare_model_for_hub(
    checkpoint_path: str,
    output_dir: str,
    config_path: str = "config.yaml",
    encodings_path: str = "data/processed/encodings.json"
):
    """
    Prepare model artifacts for Hugging Face Hub.
    
    Args:
        checkpoint_path: Path to model checkpoint
        output_dir: Directory to save prepared model
        config_path: Path to config.yaml
        encodings_path: Path to encodings.json
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model from {checkpoint_path}...")
    
    # Load model using the from_pretrained_lbm_checkpoint method
    model = LBMModel.from_pretrained_lbm_checkpoint(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        encodings_path=encodings_path
    )
    
    print("Saving model in Hugging Face format...")
    model.save_pretrained(output_dir)
    
    # Save tokenizer
    print("Saving tokenizer...")
    tokenizer = LBMTokenizer(encodings_path=encodings_path)
    tokenizer.save_pretrained(output_dir)
    
    print(f"Model prepared in {output_dir}")
    return model, tokenizer


def push_to_hub(
    repo_id: str,
    local_dir: str,
    token: Optional[str] = None,
    private: bool = False,
    create_repo_if_not_exists: bool = True,
    clean_repo: bool = True
):
    """
    Push model to Hugging Face Hub.
    
    Args:
        repo_id: Repository ID (e.g., "username/model-name")
        local_dir: Local directory with model files
        token: Hugging Face token (optional, will use cached token if not provided)
        private: Whether repository should be private
        create_repo_if_not_exists: Whether to create repo if it doesn't exist
        clean_repo: Whether to prepare a clean repo with only necessary files
    """
    api = HfApi(token=token)
    
    # Prepare clean repository if requested
    if clean_repo:
        import tempfile
        clean_dir = tempfile.mkdtemp(prefix="hf_repo_")
        print(f"Preparing clean repository in {clean_dir}...")
        
        # Copy only essential files
        model_path = Path(local_dir)
        essential_files = [
            "config.json",
            "pytorch_model.bin",
            "model.safetensors",
            "tokenizer_config.json",
            "encodings.json"
        ]
        
        Path(clean_dir).mkdir(parents=True, exist_ok=True)
        copied_files = []
        
        for file in essential_files:
            src = model_path / file
            if src.exists():
                dst = Path(clean_dir) / file
                shutil.copy2(src, dst)
                copied_files.append(file)
        
        # Copy MODEL_CARD.md as README.md if exists
        model_card = Path("MODEL_CARD.md")
        if model_card.exists():
            shutil.copy2(model_card, Path(clean_dir) / "README.md")
            copied_files.append("README.md")
        
        # Create .gitignore
        gitignore_content = """# Ignore everything by default
*
# But include essential files
!config.json
!pytorch_model.bin
!model.safetensors
!tokenizer_config.json
!encodings.json
!README.md
!.gitattributes
!MODEL_CARD.md
# Exclude unnecessary files
.git/
*.pt
*.pth
*.ckpt
*.pkl
*.parquet
*.csv
*.log
*.pyc
__pycache__/
.DS_Store
*.swp
*.swo
"""
        with open(Path(clean_dir) / ".gitignore", 'w') as f:
            f.write(gitignore_content)
        
        print(f"Copied {len(copied_files)} files to clean repository")
        local_dir = clean_dir
    
    # Check if repo exists
    repo_exists = True
    try:
        api.repo_info(repo_id)
    except RepositoryNotFoundError:
        repo_exists = False
    
    # Create repo if needed
    if not repo_exists and create_repo_if_not_exists:
        print(f"Creating repository {repo_id}...")
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    
    # Upload files
    print(f"Uploading model to {repo_id}...")
    upload_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        token=token
    )
    
    print(f"Model successfully uploaded to https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Push LBM model to Hugging Face Hub")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/checkpoints/best_model.pt",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Hugging Face repository ID (e.g., username/model-name)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/hf_model",
        help="Temporary directory for prepared model"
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
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face token (optional, will use cached token)"
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make repository private"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only prepare model, don't push to Hub"
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Don't prepare clean repo (include all files)"
    )
    
    args = parser.parse_args()
    
    # Check if checkpoint exists (only if we need to prepare)
    if not args.prepare_only:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.exists() and args.output_dir == "models/hf_model":
            print(f"Warning: Checkpoint not found at {checkpoint_path}")
            print("You may want to create a dummy checkpoint first using scripts/create_dummy_checkpoint.py")
            print("Or use --output-dir to specify an already-prepared model directory")
            # Check if output_dir exists and has model files
            output_path = Path(args.output_dir)
            if not output_path.exists() or not (output_path / "config.json").exists():
                print("Error: No checkpoint found and output directory doesn't contain model files")
                return
    
    # Check if model is already prepared
    output_path = Path(args.output_dir)
    model_already_prepared = output_path.exists() and (output_path / "config.json").exists()
    
    if not model_already_prepared:
        # Prepare model
        if not checkpoint_path.exists():
            print(f"Error: Checkpoint not found at {checkpoint_path}")
            print("Please provide a valid checkpoint or use --output-dir with an already-prepared model")
            return
        
        try:
            model, tokenizer = prepare_model_for_hub(
                checkpoint_path=str(checkpoint_path),
                output_dir=args.output_dir,
                config_path=args.config,
                encodings_path=args.encodings
            )
        except Exception as e:
            print(f"Error preparing model: {e}")
            return
    else:
        print(f"Model already prepared in {args.output_dir}, skipping preparation...")
    
    # Push to Hub if requested
    if not args.prepare_only:
        try:
            push_to_hub(
                repo_id=args.repo_id,
                local_dir=args.output_dir,
                token=args.token,
                private=args.private,
                clean_repo=not args.no_clean
            )
        except Exception as e:
            print(f"Error pushing to Hub: {e}")
            print(f"Model files are available in {args.output_dir}")
            print("You can manually upload them or try again later")


if __name__ == "__main__":
    main()
