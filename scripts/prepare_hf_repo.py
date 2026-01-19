"""
Script to prepare a clean Hugging Face repository with only necessary files.

This script creates a directory with only the files needed for Hugging Face Hub,
excluding source code, data, and other unnecessary files.
"""

import argparse
import shutil
from pathlib import Path
import json


def prepare_hf_repository(
    model_dir: str,
    output_dir: str,
    include_model_card: bool = True,
    include_custom_code: bool = False
):
    """
    Prepare a clean Hugging Face repository.
    
    Args:
        model_dir: Directory with prepared HF model (from prepare_for_hub.py)
        output_dir: Output directory for clean repository
        include_model_card: Whether to include MODEL_CARD.md as README.md
        include_custom_code: Whether to include custom model code (hf_lbm.py, etc.)
    """
    model_path = Path(model_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("PREPARING CLEAN HUGGING FACE REPOSITORY")
    print("=" * 80)
    
    # Essential files to copy
    essential_files = [
        "config.json",
        "pytorch_model.bin",
        "tokenizer_config.json",
        "encodings.json"
    ]
    
    # Check for safetensors format
    if (model_path / "model.safetensors").exists():
        essential_files.append("model.safetensors")
    
    print(f"\n1. Copying essential model files...")
    copied_files = []
    for file in essential_files:
        src = model_path / file
        if src.exists():
            dst = output_path / file
            shutil.copy2(src, dst)
            copied_files.append(file)
            print(f"   ✓ {file}")
        else:
            print(f"   ✗ {file} (not found)")
    
    # Copy model card as README.md
    if include_model_card:
        model_card_src = Path("MODEL_CARD.md")
        if model_card_src.exists():
            readme_dst = output_path / "README.md"
            shutil.copy2(model_card_src, readme_dst)
            print(f"\n2. Copying MODEL_CARD.md as README.md...")
            print(f"   ✓ README.md")
        else:
            print(f"\n2. MODEL_CARD.md not found, skipping...")
    
    # Copy custom model code if needed
    if include_custom_code:
        print(f"\n3. Copying custom model code...")
        custom_files = [
            "src/models/hf_lbm.py",
            "src/models/hf_tokenizer.py",
            "src/models/hf_pipeline.py",
            "src/models/hf_inference.py",
            "src/models/lbm.py"
        ]
        
        # Create src/models directory in output
        (output_path / "src" / "models").mkdir(parents=True, exist_ok=True)
        
        for file in custom_files:
            src = Path(file)
            if src.exists():
                # Maintain directory structure
                rel_path = src.relative_to(Path("."))
                dst = output_path / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                print(f"   ✓ {file}")
    
    # Create .gitignore for HF repo
    print(f"\n4. Creating .gitignore for Hugging Face...")
    gitignore_content = """# Hugging Face Hub .gitignore
# Ignore everything by default
*

# But include essential model files
!config.json
!pytorch_model.bin
!model.safetensors
!tokenizer_config.json
!encodings.json
!README.md
!.gitattributes

# Include model card if separate
!MODEL_CARD.md

# Include custom code if present
!*.py
!src/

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
.pytest_cache/
*.egg-info/
dist/
build/
.env
.venv/
venv/
*.ipynb
.ipynb_checkpoints/
.DS_Store
.vscode/
.idea/
*.swp
*.swo
*~
*.zip
*.tar
*.tar.gz
*.gz
"""
    
    gitignore_path = output_path / ".gitignore"
    with open(gitignore_path, 'w') as f:
        f.write(gitignore_content)
    print(f"   ✓ .gitignore")
    
    # Create .gitattributes for LFS (if model is large)
    model_bin_path = output_path / "pytorch_model.bin"
    if model_bin_path.exists():
        model_size_mb = model_bin_path.stat().st_size / (1024 * 1024)
        if model_size_mb > 100:  # If model > 100MB, use LFS
            print(f"\n5. Creating .gitattributes for Git LFS (model size: {model_size_mb:.1f} MB)...")
            gitattributes_content = """*.bin filter=lfs diff=lfs merge=lfs -text
*.safetensors filter=lfs diff=lfs merge=lfs -text
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
"""
            gitattributes_path = output_path / ".gitattributes"
            with open(gitattributes_path, 'w') as f:
                f.write(gitattributes_content)
            print(f"   ✓ .gitattributes")
    
    print(f"\n" + "=" * 80)
    print(f"✓ Clean repository prepared in: {output_dir}")
    print(f"\nFiles included:")
    for file in copied_files:
        print(f"  - {file}")
    if include_model_card:
        print(f"  - README.md")
    if include_custom_code:
        print(f"  - Custom model code (src/models/)")
    print(f"  - .gitignore")
    
    print(f"\nNext steps:")
    print(f"  1. Review files in {output_dir}")
    print(f"  2. Initialize git repo: cd {output_dir} && git init")
    print(f"  3. Add files: git add .")
    print(f"  4. Commit: git commit -m 'Add model files'")
    print(f"  5. Push to HF Hub: git push origin main")
    print(f"\nOr use: python scripts/push_to_hub.py --repo-id YOUR_USERNAME/MODEL_NAME")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare clean Hugging Face repository"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models/hf_model",
        help="Directory with prepared HF model"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/hf_repo",
        help="Output directory for clean repository"
    )
    parser.add_argument(
        "--include-model-card",
        action="store_true",
        default=True,
        help="Include MODEL_CARD.md as README.md"
    )
    parser.add_argument(
        "--include-custom-code",
        action="store_true",
        help="Include custom model code (hf_lbm.py, etc.)"
    )
    
    args = parser.parse_args()
    
    try:
        prepare_hf_repository(
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            include_model_card=args.include_model_card,
            include_custom_code=args.include_custom_code
        )
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
