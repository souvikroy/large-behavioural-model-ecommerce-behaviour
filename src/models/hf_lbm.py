"""
Hugging Face compatible wrapper for Large Behavioral Model (LBM).
"""

import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import ModelOutput
from typing import Dict, Optional, Tuple
import json
from pathlib import Path

from .lbm import LargeBehavioralModel, PositionalEncoding, TransformerBlock


class LBMConfig(PretrainedConfig):
    """Configuration for Large Behavioral Model."""
    
    model_type = "lbm"
    
    def __init__(
        self,
        product_vocab_size: int = 50000,
        event_vocab_size: int = 3,
        category_vocab_size: int = 1000,
        segment_vocab_size: int = 8,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        max_seq_length: int = 100,
        num_segments: int = 8,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.product_vocab_size = product_vocab_size
        self.event_vocab_size = event_vocab_size
        self.category_vocab_size = category_vocab_size
        self.segment_vocab_size = segment_vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout = dropout
        self.max_seq_length = max_seq_length
        self.num_segments = num_segments


class LBMModelOutput(ModelOutput):
    """Output class for LBM model."""
    
    action_logits: torch.Tensor = None
    product_logits: torch.Tensor = None
    timing_pred: torch.Tensor = None
    hidden_states: Optional[torch.Tensor] = None


class LBMModel(PreTrainedModel):
    """
    Hugging Face compatible wrapper for Large Behavioral Model.
    
    This model wraps the original LargeBehavioralModel to make it compatible
    with Hugging Face Transformers ecosystem.
    """
    
    config_class = LBMConfig
    
    def __init__(self, config: LBMConfig):
        super().__init__(config)
        
        # Create the underlying LBM model
        self.lbm = LargeBehavioralModel(
            product_vocab_size=config.product_vocab_size,
            event_vocab_size=config.event_vocab_size,
            category_vocab_size=config.category_vocab_size,
            segment_vocab_size=config.segment_vocab_size,
            embedding_dim=config.embedding_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            ff_dim=config.ff_dim,
            dropout=config.dropout,
            max_seq_length=config.max_seq_length,
            num_segments=config.num_segments
        )
    
    def forward(
        self,
        product_ids: torch.Tensor,
        event_types: torch.Tensor,
        category_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        hours: torch.Tensor,
        days: torch.Tensor,
        prices: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        **kwargs
    ) -> LBMModelOutput:
        """
        Forward pass.
        
        Args:
            product_ids: [batch_size, seq_len]
            event_types: [batch_size, seq_len]
            category_ids: [batch_size, seq_len]
            segment_ids: [batch_size]
            hours: [batch_size, seq_len]
            days: [batch_size, seq_len]
            prices: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len] - 1 for valid tokens, 0 for padding
            return_dict: Whether to return a ModelOutput or tuple
            
        Returns:
            LBMModelOutput or tuple
        """
        # Convert attention_mask to src_mask format (inverted for LBM)
        src_mask = None
        if attention_mask is not None:
            # LBM expects True for positions to attend to, False for masked
            src_mask = ~attention_mask.bool()
        
        # Forward through LBM
        outputs = self.lbm(
            product_ids=product_ids,
            event_types=event_types,
            category_ids=category_ids,
            segment_ids=segment_ids,
            hours=hours,
            days=days,
            prices=prices,
            mask=src_mask
        )
        
        if not return_dict:
            return (
                outputs['action_logits'],
                outputs['product_logits'],
                outputs['timing_pred'],
                outputs.get('hidden_states')
            )
        
        return LBMModelOutput(
            action_logits=outputs['action_logits'],
            product_logits=outputs['product_logits'],
            timing_pred=outputs['timing_pred'],
            hidden_states=outputs.get('hidden_states')
        )
    
    def predict_next(
        self,
        product_ids: torch.Tensor,
        event_types: torch.Tensor,
        category_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        hours: torch.Tensor,
        days: torch.Tensor,
        prices: torch.Tensor,
        top_k: int = 10
    ) -> Dict[str, torch.Tensor]:
        """
        Predict next action, product, and timing.
        
        This is a convenience method that uses the underlying LBM's predict_next.
        """
        return self.lbm.predict_next(
            product_ids, event_types, category_ids, segment_ids,
            hours, days, prices, top_k=top_k
        )
    
    @classmethod
    def from_pretrained_lbm_checkpoint(
        cls,
        checkpoint_path: str,
        config_path: Optional[str] = None,
        encodings_path: Optional[str] = None
    ):
        """
        Load model from a local LBM checkpoint.
        
        This method helps convert existing LBM checkpoints to Hugging Face format.
        
        Args:
            checkpoint_path: Path to .pt checkpoint file
            config_path: Path to config.yaml (optional, will try to find it)
            encodings_path: Path to encodings.json (optional, will try to find it)
        """
        import yaml
        
        # Load config
        if config_path is None:
            config_path = "config.yaml"
        
        if not Path(config_path).exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            yaml_config = yaml.safe_load(f)
        
        # Load encodings to get vocab sizes
        if encodings_path is None:
            encodings_path = "data/processed/encodings.json"
        
        if not Path(encodings_path).exists():
            raise FileNotFoundError(f"Encodings file not found: {encodings_path}")
        
        with open(encodings_path, 'r') as f:
            encodings = json.load(f)
        
        # Create HF config
        model_config = yaml_config['model']['lbm']
        hf_config = LBMConfig(
            product_vocab_size=len(encodings.get('product', {})),
            event_vocab_size=len(encodings.get('event_type', {})),
            category_vocab_size=len(encodings.get('category', {})),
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
        
        # Create model
        model = cls(hf_config)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # Handle state_dict keys - check if they have 'lbm.' prefix or not
        # If checkpoint is from LargeBehavioralModel directly, add 'lbm.' prefix
        first_key = next(iter(state_dict.keys()))
        if not first_key.startswith('lbm.'):
            # Add 'lbm.' prefix to all keys
            new_state_dict = {}
            for key, value in state_dict.items():
                new_state_dict[f'lbm.{key}'] = value
            state_dict = new_state_dict
        
        # Filter out keys with size mismatches (e.g., vocab size differences)
        model_state_dict = model.state_dict()
        filtered_state_dict = {}
        skipped_keys = []
        
        for key, value in state_dict.items():
            if key in model_state_dict:
                if model_state_dict[key].shape == value.shape:
                    filtered_state_dict[key] = value
                else:
                    skipped_keys.append(f"{key} (shape mismatch: {value.shape} vs {model_state_dict[key].shape})")
            else:
                skipped_keys.append(f"{key} (not in model)")
        
        if skipped_keys:
            print(f"Warning: Skipped {len(skipped_keys)} keys due to mismatches (using random initialization)")
        
        # Load filtered state dict
        model.load_state_dict(filtered_state_dict, strict=False)
        model.eval()
        return model
