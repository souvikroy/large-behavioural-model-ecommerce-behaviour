"""
Tokenizer/Preprocessor for Large Behavioral Model.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
from transformers import PreTrainedTokenizer
import torch


class LBMTokenizer(PreTrainedTokenizer):
    """
    Tokenizer for Large Behavioral Model.
    
    Handles encoding/decoding of:
    - Product IDs
    - Event types (view/cart/purchase)
    - Category IDs
    - Temporal features (hour, day)
    - Price normalization
    """
    
    def __init__(
        self,
        encodings_path: Optional[str] = None,
        max_seq_length: int = 100,
        price_mean: float = 0.0,
        price_std: float = 1.0,
        **kwargs
    ):
        """
        Initialize tokenizer.
        
        Args:
            encodings_path: Path to encodings.json file
            max_seq_length: Maximum sequence length
            price_mean: Mean price for normalization
            price_std: Standard deviation for price normalization
        """
        self.max_seq_length = max_seq_length
        self.price_mean = price_mean
        self.price_std = price_std
        
        # Load encodings
        if encodings_path is None:
            encodings_path = "data/processed/encodings.json"
        
        if Path(encodings_path).exists():
            with open(encodings_path, 'r') as f:
                self.encodings = json.load(f)
        else:
            # Default encodings if file doesn't exist
            self.encodings = {
                'event_type': {'view': 0, 'cart': 1, 'purchase': 2},
                'product': {},
                'category': {}
            }
        
        # Create reverse mappings
        self.event_type_to_id = self.encodings.get('event_type', {})
        self.id_to_event_type = {v: k for k, v in self.event_type_to_id.items()}
        
        self.product_to_id = self.encodings.get('product', {})
        self.id_to_product = {v: k for k, v in self.product_to_id.items()}
        
        self.category_to_id = self.encodings.get('category', {})
        self.id_to_category = {v: k for k, v in self.category_to_id.items()}
        
        # Set vocab sizes
        self.product_vocab_size = len(self.product_to_id)
        self.event_vocab_size = len(self.event_type_to_id)
        self.category_vocab_size = len(self.category_to_id)
        
        # Initialize parent class
        super().__init__(**kwargs)
    
    @property
    def vocab_size(self) -> int:
        """Return product vocabulary size."""
        return self.product_vocab_size
    
    def get_vocab(self) -> Dict[str, int]:
        """Return vocabulary dictionary."""
        return self.product_to_id.copy()
    
    def _tokenize(self, text: str, **kwargs):
        """Not used for LBM, but required by PreTrainedTokenizer."""
        return text.split()
    
    def _convert_token_to_id(self, token: str) -> int:
        """Convert product ID string to integer."""
        return self.product_to_id.get(token, 0)
    
    def _convert_id_to_token(self, index: int) -> str:
        """Convert integer to product ID string."""
        return self.id_to_product.get(index, "0")
    
    def encode_sequence(
        self,
        product_ids: List[Union[str, int]],
        event_types: List[str],
        category_ids: Optional[List[Union[str, int]]] = None,
        hours: Optional[List[int]] = None,
        days: Optional[List[int]] = None,
        prices: Optional[List[float]] = None,
        segment_id: Optional[int] = None,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: Optional[str] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Encode a sequence of events.
        
        Args:
            product_ids: List of product IDs (strings or ints)
            event_types: List of event type strings ('view', 'cart', 'purchase')
            category_ids: Optional list of category IDs
            hours: Optional list of hours (0-23)
            days: Optional list of days (0-6, Monday=0)
            prices: Optional list of prices
            segment_id: Optional segment ID for the user
            padding: Whether to pad sequences
            truncation: Whether to truncate long sequences
            return_tensors: 'pt' for PyTorch tensors, None for lists
            
        Returns:
            Dictionary with encoded tensors
        """
        seq_len = len(product_ids)
        
        # Truncate if needed
        if truncation and seq_len > self.max_seq_length:
            product_ids = product_ids[-self.max_seq_length:]
            event_types = event_types[-self.max_seq_length:]
            if category_ids:
                category_ids = category_ids[-self.max_seq_length:]
            if hours:
                hours = hours[-self.max_seq_length:]
            if days:
                days = days[-self.max_seq_length:]
            if prices:
                prices = prices[-self.max_seq_length:]
            seq_len = self.max_seq_length
        
        # Convert product IDs
        product_ids_encoded = []
        for pid in product_ids:
            if isinstance(pid, str):
                product_ids_encoded.append(self.product_to_id.get(pid, 0))
            else:
                product_ids_encoded.append(int(pid))
        
        # Convert event types
        event_types_encoded = []
        for et in event_types:
            event_types_encoded.append(self.event_type_to_id.get(et.lower(), 0))
        
        # Convert category IDs
        if category_ids is None:
            category_ids_encoded = [0] * seq_len
        else:
            category_ids_encoded = []
            for cid in category_ids:
                if isinstance(cid, str):
                    category_ids_encoded.append(self.category_to_id.get(cid, 0))
                else:
                    category_ids_encoded.append(int(cid))
        
        # Handle temporal features
        if hours is None:
            hours = [0] * seq_len
        if days is None:
            days = [0] * seq_len
        if prices is None:
            prices = [0.0] * seq_len
        
        # Normalize prices
        prices_normalized = [(p - self.price_mean) / self.price_std if self.price_std > 0 else p 
                            for p in prices]
        
        # Pad if needed
        if padding and seq_len < self.max_seq_length:
            pad_len = self.max_seq_length - seq_len
            product_ids_encoded.extend([0] * pad_len)
            event_types_encoded.extend([0] * pad_len)
            category_ids_encoded.extend([0] * pad_len)
            hours.extend([0] * pad_len)
            days.extend([0] * pad_len)
            prices_normalized.extend([0.0] * pad_len)
        
        # Create attention mask
        attention_mask = [1] * seq_len
        if padding and seq_len < self.max_seq_length:
            attention_mask.extend([0] * (self.max_seq_length - seq_len))
        
        # Convert to tensors if requested
        result = {
            'product_ids': product_ids_encoded,
            'event_types': event_types_encoded,
            'category_ids': category_ids_encoded,
            'hours': hours,
            'days': days,
            'prices': prices_normalized,
            'attention_mask': attention_mask
        }
        
        if segment_id is not None:
            result['segment_id'] = segment_id
        else:
            result['segment_id'] = 0
        
        if return_tensors == 'pt':
            result = {
                'product_ids': torch.tensor([result['product_ids']], dtype=torch.long),
                'event_types': torch.tensor([result['event_types']], dtype=torch.long),
                'category_ids': torch.tensor([result['category_ids']], dtype=torch.long),
                'hours': torch.tensor([result['hours']], dtype=torch.long),
                'days': torch.tensor([result['days']], dtype=torch.long),
                'prices': torch.tensor([result['prices']], dtype=torch.float32),
                'attention_mask': torch.tensor([result['attention_mask']], dtype=torch.long),
                'segment_id': torch.tensor([result['segment_id']], dtype=torch.long)
            }
        
        return result
    
    def decode_sequence(
        self,
        product_ids: List[int],
        event_types: List[int],
        category_ids: Optional[List[int]] = None
    ) -> Dict[str, List]:
        """
        Decode encoded sequences back to readable format.
        
        Args:
            product_ids: List of encoded product IDs
            event_types: List of encoded event types
            category_ids: Optional list of encoded category IDs
            
        Returns:
            Dictionary with decoded sequences
        """
        decoded = {
            'product_ids': [self.id_to_product.get(pid, str(pid)) for pid in product_ids],
            'event_types': [self.id_to_event_type.get(et, 'view') for et in event_types]
        }
        
        if category_ids:
            decoded['category_ids'] = [self.id_to_category.get(cid, str(cid)) for cid in category_ids]
        
        return decoded
    
    def save_pretrained(self, save_directory: str, **kwargs):
        """Save tokenizer to directory."""
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save encodings
        encodings_path = save_path / "encodings.json"
        with open(encodings_path, 'w') as f:
            json.dump(self.encodings, f, indent=2)
        
        # Save tokenizer config
        tokenizer_config = {
            'max_seq_length': self.max_seq_length,
            'price_mean': self.price_mean,
            'price_std': self.price_std,
            'product_vocab_size': self.product_vocab_size,
            'event_vocab_size': self.event_vocab_size,
            'category_vocab_size': self.category_vocab_size
        }
        
        config_path = save_path / "tokenizer_config.json"
        with open(config_path, 'w') as f:
            json.dump(tokenizer_config, f, indent=2)
    
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, Path], **kwargs):
        """Load tokenizer from directory or Hugging Face Hub."""
        if isinstance(pretrained_model_name_or_path, str):
            model_path = Path(pretrained_model_name_or_path)
        else:
            model_path = pretrained_model_name_or_path
        
        # Check if it's a local path
        if model_path.exists():
            encodings_path = model_path / "encodings.json"
            config_path = model_path / "tokenizer_config.json"
            
            if config_path.exists():
                with open(config_path, 'r') as f:
                    config = json.load(f)
                
                tokenizer = cls(
                    encodings_path=str(encodings_path) if encodings_path.exists() else None,
                    max_seq_length=config.get('max_seq_length', 100),
                    price_mean=config.get('price_mean', 0.0),
                    price_std=config.get('price_std', 1.0),
                    **kwargs
                )
            else:
                tokenizer = cls(
                    encodings_path=str(encodings_path) if encodings_path.exists() else None,
                    **kwargs
                )
        else:
            # Try loading from Hugging Face Hub
            try:
                from huggingface_hub import hf_hub_download
                encodings_path = hf_hub_download(
                    repo_id=pretrained_model_name_or_path,
                    filename="encodings.json"
                )
                config_path = hf_hub_download(
                    repo_id=pretrained_model_name_or_path,
                    filename="tokenizer_config.json"
                )
                
                with open(config_path, 'r') as f:
                    config = json.load(f)
                
                tokenizer = cls(
                    encodings_path=encodings_path,
                    max_seq_length=config.get('max_seq_length', 100),
                    price_mean=config.get('price_mean', 0.0),
                    price_std=config.get('price_std', 1.0),
                    **kwargs
                )
            except Exception as e:
                raise ValueError(f"Could not load tokenizer from {pretrained_model_name_or_path}: {e}")
        
        return tokenizer
