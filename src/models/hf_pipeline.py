"""
Inference pipeline for Large Behavioral Model.
"""

import torch
from typing import Dict, List, Optional, Union
from transformers import Pipeline

from .hf_lbm import LBMModel, LBMConfig
from .hf_tokenizer import LBMTokenizer


class LBMPipeline(Pipeline):
    """
    Pipeline for LBM inference.
    
    Provides easy-to-use interface for making predictions.
    """
    
    def __init__(
        self,
        model: Union[LBMModel, str],
        tokenizer: Optional[LBMTokenizer] = None,
        device: Optional[Union[int, str]] = None,
        **kwargs
    ):
        """
        Initialize pipeline.
        
        Args:
            model: LBMModel instance or path to model
            tokenizer: LBMTokenizer instance (optional)
            device: Device to run inference on
        """
        # Load model if path provided
        if isinstance(model, str):
            model = LBMModel.from_pretrained(model)
        
        # Load tokenizer if not provided
        if tokenizer is None:
            if isinstance(model, str):
                tokenizer = LBMTokenizer.from_pretrained(model)
            else:
                tokenizer = LBMTokenizer()
        
        # Set device
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        model.to(device)
        model.eval()
        
        super().__init__(model=model, tokenizer=tokenizer, device=device, **kwargs)
    
    def _sanitize_parameters(self, **kwargs):
        """Sanitize pipeline parameters."""
        forward_kwargs = {}
        preprocess_kwargs = {}
        postprocess_kwargs = {}
        
        # Extract preprocessing params
        if 'top_k' in kwargs:
            postprocess_kwargs['top_k'] = kwargs.pop('top_k')
        
        if 'return_tensors' in kwargs:
            preprocess_kwargs['return_tensors'] = kwargs.pop('return_tensors')
        
        return preprocess_kwargs, forward_kwargs, postprocess_kwargs
    
    def preprocess(self, inputs: Dict, return_tensors: str = 'pt', **kwargs) -> Dict:
        """
        Preprocess inputs.
        
        Args:
            inputs: Dictionary with:
                - product_ids: List of product IDs
                - event_types: List of event types
                - category_ids: Optional list of category IDs
                - hours: Optional list of hours
                - days: Optional list of days
                - prices: Optional list of prices
                - segment_id: Optional segment ID
            return_tensors: 'pt' for PyTorch tensors
            
        Returns:
            Preprocessed inputs ready for model
        """
        encoded = self.tokenizer.encode_sequence(
            product_ids=inputs['product_ids'],
            event_types=inputs['event_types'],
            category_ids=inputs.get('category_ids'),
            hours=inputs.get('hours'),
            days=inputs.get('days'),
            prices=inputs.get('prices'),
            segment_id=inputs.get('segment_id'),
            return_tensors=return_tensors,
            **kwargs
        )
        
        return encoded
    
    def _forward(self, inputs: Dict, **kwargs) -> Dict:
        """
        Forward pass through model.
        
        Args:
            inputs: Preprocessed inputs
            
        Returns:
            Model outputs
        """
        # Move to device
        device_inputs = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                device_inputs[key] = value.to(self.device)
            else:
                device_inputs[key] = value
        
        # Forward pass
        with torch.no_grad():
            outputs = self.model(
                product_ids=device_inputs['product_ids'],
                event_types=device_inputs['event_types'],
                category_ids=device_inputs['category_ids'],
                segment_ids=device_inputs['segment_id'],
                hours=device_inputs['hours'],
                days=device_inputs['days'],
                prices=device_inputs['prices'],
                attention_mask=device_inputs.get('attention_mask')
            )
        
        return outputs
    
    def postprocess(self, outputs, top_k: int = 10, **kwargs) -> Dict:
        """
        Postprocess model outputs.
        
        Args:
            outputs: Model outputs
            top_k: Number of top products to return
            
        Returns:
            Dictionary with predictions
        """
        import torch.nn.functional as F
        
        # Get last timestep predictions
        last_idx = -1
        
        # Next action probabilities
        action_logits = outputs.action_logits[:, last_idx, :]
        action_probs = F.softmax(action_logits, dim=-1)
        action_probs_dict = {}
        for i, event_type in enumerate(self.tokenizer.id_to_event_type.values()):
            action_probs_dict[event_type] = float(action_probs[0, i].item())
        
        # Next product (top-k)
        product_logits = outputs.product_logits[:, last_idx, :]
        product_probs = F.softmax(product_logits, dim=-1)
        top_k_probs, top_k_indices = torch.topk(product_probs, k=min(top_k, product_probs.size(-1)), dim=-1)
        
        # Decode product IDs
        top_products = []
        for idx, prob in zip(top_k_indices[0].cpu().tolist(), top_k_probs[0].cpu().tolist()):
            product_id = self.tokenizer.id_to_product.get(idx, str(idx))
            top_products.append({
                'product_id': product_id,
                'score': float(prob)
            })
        
        # Next timing
        timing_pred = outputs.timing_pred[:, last_idx, 0]
        next_purchase_days = float(timing_pred[0].item())
        
        return {
            'next_action': {
                'predicted': max(action_probs_dict, key=action_probs_dict.get),
                'probabilities': action_probs_dict
            },
            'next_products': top_products,
            'next_purchase_days': max(0.0, next_purchase_days)  # Ensure non-negative
        }
    
    def predict_next_action(
        self,
        product_ids: List[Union[str, int]],
        event_types: List[str],
        category_ids: Optional[List[Union[str, int]]] = None,
        hours: Optional[List[int]] = None,
        days: Optional[List[int]] = None,
        prices: Optional[List[float]] = None,
        segment_id: Optional[int] = None
    ) -> Dict:
        """Predict next action."""
        inputs = {
            'product_ids': product_ids,
            'event_types': event_types,
            'category_ids': category_ids,
            'hours': hours,
            'days': days,
            'prices': prices,
            'segment_id': segment_id
        }
        return self(inputs)['next_action']
    
    def predict_next_product(
        self,
        product_ids: List[Union[str, int]],
        event_types: List[str],
        category_ids: Optional[List[Union[str, int]]] = None,
        hours: Optional[List[int]] = None,
        days: Optional[List[int]] = None,
        prices: Optional[List[float]] = None,
        segment_id: Optional[int] = None,
        top_k: int = 10
    ) -> List[Dict]:
        """Predict next products."""
        inputs = {
            'product_ids': product_ids,
            'event_types': event_types,
            'category_ids': category_ids,
            'hours': hours,
            'days': days,
            'prices': prices,
            'segment_id': segment_id
        }
        return self(inputs, top_k=top_k)['next_products']
    
    def predict_next_purchase(
        self,
        product_ids: List[Union[str, int]],
        event_types: List[str],
        category_ids: Optional[List[Union[str, int]]] = None,
        hours: Optional[List[int]] = None,
        days: Optional[List[int]] = None,
        prices: Optional[List[float]] = None,
        segment_id: Optional[int] = None
    ) -> float:
        """Predict days until next purchase."""
        inputs = {
            'product_ids': product_ids,
            'event_types': event_types,
            'category_ids': category_ids,
            'hours': hours,
            'days': days,
            'prices': prices,
            'segment_id': segment_id
        }
        return self(inputs)['next_purchase_days']
