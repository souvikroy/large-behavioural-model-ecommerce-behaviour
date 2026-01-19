"""
Inference API handler for Hugging Face Inference API compatibility.
"""

import json
from typing import Dict, Any, Optional, Union
from pathlib import Path

from .hf_pipeline import LBMPipeline


class LBMInferenceHandler:
    """
    Handler for Hugging Face Inference API.
    
    Provides REST API compatible interface for inference.
    """
    
    def __init__(self, model_path: Optional[str] = None, pipeline: Optional[LBMPipeline] = None):
        """
        Initialize inference handler.
        
        Args:
            model_path: Path to model (optional if pipeline provided)
            pipeline: LBMPipeline instance (optional if model_path provided)
        """
        if pipeline is None:
            if model_path is None:
                raise ValueError("Either model_path or pipeline must be provided")
            self.pipeline = LBMPipeline(model=model_path)
        else:
            self.pipeline = pipeline
    
    def __call__(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle inference request.
        
        Expected input format:
        {
            "product_ids": ["1000978", "1001588", ...],
            "event_types": ["view", "cart", "purchase", ...],
            "category_ids": ["cat1", "cat2", ...],  # optional
            "hours": [10, 14, 18, ...],  # optional
            "days": [0, 1, 2, ...],  # optional (0=Monday)
            "prices": [29.99, 49.99, ...],  # optional
            "segment_id": 0,  # optional
            "task": "all"  # "action", "product", "timing", or "all"
        }
        
        Returns:
            Dictionary with predictions
        """
        # Extract inputs
        product_ids = inputs.get('product_ids', [])
        event_types = inputs.get('event_types', [])
        category_ids = inputs.get('category_ids')
        hours = inputs.get('hours')
        days = inputs.get('days')
        prices = inputs.get('prices')
        segment_id = inputs.get('segment_id')
        task = inputs.get('task', 'all')
        
        # Validate inputs
        if not product_ids or not event_types:
            raise ValueError("product_ids and event_types are required")
        
        if len(product_ids) != len(event_types):
            raise ValueError("product_ids and event_types must have the same length")
        
        # Prepare inputs dict
        pipeline_inputs = {
            'product_ids': product_ids,
            'event_types': event_types,
            'category_ids': category_ids,
            'hours': hours,
            'days': days,
            'prices': prices,
            'segment_id': segment_id
        }
        
        # Run inference based on task
        if task == 'action':
            result = {
                'next_action': self.pipeline.predict_next_action(**pipeline_inputs)
            }
        elif task == 'product':
            top_k = inputs.get('top_k', 10)
            result = {
                'next_products': self.pipeline.predict_next_product(**pipeline_inputs, top_k=top_k)
            }
        elif task == 'timing':
            result = {
                'next_purchase_days': self.pipeline.predict_next_purchase(**pipeline_inputs)
            }
        else:  # task == 'all'
            result = self.pipeline(pipeline_inputs)
        
        return result
    
    def handle_request(self, request_data: Union[str, Dict]) -> Dict[str, Any]:
        """
        Handle HTTP request data.
        
        Args:
            request_data: JSON string or dictionary
            
        Returns:
            Response dictionary
        """
        # Parse JSON if string
        if isinstance(request_data, str):
            try:
                inputs = json.loads(request_data)
            except json.JSONDecodeError as e:
                return {
                    'error': f'Invalid JSON: {str(e)}',
                    'status_code': 400
                }
        else:
            inputs = request_data
        
        # Handle batch requests
        if isinstance(inputs, list):
            results = []
            for inp in inputs:
                try:
                    result = self(inp)
                    results.append(result)
                except Exception as e:
                    results.append({
                        'error': str(e),
                        'status_code': 500
                    })
            return {'results': results}
        
        # Single request
        try:
            result = self(inputs)
            return result
        except Exception as e:
            return {
                'error': str(e),
                'status_code': 500
            }


# For Hugging Face Inference API compatibility
def model_fn(model_path: str) -> LBMInferenceHandler:
    """
    Model loading function for Hugging Face Inference API.
    
    This function is called when the model is loaded.
    """
    handler = LBMInferenceHandler(model_path=model_path)
    return handler


def predict_fn(data: Dict, model: LBMInferenceHandler) -> Dict:
    """
    Prediction function for Hugging Face Inference API.
    
    This function is called for each prediction request.
    """
    return model(data)
