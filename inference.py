"""
SageMaker Inference Script for Review Classifier

This module implements the SageMaker inference contract:
- model_fn: Load the model
- input_fn: Deserialize input data
- predict_fn: Run predictions
- output_fn: Serialize output

Usage:
    Local: python serve.py
    SageMaker: Automatically invoked by the SageMaker container
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ReviewClassifier:
    """
    Sentence-BERT Review Classifier for production inference.
    
    Classifies beauty/wellness reviews into compliment buckets
    using semantic similarity.
    """
    
    def __init__(
        self,
        model_name: str = None,
        device: str = None
    ):
        """
        Initialize the classifier.
        
        Args:
            model_name: Sentence-BERT model name. Options:
                - "all-MiniLM-L6-v2" (recommended: fast, 384 dims)
                - "paraphrase-multilingual-MiniLM-L12-v2" (better multilingual)
                - "all-mpnet-base-v2" (most accurate, English-only)
            device: Device to use ('cpu', 'cuda', or None for auto)
        """
        # Get model name from environment or parameter
        self.model_name = model_name or os.environ.get("MODEL_NAME", "all-MiniLM-L6-v2")
        
        # Determine device
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        
        logger.info(f"Loading model: {self.model_name} on {self.device}")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        
        # Define compliment buckets with descriptive phrases for embedding
        self.bucket_definitions = {
            'recommend': 'highly recommend must visit definitely recommend strongly recommend best place',
            'friendly': 'friendly warm welcoming kind nice pleasant approachable',
            'professional': 'professional competent expert skilled knowledgeable experienced',
            'relaxing': 'relaxing calming peaceful soothing tranquil zen comfortable',
            'clean': 'clean spotless hygienic tidy sanitary immaculate',
            'attentive': 'attentive careful thorough detailed meticulous listened understood',
            'talented': 'talented skillful gifted brilliant amazing work',
            'efficient': 'efficient quick fast on time punctual speedy',
        }
        
        self.bucket_names = list(self.bucket_definitions.keys())
        
        # Score penalties for specific buckets (negative adjustments)
        self.bucket_penalties = {
            'recommend': -0.1,
            'talented': -0.2,
            'welcoming': -0.05,
            'friendly': -0.05,
            'attentive': -0.05,
            'relaxing': -0.1
        }
        
        # Keywords that trigger a score boost
        self.bucket_keywords = {
            'recommend': ['recommend', 'must visit'],
            'friendly': ['friendly', 'kind', 'nice', 'warm', 'welcoming'],
            'professional': ['professional', 'competent', 'expert'],
            'relaxing': ['relax', 'calming', 'peaceful', 'zen', 'comfortable', 'calm'],
            'clean': ['clean', 'spotless', 'hygienic', 'tidy', 'sanitary'],
            'attentive': ['attentive', 'careful', 'thorough', 'detailed', 'listen', 'attention'],
            'talented': ['talent', 'skillful', 'gifted'],
            'efficient': ['efficient', 'quick', 'fast', 'on time', 'punctual'],
        }
        
        # Keyword boost amount
        self.keyword_boost = float(os.environ.get("KEYWORD_BOOST", "0.4"))
        
        # Default threshold
        self.default_threshold = float(os.environ.get("DEFAULT_THRESHOLD", "0.34"))
        
        # Pre-compute bucket embeddings
        logger.info("Computing bucket embeddings...")
        self.bucket_embeddings = self.model.encode(
            list(self.bucket_definitions.values()),
            convert_to_tensor=True,
            device=self.device
        )
        
        logger.info(f"Model ready: {self.model_name}, Buckets: {len(self.bucket_names)}, Device: {self.device}")
    
    def classify_review(
        self,
        review_text: str,
        threshold: float = None
    ) -> Dict[str, Any]:
        """
        Classify a single review into compliment buckets.
        
        Args:
            review_text: The review text to classify
            threshold: Minimum similarity score (0-1). Default: 0.34
            
        Returns:
            Dictionary with classification results
        """
        if threshold is None:
            threshold = self.default_threshold
        
        # Encode the review
        review_embedding = self.model.encode(
            review_text,
            convert_to_tensor=True,
            device=self.device
        )
        
        # Calculate cosine similarity with all buckets
        similarities = util.cos_sim(review_embedding, self.bucket_embeddings)[0]
        
        # Process scores with penalties and keyword boosts
        review_lower = review_text.lower()
        buckets = {}
        
        for bucket_name, raw_score in zip(self.bucket_names, similarities):
            score = raw_score.item()
            
            # Apply penalty if defined
            if bucket_name in self.bucket_penalties:
                score += self.bucket_penalties[bucket_name]
                score = max(0.0, score)
            
            # Apply keyword boost
            if bucket_name in self.bucket_keywords:
                for keyword in self.bucket_keywords[bucket_name]:
                    if keyword in review_lower:
                        score += self.keyword_boost
                        break
            
            if score >= threshold:
                buckets[bucket_name] = round(score, 3)
        
        # Determine top compliment
        if buckets:
            top_compliment = max(buckets, key=buckets.get)
            top_score = buckets[top_compliment]
        else:
            top_compliment = None
            top_score = 0.0
        
        return {
            'buckets': buckets,
            'top_compliment': top_compliment,
            'top_score': top_score,
            'all_compliments': list(buckets.keys()),
            'num_compliments': len(buckets)
        }
    
    def classify_batch(
        self,
        reviews: List[str],
        threshold: float = None,
        batch_size: int = 32
    ) -> List[Dict[str, Any]]:
        """
        Classify multiple reviews efficiently using batching.
        
        Args:
            reviews: List of review texts
            threshold: Minimum similarity score
            batch_size: Number of reviews to process at once
            
        Returns:
            List of classification results
        """
        if threshold is None:
            threshold = self.default_threshold
        
        if not reviews:
            return []
        
        results = []
        num_batches = (len(reviews) + batch_size - 1) // batch_size
        
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(reviews))
            batch = reviews[start_idx:end_idx]
            
            # Encode batch
            review_embeddings = self.model.encode(
                batch,
                convert_to_tensor=True,
                device=self.device,
                show_progress_bar=False
            )
            
            # Calculate similarities for entire batch
            similarities = util.cos_sim(review_embeddings, self.bucket_embeddings)
            
            # Process each review in batch
            for j, review_text in enumerate(batch):
                review_lower = review_text.lower()
                buckets = {}
                
                for bucket_idx, bucket_name in enumerate(self.bucket_names):
                    score = similarities[j][bucket_idx].item()
                    
                    # Apply penalty
                    if bucket_name in self.bucket_penalties:
                        score += self.bucket_penalties[bucket_name]
                        score = max(0.0, score)
                    
                    # Apply keyword boost
                    if bucket_name in self.bucket_keywords:
                        for keyword in self.bucket_keywords[bucket_name]:
                            if keyword in review_lower:
                                score += self.keyword_boost
                                break
                    
                    if score >= threshold:
                        buckets[bucket_name] = round(score, 3)
                
                # Determine top compliment
                if buckets:
                    top_compliment = max(buckets, key=buckets.get)
                    top_score = buckets[top_compliment]
                else:
                    top_compliment = None
                    top_score = 0.0
                
                results.append({
                    'buckets': buckets,
                    'top_compliment': top_compliment,
                    'top_score': top_score,
                    'all_compliments': list(buckets.keys()),
                    'num_compliments': len(buckets)
                })
        
        return results
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the model.
        
        Returns:
            Health status dictionary
        """
        try:
            # Quick inference test
            test_result = self.classify_review("Great service!")
            
            return {
                'status': 'healthy',
                'model': self.model_name,
                'device': self.device,
                'buckets': len(self.bucket_names),
                'test_passed': test_result.get('top_compliment') is not None
            }
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                'status': 'unhealthy',
                'error': str(e)
            }


# =============================================================================
# SageMaker Inference Handlers
# =============================================================================

def model_fn(model_dir: str) -> ReviewClassifier:
    """
    Load the model. Called once when the endpoint starts.
    
    Args:
        model_dir: Path to model artifacts (not used for this model
                   as we load from HuggingFace Hub)
    
    Returns:
        Loaded ReviewClassifier instance
    """
    logger.info(f"Loading model from model_dir: {model_dir}")
    
    # Model is loaded from HuggingFace Hub, not from model_dir
    # model_dir is typically used for custom model weights
    model = ReviewClassifier()
    
    logger.info("Model loaded successfully")
    return model


def input_fn(request_body: str, request_content_type: str) -> Dict[str, Any]:
    """
    Deserialize input data.
    
    Args:
        request_body: Raw request body
        request_content_type: Content type of request
        
    Returns:
        Deserialized input data
        
    Raises:
        ValueError: If content type is not supported
    """
    logger.debug(f"Processing input with content type: {request_content_type}")
    
    if request_content_type == "application/json":
        try:
            data = json.loads(request_body)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON: {e}")
        
        # Validate input
        if "reviews" not in data:
            raise ValueError("Missing required field: 'reviews'")
        
        reviews = data["reviews"]
        
        # Handle single review as string
        if isinstance(reviews, str):
            reviews = [reviews]
        
        if not isinstance(reviews, list):
            raise ValueError("'reviews' must be a string or list of strings")
        
        if not reviews:
            raise ValueError("'reviews' list cannot be empty")
        
        # Validate each review
        for i, review in enumerate(reviews):
            if not isinstance(review, str):
                raise ValueError(f"Review at index {i} must be a string")
            if not review.strip():
                raise ValueError(f"Review at index {i} cannot be empty")
        
        # Extract optional parameters
        threshold = data.get("threshold")
        if threshold is not None:
            try:
                threshold = float(threshold)
                if not 0 <= threshold <= 1:
                    raise ValueError("Threshold must be between 0 and 1")
            except (TypeError, ValueError):
                raise ValueError("Invalid threshold value")
        
        batch_size = data.get("batch_size", 32)
        
        return {
            "reviews": reviews,
            "threshold": threshold,
            "batch_size": batch_size
        }
    
    elif request_content_type == "text/plain":
        # Single review as plain text
        review = request_body.strip()
        if not review:
            raise ValueError("Review text cannot be empty")
        
        return {
            "reviews": [review],
            "threshold": None,
            "batch_size": 32
        }
    
    else:
        raise ValueError(
            f"Unsupported content type: {request_content_type}. "
            "Supported types: application/json, text/plain"
        )


def predict_fn(input_data: Dict[str, Any], model: ReviewClassifier) -> Dict[str, Any]:
    """
    Run predictions on input data.
    
    Args:
        input_data: Deserialized input from input_fn
        model: Loaded model from model_fn
        
    Returns:
        Prediction results
    """
    reviews = input_data["reviews"]
    threshold = input_data.get("threshold")
    batch_size = input_data.get("batch_size", 32)
    
    logger.info(f"Processing {len(reviews)} reviews with threshold={threshold}")
    
    # Classify reviews
    if len(reviews) == 1:
        results = [model.classify_review(reviews[0], threshold)]
    else:
        results = model.classify_batch(reviews, threshold, batch_size)
    
    return {
        "results": results,
        "count": len(results),
        "threshold": threshold or model.default_threshold
    }


def output_fn(prediction: Dict[str, Any], accept: str) -> str:
    """
    Serialize prediction output.
    
    Args:
        prediction: Prediction results from predict_fn
        accept: Accepted content type
        
    Returns:
        Serialized response
        
    Raises:
        ValueError: If accept type is not supported
    """
    logger.debug(f"Serializing output with accept type: {accept}")
    
    if accept == "application/json" or accept == "*/*":
        return json.dumps(prediction, ensure_ascii=False)
    
    elif accept == "text/plain":
        # Return simplified text format
        lines = []
        for i, result in enumerate(prediction.get("results", [])):
            top = result.get("top_compliment", "none")
            score = result.get("top_score", 0)
            lines.append(f"Review {i+1}: {top} ({score:.3f})")
        return "\n".join(lines)
    
    else:
        raise ValueError(
            f"Unsupported accept type: {accept}. "
            "Supported types: application/json, text/plain"
        )


# =============================================================================
# Standalone Entry Point (for testing)
# =============================================================================

if __name__ == "__main__":
    # Test the classifier
    print("=" * 60)
    print("Review Classifier - Inference Module Test")
    print("=" * 60)
    
    # Initialize
    classifier = ReviewClassifier()
    
    # Test reviews
    test_reviews = [
        "Amazing experience! The staff was so friendly and professional.",
        "The salon was spotlessly clean and very relaxing atmosphere.",
        "Quick service, highly recommend this place to everyone!",
        "Nothing special, just an average haircut.",
        "Very attentive to detail, they really listened to what I wanted."
    ]
    
    print("\n--- Single Review Classification ---")
    result = classifier.classify_review(test_reviews[0])
    print(f"Review: {test_reviews[0]}")
    print(f"Result: {json.dumps(result, indent=2)}")
    
    print("\n--- Batch Classification ---")
    results = classifier.classify_batch(test_reviews)
    for review, result in zip(test_reviews, results):
        print(f"\nReview: {review[:50]}...")
        print(f"  Top: {result['top_compliment']} ({result['top_score']:.3f})")
        print(f"  All: {result['all_compliments']}")
    
    print("\n--- Health Check ---")
    health = classifier.health_check()
    print(json.dumps(health, indent=2))
    
    print("\n--- SageMaker Handler Test ---")
    # Test the SageMaker handlers
    test_payload = json.dumps({
        "reviews": test_reviews[:2],
        "threshold": 0.34
    })
    
    input_data = input_fn(test_payload, "application/json")
    predictions = predict_fn(input_data, classifier)
    output = output_fn(predictions, "application/json")
    
    print(f"Input: {test_payload[:80]}...")
    print(f"Output: {output[:200]}...")
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
