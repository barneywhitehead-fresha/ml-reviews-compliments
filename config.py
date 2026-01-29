"""
Configuration for Review Classifier

Environment variables can override these defaults.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ModelConfig:
    """Model configuration."""
    
    # Sentence-BERT model name
    model_name: str = field(
        default_factory=lambda: os.environ.get("MODEL_NAME", "all-MiniLM-L6-v2")
    )
    
    # Classification threshold
    default_threshold: float = field(
        default_factory=lambda: float(os.environ.get("DEFAULT_THRESHOLD", "0.34"))
    )
    
    # Batch processing
    default_batch_size: int = field(
        default_factory=lambda: int(os.environ.get("DEFAULT_BATCH_SIZE", "32"))
    )
    
    # Maximum reviews per request (to prevent abuse)
    max_reviews_per_request: int = field(
        default_factory=lambda: int(os.environ.get("MAX_REVIEWS_PER_REQUEST", "1000"))
    )


@dataclass
class BucketConfig:
    """Compliment bucket configuration."""
    
    # Bucket definitions (semantic descriptions for embedding)
    definitions: Dict[str, str] = field(default_factory=lambda: {
        'recommend': 'highly recommend must visit definitely recommend strongly recommend best place',
        'friendly': 'friendly warm welcoming kind nice pleasant approachable',
        'professional': 'professional competent expert skilled knowledgeable experienced',
        'relaxing': 'relaxing calming peaceful soothing tranquil zen comfortable',
        'clean': 'clean spotless hygienic tidy sanitary immaculate',
        'attentive': 'attentive careful thorough detailed meticulous listened understood',
        'talented': 'talented skillful gifted brilliant amazing work',
        'efficient': 'efficient quick fast on time punctual speedy',
    })
    
    # Score penalties (negative adjustments)
    penalties: Dict[str, float] = field(default_factory=lambda: {
        'recommend': -0.1,
        'talented': -0.2,
        'welcoming': -0.05,
        'friendly': -0.05,
        'attentive': -0.05,
        'relaxing': -0.1
    })
    
    # Keywords that trigger a score boost
    keywords: Dict[str, List[str]] = field(default_factory=lambda: {
        'recommend': ['recommend', 'must visit'],
        'friendly': ['friendly', 'kind', 'nice', 'warm', 'welcoming'],
        'professional': ['professional', 'competent', 'expert'],
        'relaxing': ['relax', 'calming', 'peaceful', 'zen', 'comfortable', 'calm'],
        'clean': ['clean', 'spotless', 'hygienic', 'tidy', 'sanitary'],
        'attentive': ['attentive', 'careful', 'thorough', 'detailed', 'listen', 'attention'],
        'talented': ['talent', 'skillful', 'gifted'],
        'efficient': ['efficient', 'quick', 'fast', 'on time', 'punctual'],
    })
    
    # Boost amount when keyword is found
    keyword_boost: float = 0.4


@dataclass 
class SageMakerConfig:
    """SageMaker deployment configuration."""
    
    # AWS region
    region: str = field(
        default_factory=lambda: os.environ.get("AWS_REGION", "eu-west-1")
    )
    
    # SageMaker execution role ARN
    role_arn: str = field(
        default_factory=lambda: os.environ.get("SAGEMAKER_ROLE_ARN", "")
    )
    
    # S3 bucket for model artifacts
    bucket: str = field(
        default_factory=lambda: os.environ.get("SAGEMAKER_BUCKET", "")
    )
    
    # Default instance type
    instance_type: str = field(
        default_factory=lambda: os.environ.get("SAGEMAKER_INSTANCE_TYPE", "ml.m5.large")
    )
    
    # Default instance count
    instance_count: int = field(
        default_factory=lambda: int(os.environ.get("SAGEMAKER_INSTANCE_COUNT", "1"))
    )


# Singleton instances
model_config = ModelConfig()
bucket_config = BucketConfig()
sagemaker_config = SageMakerConfig()
