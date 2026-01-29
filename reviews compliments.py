"""
Sentence-BERT Review Classifier for Fresha
Classifies beauty/wellness reviews into compliment buckets using semantic similarity
Much faster and more selective than zero-shot classification
"""

from sentence_transformers import SentenceTransformer, util
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

class ReviewClassifier:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the Sentence-BERT classifier
        
        Args:
            model_name: Sentence-BERT model options:
                - "all-MiniLM-L6-v2" (recommended: fast, 384 dims, multilingual)
                - "paraphrase-multilingual-MiniLM-L12-v2" (better multilingual)
                - "all-mpnet-base-v2" (most accurate, English-only)
        """
        print(f"Loading model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        
        # Define your 12 compliment buckets with descriptive phrases
        # More specific = better matching
        self.bucket_definitions = {
            'recommend': 'highly recommend must visit definitely recommend strongly recommend best place',
            'friendly': 'friendly warm welcoming kind nice pleasant approachable',
            'professional': 'professional competent expert skilled knowledgeable experienced',
            'relaxing': 'relaxing calming peaceful soothing tranquil zen comfortable',
            # 'welcoming': 'welcoming inviting warm atmosphere cozy ambiance',
            'clean': 'clean spotless hygienic tidy sanitary immaculate',
            # 'knowledgeable': 'knowledgeable expert knows well informed educated',
            'attentive': 'attentive careful thorough detailed meticulous listened understood',
            'talented': 'talented skillful gifted brilliant amazing work',
            'efficient': 'efficient quick fast on time punctual speedy',
        }
        
        self.bucket_names = list(self.bucket_definitions.keys())
        
        # Score penalties/adjustments for specific buckets
        self.bucket_penalties = {
            'recommend': -0.1,  # Penalize by 0.1
            'talented': -0.2,           # Penalize by 0.2 (was -0.1, now -0.2)
            'welcoming': -0.05,
            'friendly': -0.05,
            'attentive': -0.05,
            'relaxing': -0.1
        }
        
        # Keyword boost: if review contains these keywords, add 0.2 to score
        self.bucket_keywords = {
            'recommend': ['recommend', 'must visit'],
            'friendly': ['friendly', 'kind', 'nice', 'warm', 'welcoming'],
            'professional': ['professional', 'competent', 'expert'],
            'relaxing': ['relax', 'calming', 'peaceful', 'zen', 'comfortable', 'calm'],
            # 'welcoming': ['welcoming', 'inviting', 'cozy'],
            'clean': ['clean', 'spotless', 'hygienic', 'tidy', 'sanitary'],
            # 'knowledgeable': ['knowledgeable', 'expert', 'informed', 'educated'],
            'attentive': ['attentive', 'careful', 'thorough', 'detailed', 'listen', 'attention'],
            'talented': ['talent', 'skillful', 'gifted'],
            'efficient': ['efficient', 'quick', 'fast', 'on time', 'punctual'],
        }
        
        # Pre-compute bucket embeddings (do once at startup)
        print("Computing bucket embeddings...")
        self.bucket_embeddings = self.model.encode(
            list(self.bucket_definitions.values()),
            convert_to_tensor=True
        )
        print(f"Ready! Model: {model_name}, Buckets: {len(self.bucket_names)}")
        print(f"Applied penalties: {self.bucket_penalties}")
        
    def classify_review(self, review_text: str, threshold: float = 0.34) -> Dict[str, float]:
        """
        Classify a single review into buckets using semantic similarity
        
        Args:
            review_text: The review text
            threshold: Minimum similarity score (0-1, recommend 0.3-0.5)
            
        Returns:
            Dictionary of {bucket_name: similarity_score}
        """
        # Encode the review
        review_embedding = self.model.encode(review_text, convert_to_tensor=True)
        
        # Calculate cosine similarity with all buckets
        similarities = util.cos_sim(review_embedding, self.bucket_embeddings)[0]
        
        # Filter by threshold and convert to dict
        classified = {}
        review_lower = review_text.lower()
        
        for bucket_name, score in zip(self.bucket_names, similarities):
            score_val = score.item()
            
            # Apply penalty if defined for this bucket
            if bucket_name in self.bucket_penalties:
                score_val += self.bucket_penalties[bucket_name]
                score_val = max(0.0, score_val)  # Don't go below 0
            
            # Apply keyword boost if review contains bucket keywords
            if bucket_name in self.bucket_keywords:
                for keyword in self.bucket_keywords[bucket_name]:
                    if keyword in review_lower:
                        score_val += 0.4
                        break  # Only boost once per bucket
            
            if score_val >= threshold:
                classified[bucket_name] = round(score_val, 3)
        
        return classified
    
    def classify_batch(self, reviews: List[str], threshold: float = 0.34,
                       show_progress: bool = True, batch_size: int = 32) -> List[Dict[str, float]]:
        """
        Classify multiple reviews efficiently using batching
        
        Args:
            reviews: List of review texts
            threshold: Minimum similarity score
            show_progress: Show progress bar
            batch_size: Number of reviews to encode at once
            
        Returns:
            List of classification results
        """
        results = []
        
        # Process in batches for efficiency
        num_batches = (len(reviews) + batch_size - 1) // batch_size
        iterator = range(num_batches)
        if show_progress:
            iterator = tqdm(iterator, desc="Classifying reviews")
        
        for i in iterator:
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(reviews))
            batch = reviews[start_idx:end_idx]
            
            # Encode batch of reviews
            review_embeddings = self.model.encode(batch, convert_to_tensor=True)
            
            # Calculate similarities for entire batch
            similarities = util.cos_sim(review_embeddings, self.bucket_embeddings)
            
            # Process each review in batch
            for j in range(len(batch)):
                classified = {}
                review_lower = batch[j].lower()
                
                for bucket_idx, bucket_name in enumerate(self.bucket_names):
                    score_val = similarities[j][bucket_idx].item()
                    
                    # Apply penalty if defined for this bucket
                    if bucket_name in self.bucket_penalties:
                        score_val += self.bucket_penalties[bucket_name]
                        score_val = max(0.0, score_val)  # Don't go below 0
                    
                    # Apply keyword boost if review contains bucket keywords
                    if bucket_name in self.bucket_keywords:
                        for keyword in self.bucket_keywords[bucket_name]:
                            if keyword in review_lower:
                                score_val += 0.4
                                break  # Only boost once per bucket
                    
                    if score_val >= threshold:
                        classified[bucket_name] = round(score_val, 3)
                results.append(classified)
        
        return results
    
    def classify_to_dataframe(self, reviews: List[str], threshold: float = 0.34) -> pd.DataFrame:
        """
        Classify reviews and return as DataFrame with binary columns
        
        Args:
            reviews: List of review texts
            threshold: Minimum similarity score
            
        Returns:
            DataFrame with columns for each bucket (0/1) and scores
        """
        results = self.classify_batch(reviews, threshold, show_progress=True)
        
        # Create binary matrix
        data = []
        for i, (review, classification) in enumerate(zip(reviews, results)):
            row = {'review_text': review}
            
            # Binary columns for each bucket
            for bucket in self.bucket_names:
                row[bucket] = 1 if bucket in classification else 0
                row[f"{bucket}_score"] = classification.get(bucket, 0.0)
            
            data.append(row)
        
        return pd.DataFrame(data)
    
    def aggregate_by_venue(self, df: pd.DataFrame, venue_col: str = 'venue_id') -> pd.DataFrame:
        """
        Aggregate bucket mentions by venue
        
        Args:
            df: DataFrame with classification results
            venue_col: Column name containing venue ID
            
        Returns:
            Aggregated statistics by venue
        """
        agg_dict = {}
        for bucket in self.bucket_names:
            agg_dict[f"{bucket}_count"] = (bucket, 'sum')
            agg_dict[f"{bucket}_pct"] = (bucket, 'mean')
            agg_dict[f"{bucket}_avg_score"] = (f"{bucket}_score", 'mean')
        
        venue_stats = df.groupby(venue_col).agg(**agg_dict).round(3)
        venue_stats['total_reviews'] = df.groupby(venue_col).size()
        
        return venue_stats
    
    def calibrate_threshold(self, review_text: str, thresholds: List[float] = None):
        """
        Test different thresholds on a single review to find the right cutoff
        
        Args:
            review_text: Sample review to test
            thresholds: List of thresholds to test
        """
        if thresholds is None:
            thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        
        print(f"Review: {review_text}\n")
        print("Threshold | Matched Buckets | Count")
        print("-" * 70)
        
        for threshold in thresholds:
            result = self.classify_review(review_text, threshold)
            bucket_names = list(result.keys())
            display_buckets = ', '.join(bucket_names[:4])
            if len(bucket_names) > 4:
                display_buckets += '...'
            print(f"{threshold:^9.1f} | {display_buckets:40s} | {len(bucket_names):2d}")
        
        # Show full scores
        print("\n=== All Similarity Scores ===")
        full_result = self.classify_review(review_text, threshold=0.0)
        sorted_results = sorted(full_result.items(), key=lambda x: x[1], reverse=True)
        
        for bucket, score in sorted_results:
            bar = '█' * int(score * 50)
            print(f"{bucket:20s}: {score:.3f} {bar}")
    
    def plot_top_compliment_distribution(self, df: pd.DataFrame, title: str = "Top Compliment Distribution", 
                                         save_path: str = None, include_no_compliment: bool = True):
        """
        Plot the distribution of top compliments across reviews
        
        Args:
            df: DataFrame with 'top_compliment' column
            title: Plot title
            save_path: Optional path to save the figure (e.g., 'compliment_dist.png')
            include_no_compliment: Whether to include "No Compliment" as a category in the plot
        """
        # Count occurrences of each top compliment
        compliment_counts = df['top_compliment'].value_counts()
        
        # Add "No Compliment" category if requested
        if include_no_compliment:
            no_compliment_count = df['top_compliment'].isna().sum()
            if no_compliment_count > 0:
                compliment_counts['No Compliment'] = no_compliment_count
        
        # Calculate percentages
        total = len(df)
        compliment_pcts = (compliment_counts / total * 100).round(1)
        
        # Create figure
        plt.figure(figsize=(12, 6))
        
        # Create bar plot
        bars = plt.bar(range(len(compliment_counts)), compliment_counts.values, 
                    color='steelblue', alpha=0.8, edgecolor='black')
        
        # Customize plot
        plt.xlabel('Compliment Type', fontsize=12, fontweight='bold')
        plt.ylabel('Number of Reviews', fontsize=12, fontweight='bold')
        plt.title(f'{title}\n(n={total:,} reviews)', fontsize=14, fontweight='bold')
        plt.xticks(range(len(compliment_counts)), compliment_counts.index, rotation=45, ha='right')
        
        # Add value labels on bars with percentages
        for i, (bar, count, pct) in enumerate(zip(bars, compliment_counts.values, compliment_pcts.values)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{count:,}\n({pct}%)',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Add grid for readability
        plt.grid(axis='y', alpha=0.3, linestyle='--')
        plt.gca().set_axisbelow(True)
        
        plt.tight_layout()
        
        # Save if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")
        
        plt.show()
        
        # Print summary statistics
        print("\n=== Top Compliment Distribution Summary ===")
        print(f"Total reviews: {total:,}")
        print(f"Reviews with compliments: {len(df[df['top_compliment'].notna()]):,}")
        print(f"Reviews with no match: {len(df[df['top_compliment'].isna()]):,}")
        print("\nTop 5 compliments:")
        for compliment, count in compliment_counts.head().items():
            pct = count / total * 100
            print(f"  {compliment:20s}: {count:6,} ({pct:5.1f}%)")
        
        return plt.gcf()
    
    def get_top_k_buckets(self, review_text: str, k: int = 3) -> Dict[str, float]:
        """
        Get top K most similar buckets (alternative to threshold)
        
        Args:
            review_text: The review text
            k: Number of top buckets to return
            
        Returns:
            Dictionary of top K buckets with scores
        """
        review_embedding = self.model.encode(review_text, convert_to_tensor=True)
        similarities = util.cos_sim(review_embedding, self.bucket_embeddings)[0]
        
        # Get top k indices
        top_k_indices = similarities.argsort(descending=True)[:k]
        
        result = {}
        review_lower = review_text.lower()
        
        for idx in top_k_indices:
            bucket_name = self.bucket_names[idx]
            score = similarities[idx].item()
            
            # Apply penalty if defined for this bucket
            if bucket_name in self.bucket_penalties:
                score += self.bucket_penalties[bucket_name]
                score = max(0.0, score)  # Don't go below 0
            
            # Apply keyword boost if review contains bucket keywords
            if bucket_name in self.bucket_keywords:
                for keyword in self.bucket_keywords[bucket_name]:
                    if keyword in review_lower:
                        score += 0.2
                        break  # Only boost once per bucket
            
            result[bucket_name] = round(score, 3)
        
        return result


# Example usage
if __name__ == "__main__":
    
    # Initialize classifier
    classifier = ReviewClassifier()
    
    # Load sample of 10,000 reviews
    # Replace 'dataframe' with your actual dataframe variable name
    sample_size = min(20000, len(dataframe))
    sample_reviews = list(dataframe['TEXT'][:sample_size])
    
    # print(f"\n=== Processing {sample_size:,} reviews ===")
    
    # Classify all reviews
    df = classifier.classify_to_dataframe(sample_reviews, threshold=0.34)
    
    # Add top compliment columns
    # print("\n=== Adding Top Compliment Columns ===")
    # score_columns = [f"{bucket}_score" for bucket in classifier.bucket_names]
    
    def get_top_compliment(row):
        """Get the bucket name with the highest score for this review"""
        scores = {bucket: row[f"{bucket}_score"] for bucket in classifier.bucket_names}
        max_score = max(scores.values())
        if max_score == 0:  # No buckets matched
            return None
        return max(scores, key=scores.get)
    
    def get_all_compliments(row):
        """Get list of all matched buckets"""
        return [bucket for bucket in classifier.bucket_names if row[bucket] == 1]
    
    # Add the new columns
    df['top_compliment'] = df.apply(get_top_compliment, axis=1)
    # df['top_compliment_score'] = df[score_columns].max(axis=1)
    df['all_compliments'] = df.apply(get_all_compliments, axis=1)
    df['num_compliments'] = df['all_compliments'].apply(len)
    df['no_compliment'] = (df['num_compliments'] == 0).astype(int)
    
    print(f"Classification complete for {len(df):,} reviews")
    
    # Plot distribution (includes "No Compliment" by default)
    print("\n=== Plotting Top Compliment Distribution ===")
    classifier.plot_top_compliment_distribution(df, title=f"Compliment Distribution (Gould Barbers)")