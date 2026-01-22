"""
Threshold Evaluation Script for Ingredient Canonicalization

Evaluates similarity thresholds (θhigh and θlow) through empirical testing
on 100 ingredient pairs with ground truth labels.

Methodology:
1. Collect extracted ingredients from ground_truth.json
2. Generate 100 ingredient pairs (extracted_ingredient, canonical_candidate)
3. Compute similarity scores using EmbeddingGemma
4. Manually label pairs as True Match or False Match (ground truth)
5. Evaluate Precision, Recall, F1-score at multiple thresholds (0.5-0.95)
6. Find optimal thresholds (θhigh, θlow) based on F1-score and Precision-Recall curve
7. Generate visualizations and reports
"""

import json
import re
import sys
from pathlib import Path
from typing import Any
from datetime import datetime
from collections import defaultdict

# Add project root to Python path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, confusion_matrix

# Fix encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.services.ingredient_embedder import get_ingredient_embedder
from src.data.canonical_ingredients import CANONICAL_INGREDIENTS

# Evaluation directory
EVAL_DIR = PROJECT_ROOT / "evaluation"


def normalize_ingredient(ingredient: str) -> str:
    """Normalize ingredient name for comparison."""
    if not ingredient:
        return ""
    ing = ingredient.lower().strip()
    # Remove quantities and measurements
    ing = re.sub(r'\d+\.?\d*\s*(g|kg|oz|lb|lbs|tbsp|tsp|c|cups?|fl\s*oz|ml|l|grams?|kilograms?|ounces?|pounds?|tablespoons?|teaspoons?)', '', ing)
    # Remove common prefixes/suffixes
    ing = re.sub(r'\s*(for|optional|to\s*taste|as\s*much\s*as|as\s*needed|as\s*desired)', '', ing)
    # Clean up whitespace
    ing = re.sub(r'\s+', ' ', ing).strip()
    return ing


def parse_ingredients_from_text(ingredients_text: str) -> list[str]:
    """Parse ingredients from formatted text string.
    
    Args:
        ingredients_text: Ingredients string with separators like | or ,
        
    Returns:
        List of normalized ingredient names
    """
    if not ingredients_text:
        return []
    
    # Split by common separators
    parts = re.split(r'[|,]', ingredients_text)
    ingredients = []
    
    for part in parts:
        # Remove section headers in brackets
        part = re.sub(r'\[.*?\]', '', part)
        # Split by "and" as well
        subparts = re.split(r'\s+and\s+', part, flags=re.IGNORECASE)
        
        for subpart in subparts:
            # Extract ingredient name (before first comma or parentheses)
            ing = subpart.split(',')[0].split('(')[0]
            ing = normalize_ingredient(ing)
            if ing and len(ing) > 2:
                ingredients.append(ing)
    
    return list(set(ingredients))  # Remove duplicates


def collect_extracted_ingredients() -> list[str]:
    """Collect extracted ingredients from test data.
    
    Reads ground_truth.json to extract ingredient lists.
    
    Returns:
        List of unique normalized ingredient names
        
    Raises:
        FileNotFoundError: If ground_truth.json does not exist
    """
    all_ingredients = set()
    
    # Read ground_truth.json only
    ground_truth_file = EVAL_DIR / "ground_truth.json"
    if not ground_truth_file.exists():
        raise FileNotFoundError(
            f"Ground truth file not found: {ground_truth_file}\n"
            "Please ensure ground_truth.json exists in the evaluation directory."
        )
    
    with open(ground_truth_file, 'r', encoding='utf-8') as f:
        ground_truth = json.load(f)
    
    for recipe in ground_truth:
        # Use ground_truth_ingredients if available (preferred - already clean)
        if "ground_truth_ingredients" in recipe:
            for ing in recipe["ground_truth_ingredients"]:
                normalized = normalize_ingredient(ing)
                if normalized:
                    all_ingredients.add(normalized)
        # Fallback: parse ingredients field if ground_truth_ingredients not available
        elif "ingredients" in recipe:
            ingredients_text = recipe.get("ingredients", "")
            if ingredients_text:
                parsed = parse_ingredients_from_text(ingredients_text)
                all_ingredients.update(parsed)
    
    if not all_ingredients:
        raise ValueError(
            "No ingredients found in ground_truth.json. "
            "Please ensure the file contains recipes with 'ground_truth_ingredients' or 'ingredients' fields."
        )
    
    return sorted(list(all_ingredients))


def generate_test_pairs(extracted_ingredients: list[str], num_pairs: int = 100) -> list[dict[str, Any]]:
    """Generate test pairs (extracted_ingredient, canonical_candidate).
    
    For each extracted ingredient, finds the most similar canonical ingredient
    as the candidate pair. Ensures diversity in the pairs.
    
    Args:
        extracted_ingredients: List of extracted ingredient names
        num_pairs: Number of pairs to generate
        
    Returns:
        List of dicts with 'extracted_ingredient' and 'canonical_candidate' keys
    """
    embedder = get_ingredient_embedder()
    pairs = []
    seen_extracted = set()
    
    # Shuffle to get diverse pairs
    np.random.seed(42)
    shuffled_ingredients = np.random.permutation(extracted_ingredients).tolist()
    
    for extracted in shuffled_ingredients:
        if len(pairs) >= num_pairs:
            break
        
        if extracted in seen_extracted:
            continue
        
        # Skip if it's already a canonical ingredient
        if extracted in [c.lower().strip() for c in CANONICAL_INGREDIENTS]:
            # Still include it but with itself as candidate
            pairs.append({
                "extracted_ingredient": extracted,
                "canonical_candidate": extracted,
                "is_exact_match": True
            })
            seen_extracted.add(extracted)
            continue
        
        # Find best matching canonical ingredient
        query_embedding = embedder.embed_ingredient(extracted, mode="query")
        best_candidate = None
        best_score = -1.0
        
        for canonical in CANONICAL_INGREDIENTS:
            canonical_lower = canonical.lower().strip()
            if canonical_lower == extracted:
                # Exact match
                best_candidate = canonical_lower
                best_score = 1.0
                break
            
            canonical_embedding = embedder.embed_ingredient(canonical, mode="document")
            score = embedder.compute_similarity(query_embedding, canonical_embedding)
            
            if score > best_score:
                best_score = score
                best_candidate = canonical_lower
        
        if best_candidate:
            pairs.append({
                "extracted_ingredient": extracted,
                "canonical_candidate": best_candidate,
                "similarity_score": best_score,
                "is_exact_match": False
            })
            seen_extracted.add(extracted)
    
    # If we need more pairs, create variations
    if len(pairs) < num_pairs:
        # Add more pairs by using different canonical candidates
        for extracted in shuffled_ingredients:
            if len(pairs) >= num_pairs:
                break
            
            if extracted in seen_extracted:
                continue
            
            # Get top 3 candidates
            query_embedding = embedder.embed_ingredient(extracted, mode="query")
            candidates_with_scores = []
            
            for canonical in CANONICAL_INGREDIENTS:
                canonical_lower = canonical.lower().strip()
                if canonical_lower == extracted:
                    continue
                
                canonical_embedding = embedder.embed_ingredient(canonical, mode="document")
                score = embedder.compute_similarity(query_embedding, canonical_embedding)
                candidates_with_scores.append((canonical_lower, score))
            
            # Sort by score descending
            candidates_with_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Use second or third best if not already used
            for canonical_lower, score in candidates_with_scores[:3]:
                # Check if this pair is already in our list
                pair_key = (extracted, canonical_lower)
                if not any(p["extracted_ingredient"] == extracted and 
                          p["canonical_candidate"] == canonical_lower 
                          for p in pairs):
                    pairs.append({
                        "extracted_ingredient": extracted,
                        "canonical_candidate": canonical_lower,
                        "similarity_score": score,
                        "is_exact_match": False
                    })
                    break
            
            if len(pairs) >= num_pairs:
                break
    
    return pairs[:num_pairs]


def compute_similarity_scores(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute similarity scores for all pairs using EmbeddingGemma.
    
    Args:
        pairs: List of pairs (may or may not have similarity_score already)
        
    Returns:
        List of pairs with computed similarity_score
    """
    embedder = get_ingredient_embedder()
    
    for pair in pairs:
        if "similarity_score" not in pair or pair.get("similarity_score") is None:
            extracted = pair["extracted_ingredient"]
            canonical = pair["canonical_candidate"]
            
            # Exact match
            if extracted.lower().strip() == canonical.lower().strip():
                pair["similarity_score"] = 1.0
                pair["is_exact_match"] = True
            else:
                query_embedding = embedder.embed_ingredient(extracted, mode="query")
                canonical_embedding = embedder.embed_ingredient(canonical, mode="document")
                score = embedder.compute_similarity(query_embedding, canonical_embedding)
                pair["similarity_score"] = score
                pair["is_exact_match"] = False
    
    return pairs


def load_ground_truth(file_path: Path | None = None) -> list[dict[str, Any]]:
    """Load ground truth labels from file.
    
    Args:
        file_path: Path to ground truth file (JSON or CSV). If None, uses default location.
        
    Returns:
        List of pairs with 'is_match' labels
    """
    if file_path is None:
        file_path = EVAL_DIR / "threshold_ground_truth.json"
    
    if not file_path.exists():
        return []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        if file_path.suffix == '.json':
            return json.load(f)
        elif file_path.suffix == '.csv':
            import csv
            pairs = []
            reader = csv.DictReader(f)
            for row in reader:
                pairs.append({
                    "extracted_ingredient": row["extracted_ingredient"],
                    "canonical_candidate": row["canonical_candidate"],
                    "similarity_score": float(row.get("similarity_score", 0.0)),
                    "is_match": row["is_match"].lower() in ['true', '1', 'yes', 'match']
                })
            return pairs
    
    return []


def save_ground_truth_template(pairs: list[dict[str, Any]], file_path: Path | None = None) -> None:
    """Save ground truth template file for manual labeling.
    
    Args:
        pairs: List of pairs to save
        file_path: Output file path. If None, uses default location.
    """
    if file_path is None:
        file_path = EVAL_DIR / "threshold_test_pairs.json"
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(pairs, f, indent=2, ensure_ascii=False)
    
    print(f"Saved {len(pairs)} test pairs to {file_path}")
    print("Please manually label them as True Match (is_match: true) or False Match (is_match: false)")
    print(f"Then save as threshold_ground_truth.json in the same directory")


def evaluate_metrics_at_threshold(
    pairs: list[dict[str, Any]],
    threshold: float
) -> dict[str, float]:
    """Evaluate Precision, Recall, F1-score at a given threshold.
    
    Args:
        pairs: List of pairs with 'similarity_score' and 'is_match' (ground truth)
        threshold: Similarity threshold
        
    Returns:
        Dictionary with precision, recall, f1_score
    """
    y_true = []
    y_pred = []
    
    for pair in pairs:
        if "is_match" not in pair:
            continue
        
        true_label = 1 if pair["is_match"] else 0
        score = pair.get("similarity_score", 0.0)
        pred_label = 1 if score >= threshold else 0
        
        y_true.append(true_label)
        y_pred.append(pred_label)
    
    if not y_true:
        return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "tp": 0, "fp": 0, "tn": 0, "fn": 0}
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.size == 1:
        # Only one class
        if y_true[0] == 1:
            tp = len(y_true) if y_pred[0] == 1 else 0
            fp = 0
            tn = 0
            fn = 0 if y_pred[0] == 1 else len(y_true)
        else:
            tp = 0
            fp = 0
            tn = len(y_true) if y_pred[0] == 0 else 0
            fn = 0
    else:
        tn, fp, fn, tp = cm.ravel()
    
    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }


def evaluate_tri_state_metrics(
    pairs: list[dict[str, Any]],
    high_threshold: float,
    low_threshold: float
) -> dict[str, float]:
    """Evaluate tri-state classification metrics.
    
    Tri-state logic:
    - score >= high_threshold: Auto-merge (high confidence)
    - low_threshold <= score < high_threshold: Medium confidence (pending)
    - score < low_threshold: Low confidence (pending)
    
    Args:
        pairs: List of pairs with 'similarity_score' and 'is_match'
        high_threshold: High threshold (θhigh)
        low_threshold: Low threshold (θlow)
        
    Returns:
        Dictionary with metrics for each zone
    """
    if high_threshold <= low_threshold:
        raise ValueError(f"high_threshold ({high_threshold}) must be > low_threshold ({low_threshold})")
    
    high_zone = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "total": 0}
    medium_zone = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "total": 0}
    low_zone = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "total": 0}
    
    for pair in pairs:
        if "is_match" not in pair:
            continue
        
        score = pair.get("similarity_score", 0.0)
        is_match = pair["is_match"]
        
        if score >= high_threshold:
            high_zone["total"] += 1
            if is_match:
                high_zone["tp"] += 1
            else:
                high_zone["fp"] += 1
        elif score >= low_threshold:
            medium_zone["total"] += 1
            if is_match:
                medium_zone["tp"] += 1
            else:
                medium_zone["fp"] += 1
        else:
            low_zone["total"] += 1
            if is_match:
                low_zone["fn"] = low_zone.get("fn", 0) + 1  # False negative (should match but doesn't)
            else:
                low_zone["tn"] = low_zone.get("tn", 0) + 1  # True negative (correctly doesn't match)
    
    def calc_metrics(zone: dict) -> dict:
        total = zone["total"]
        if total == 0:
            return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "total": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0}
        
        tp = zone.get("tp", 0)
        fp = zone.get("fp", 0)
        tn = zone.get("tn", 0)
        fn = zone.get("fn", 0)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "total": total,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn
        }
    
    return {
        "high_zone": calc_metrics(high_zone),
        "medium_zone": calc_metrics(medium_zone),
        "low_zone": calc_metrics(low_zone)
    }


def find_optimal_thresholds(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Find optimal thresholds (θhigh and θlow) based on metrics.
    
    Strategy:
    - θhigh: Choose threshold with high precision (>=0.90) and reasonable recall
    - θlow: Choose threshold at "elbow point" of Precision-Recall curve (trade-off point)
    
    Args:
        pairs: List of pairs with 'similarity_score' and 'is_match'
        
    Returns:
        Dictionary with optimal thresholds and metrics
    """
    # Filter pairs with ground truth labels
    labeled_pairs = [p for p in pairs if "is_match" in p]
    
    if len(labeled_pairs) < 10:
        raise ValueError(f"Need at least 10 labeled pairs, got {len(labeled_pairs)}")
    
    # Extract scores and labels
    scores = np.array([p.get("similarity_score", 0.0) for p in labeled_pairs])
    labels = np.array([1 if p["is_match"] else 0 for p in labeled_pairs])
    
    # Evaluate at multiple thresholds
    thresholds = np.arange(0.5, 0.96, 0.05)
    results = []
    
    for threshold in thresholds:
        metrics = evaluate_metrics_at_threshold(labeled_pairs, threshold)
        metrics["threshold"] = threshold
        results.append(metrics)
    
    # Find θhigh: threshold with precision >= 0.90 and highest F1-score
    high_candidates = [r for r in results if r["precision"] >= 0.90]
    if high_candidates:
        optimal_high = max(high_candidates, key=lambda x: x["f1_score"])
        theta_high = optimal_high["threshold"]
    else:
        # Fallback: threshold with highest precision
        optimal_high = max(results, key=lambda x: x["precision"])
        theta_high = optimal_high["threshold"]
    
    # Find θlow: threshold at elbow point of Precision-Recall curve
    # Elbow point: maximum of precision * recall (F1-score is harmonic mean, we want geometric mean)
    # Or use the point where precision starts to drop significantly
    precisions = [r["precision"] for r in results]
    recalls = [r["recall"] for r in results]
    f1_scores = [r["f1_score"] for r in results]
    
    # Method 1: Threshold with maximum F1-score (but must be < θhigh)
    valid_low_results = [r for r in results if r["threshold"] < theta_high - 0.05]
    if valid_low_results:
        optimal_low_f1 = max(valid_low_results, key=lambda x: x["f1_score"])
        theta_low_f1 = optimal_low_f1["threshold"]
    else:
        theta_low_f1 = theta_high - 0.1
    
    # Method 2: Elbow point using geometric mean (precision * recall)
    geometric_means = [p * r for p, r in zip(precisions, recalls)]
    max_gm_idx = np.argmax(geometric_means)
    theta_low_gm = results[max_gm_idx]["threshold"]
    
    # Choose θlow as the minimum of the two methods (more conservative)
    theta_low = min(theta_low_f1, theta_low_gm)
    
    # Ensure minimum gap
    if theta_high - theta_low < 0.05:
        theta_low = max(0.5, theta_high - 0.1)
    
    # Get metrics at optimal thresholds
    high_metrics = evaluate_metrics_at_threshold(labeled_pairs, theta_high)
    low_metrics = evaluate_metrics_at_threshold(labeled_pairs, theta_low)
    tri_state_metrics = evaluate_tri_state_metrics(labeled_pairs, theta_high, theta_low)
    
    return {
        "theta_high": theta_high,
        "theta_low": theta_low,
        "high_threshold_metrics": high_metrics,
        "low_threshold_metrics": low_metrics,
        "tri_state_metrics": tri_state_metrics,
        "all_threshold_results": results
    }


def generate_visualizations(
    pairs: list[dict[str, Any]],
    optimal_results: dict[str, Any],
    output_path: Path | None = None
) -> None:
    """Generate Precision-Recall curve and F1-score plots.
    
    Args:
        pairs: List of pairs with ground truth labels
        optimal_results: Results from find_optimal_thresholds
        output_path: Output file path for plots
    """
    if output_path is None:
        output_path = EVAL_DIR / "threshold_analysis_plots.png"
    
    labeled_pairs = [p for p in pairs if "is_match" in p]
    if not labeled_pairs:
        print("Warning: No labeled pairs for visualization")
        return
    
    scores = np.array([p.get("similarity_score", 0.0) for p in labeled_pairs])
    labels = np.array([1 if p["is_match"] else 0 for p in labeled_pairs])
    
    # Calculate precision-recall curve
    precision, recall, thresholds_pr = precision_recall_curve(labels, scores)
    
    # Get results at multiple thresholds
    all_results = optimal_results["all_threshold_results"]
    threshold_values = [r["threshold"] for r in all_results]
    precisions_at_thresh = [r["precision"] for r in all_results]
    recalls_at_thresh = [r["recall"] for r in all_results]
    f1_scores = [r["f1_score"] for r in all_results]
    
    theta_high = optimal_results["theta_high"]
    theta_low = optimal_results["theta_low"]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Threshold Evaluation: Precision-Recall Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Precision-Recall Curve (sklearn version)
    ax1 = axes[0, 0]
    ax1.plot(recall, precision, linewidth=2, label='PR Curve')
    # Mark optimal thresholds
    high_idx = np.argmin(np.abs(threshold_values - theta_high))
    low_idx = np.argmin(np.abs(threshold_values - theta_low))
    ax1.scatter([recalls_at_thresh[high_idx]], [precisions_at_thresh[high_idx]], 
                color='red', s=200, marker='*', label=f'θhigh={theta_high:.2f}', zorder=5)
    ax1.scatter([recalls_at_thresh[low_idx]], [precisions_at_thresh[low_idx]], 
                color='blue', s=200, marker='*', label=f'θlow={theta_low:.2f}', zorder=5)
    ax1.set_xlabel('Recall', fontsize=12)
    ax1.set_ylabel('Precision', fontsize=12)
    ax1.set_title('Precision-Recall Curve', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: F1-Score vs Threshold
    ax2 = axes[0, 1]
    ax2.plot(threshold_values, f1_scores, 'o-', linewidth=2, markersize=6)
    ax2.axvline(theta_high, color='red', linestyle='--', linewidth=2, label=f'θhigh={theta_high:.2f}')
    ax2.axvline(theta_low, color='blue', linestyle='--', linewidth=2, label=f'θlow={theta_low:.2f}')
    ax2.set_xlabel('Threshold', fontsize=12)
    ax2.set_ylabel('F1-Score', fontsize=12)
    ax2.set_title('F1-Score vs Threshold', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Precision vs Threshold
    ax3 = axes[1, 0]
    ax3.plot(threshold_values, precisions_at_thresh, 'o-', linewidth=2, markersize=6, label='Precision', color='green')
    ax3.plot(threshold_values, recalls_at_thresh, 'o-', linewidth=2, markersize=6, label='Recall', color='orange')
    ax3.axvline(theta_high, color='red', linestyle='--', linewidth=2, label=f'θhigh={theta_high:.2f}')
    ax3.axvline(theta_low, color='blue', linestyle='--', linewidth=2, label=f'θlow={theta_low:.2f}')
    ax3.set_xlabel('Threshold', fontsize=12)
    ax3.set_ylabel('Score', fontsize=12)
    ax3.set_title('Precision & Recall vs Threshold', fontsize=14)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Confusion Matrices at optimal thresholds
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Get confusion matrices
    high_metrics = optimal_results["high_threshold_metrics"]
    low_metrics = optimal_results["low_threshold_metrics"]
    
    high_cm = np.array([[high_metrics["tn"], high_metrics["fp"]],
                        [high_metrics["fn"], high_metrics["tp"]]])
    low_cm = np.array([[low_metrics["tn"], low_metrics["fp"]],
                       [low_metrics["fn"], low_metrics["tp"]]])
    
    # Create text summary instead of confusion matrix
    summary_text = f"""
Optimal Thresholds:
  θhigh = {theta_high:.2f}
  θlow = {theta_low:.2f}

At θhigh={theta_high:.2f}:
  Precision: {high_metrics['precision']:.3f}
  Recall: {high_metrics['recall']:.3f}
  F1-Score: {high_metrics['f1_score']:.3f}
  TP: {high_metrics['tp']}, FP: {high_metrics['fp']}
  FN: {high_metrics['fn']}, TN: {high_metrics['tn']}

At θlow={theta_low:.2f}:
  Precision: {low_metrics['precision']:.3f}
  Recall: {low_metrics['recall']:.3f}
  F1-Score: {low_metrics['f1_score']:.3f}
  TP: {low_metrics['tp']}, FP: {low_metrics['fp']}
  FN: {low_metrics['fn']}, TN: {low_metrics['tn']}

Total Labeled Pairs: {len(labeled_pairs)}
"""
    ax4.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
             verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved visualizations to {output_path}")
    plt.close()


def generate_report(
    pairs: list[dict[str, Any]],
    optimal_results: dict[str, Any],
    output_path: Path | None = None
) -> dict[str, Any]:
    """Generate evaluation report in JSON format.
    
    Args:
        pairs: List of pairs with ground truth labels
        optimal_results: Results from find_optimal_thresholds
        output_path: Output file path for JSON report
        
    Returns:
        Report dictionary
    """
    labeled_pairs = [p for p in pairs if "is_match" in p]
    
    report = {
        "evaluation_metadata": {
            "date": datetime.now().isoformat(),
            "sample_size": len(labeled_pairs),
            "methodology": "Empirical evaluation on ingredient pairs with ground truth labels",
            "evaluation_type": "Precision-Recall analysis optimizing F1-score for tri-state classification"
        },
        "optimal_thresholds": {
            "theta_high": optimal_results["theta_high"],
            "theta_low": optimal_results["theta_low"],
            "justification": (
                f"θhigh={optimal_results['theta_high']:.2f} selected for high precision (>=0.90) "
                f"with optimal F1-score. θlow={optimal_results['theta_low']:.2f} selected at "
                "elbow point of Precision-Recall curve (trade-off between precision and recall)."
            )
        },
        "metrics_at_optimal_thresholds": {
            "high_threshold": optimal_results["high_threshold_metrics"],
            "low_threshold": optimal_results["low_threshold_metrics"],
            "tri_state_classification": optimal_results["tri_state_metrics"]
        },
        "all_threshold_results": optimal_results["all_threshold_results"],
        "statistics": {
            "total_pairs": len(pairs),
            "labeled_pairs": len(labeled_pairs),
            "true_matches": sum(1 for p in labeled_pairs if p.get("is_match")),
            "false_matches": sum(1 for p in labeled_pairs if not p.get("is_match")),
            "score_range": {
                "min": min(p.get("similarity_score", 0.0) for p in labeled_pairs) if labeled_pairs else 0.0,
                "max": max(p.get("similarity_score", 1.0) for p in labeled_pairs) if labeled_pairs else 1.0,
                "mean": np.mean([p.get("similarity_score", 0.0) for p in labeled_pairs]) if labeled_pairs else 0.0,
                "std": np.std([p.get("similarity_score", 0.0) for p in labeled_pairs]) if labeled_pairs else 0.0
            }
        }
    }
    
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Saved evaluation report to {output_path}")
    
    return report


def main():
    """Main evaluation pipeline."""
    print("=" * 80)
    print("Threshold Evaluation for Ingredient Canonicalization")
    print("=" * 80)
    print()
    
    # Step 1: Collect extracted ingredients
    print("Step 1: Collecting extracted ingredients from ground_truth.json...")
    try:
        extracted_ingredients = collect_extracted_ingredients()
        print(f"Collected {len(extracted_ingredients)} unique extracted ingredients")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return
    except ValueError as e:
        print(f"ERROR: {e}")
        return
    print()
    
    # Step 2: Generate test pairs
    print("Step 2: Generating 100 test pairs...")
    pairs = generate_test_pairs(extracted_ingredients, num_pairs=100)
    print(f"Generated {len(pairs)} test pairs")
    print()
    
    # Step 3: Compute similarity scores
    print("Step 3: Computing similarity scores using EmbeddingGemma...")
    pairs = compute_similarity_scores(pairs)
    print(f"Computed similarity scores for {len(pairs)} pairs")
    print()
    
    # Step 4: Load or create ground truth
    print("Step 4: Loading ground truth labels...")
    ground_truth_file = EVAL_DIR / "threshold_ground_truth.json"
    
    if ground_truth_file.exists():
        print(f"Found existing ground truth file: {ground_truth_file}")
        ground_truth = load_ground_truth(ground_truth_file)
        
        # Merge ground truth labels into pairs
        gt_dict = {(p["extracted_ingredient"], p["canonical_candidate"]): p.get("is_match")
                   for p in ground_truth}
        
        for pair in pairs:
            key = (pair["extracted_ingredient"], pair["canonical_candidate"])
            if key in gt_dict:
                pair["is_match"] = gt_dict[key]
        
        labeled_count = sum(1 for p in pairs if "is_match" in p)
        print(f"Loaded {labeled_count} labeled pairs from ground truth")
    else:
        print("No ground truth file found. Saving template for manual labeling...")
        save_ground_truth_template(pairs)
        print("\nPlease manually label the pairs in threshold_test_pairs.json")
        print("Set 'is_match': true for True Matches, 'is_match': false for False Matches")
        print("Then save as threshold_ground_truth.json and run this script again.")
        return
    
    # Validate that we have enough labeled pairs
    labeled_pairs = [p for p in pairs if "is_match" in p]
    if len(labeled_pairs) < 10:
        print(f"\nERROR: Need at least 10 labeled pairs, but only found {len(labeled_pairs)}")
        print("Please complete the ground truth labeling first.")
        return
    
    print(f"Proceeding with {len(labeled_pairs)} labeled pairs for evaluation")
    print()
    
    # Step 5: Find optimal thresholds
    print("Step 5: Finding optimal thresholds...")
    optimal_results = find_optimal_thresholds(pairs)
    theta_high = optimal_results["theta_high"]
    theta_low = optimal_results["theta_low"]
    print(f"Optimal θhigh = {theta_high:.2f}")
    print(f"Optimal θlow = {theta_low:.2f}")
    print()
    
    # Step 6: Generate visualizations
    print("Step 6: Generating visualizations...")
    generate_visualizations(pairs, optimal_results)
    print()
    
    # Step 7: Generate report
    print("Step 7: Generating evaluation report...")
    report = generate_report(pairs, optimal_results, EVAL_DIR / "threshold_evaluation_report.json")
    print()
    
    # Print summary
    print("=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Sample Size: {len(labeled_pairs)} pairs")
    print(f"Optimal θhigh: {theta_high:.2f}")
    print(f"  Precision: {optimal_results['high_threshold_metrics']['precision']:.3f}")
    print(f"  Recall: {optimal_results['high_threshold_metrics']['recall']:.3f}")
    print(f"  F1-Score: {optimal_results['high_threshold_metrics']['f1_score']:.3f}")
    print()
    print(f"Optimal θlow: {theta_low:.2f}")
    print(f"  Precision: {optimal_results['low_threshold_metrics']['precision']:.3f}")
    print(f"  Recall: {optimal_results['low_threshold_metrics']['recall']:.3f}")
    print(f"  F1-Score: {optimal_results['low_threshold_metrics']['f1_score']:.3f}")
    print()
    print("=" * 80)
    print("Evaluation complete!")
    print(f"Results saved to: {EVAL_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()

