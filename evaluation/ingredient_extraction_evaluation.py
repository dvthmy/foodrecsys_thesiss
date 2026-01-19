"""
Ingredient Extraction Evaluation Script

Evaluates:
- Baseline: Keyword Matching từ description
- AI Method: Gemma 3 1B extraction từ description

Ground Truth: Parsed từ ingredients field (KHÔNG dùng Gemma để tránh bias)

Metrics:
- Precision, Recall, F1-score (macro/micro)
- Mean Average Precision (mAP)
- Exact Match Ratio (EMR)
"""

import json
import re
import sys
import os
from pathlib import Path
from typing import Any
import numpy as np
from datetime import datetime

from src.services.gemma_extractor_ollama import get_gemma_extractor_ollama

# Fix encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Force unbuffered output for real-time logging
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    # For older Python versions, use os.fdopen
    sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)


def normalize_ingredient(ingredient: str) -> str:
    """Normalize ingredient name for comparison."""
    if not ingredient:
        return ""
    ing = ingredient.lower().strip()
    ing = re.sub(r'[^\w\s-]', '', ing)  # Remove special chars
    ing = re.sub(r'\s+', ' ', ing).strip()  # Normalize spaces
    return ing


def baseline_keyword_matching(description: str, ingredient_vocab: set[str] | None = None) -> list[str]:
    """Baseline method: Extract ingredients using simple keyword matching từ description.
    
    Args:
        description: Dish description
        ingredient_vocab: Optional vocabulary of known ingredients (from ground truth)
        
    Returns:
        List of extracted ingredients
    """
    ingredients = []
    
    # Pattern 1: Extract after verbs that typically introduce ingredients
    verb_patterns = [
        r'\b(?:featuring|made with|using|contains|includes|features|with|from|seasoned with|topped with|filled with|enriched with|simmered with|stir-fried with|cooked with|paired with|garnished with)\s+([^.,;:]+)',
        r'\b(?:loaded with|packed with|filled with)\s+([^.,;:]+)',
    ]
    
    for pattern in verb_patterns:
        matches = re.findall(pattern, description, re.IGNORECASE)
        for match in matches:
            # Split by commas and "and"
            parts = re.split(r',\s*and\s+|\s+and\s+|,', match)
            for part in parts:
                part = normalize_ingredient(part.strip())
                if part and len(part) > 2:
                    ingredients.append(part)
    
    # Pattern 2: Extract noun phrases that look like ingredients
    # Look for common ingredient patterns: "rice flour", "soy sauce", etc.
    ingredient_patterns = [
        r'\b([a-z]+(?:\s+[a-z]+)*\s+(?:flour|rice|noodles|sauce|oil|salt|pepper|garlic|ginger|onion|chicken|beef|pork|shrimp|vegetables?|herbs?|spices?))',
        r'\b(?:ground|minced|sliced|chopped|diced)\s+([a-z]+(?:\s+[a-z]+)*)',
    ]
    
    for pattern in ingredient_patterns:
        matches = re.findall(pattern, description, re.IGNORECASE)
        for match in matches:
            normalized = normalize_ingredient(match)
            if normalized and len(normalized) > 2:
                ingredients.append(normalized)
    
    # Filter by vocabulary if provided
    if ingredient_vocab:
        filtered = []
        for ing in ingredients:
            # Fuzzy match: check if ingredient contains any vocab word or vice versa
            for vocab in ingredient_vocab:
                if vocab in ing or ing in vocab:
                    filtered.append(ing)
                    break
        ingredients = filtered
    
    # Remove duplicates
    return list(set(ingredients))


def calculate_precision_recall_f1(
    predicted: list[str], 
    ground_truth: list[str],
    fuzzy_match: bool = True
) -> tuple[float, float, float]:
    """Calculate Precision, Recall, F1-score với fuzzy matching support.
    
    Args:
        predicted: List of predicted ingredients
        ground_truth: List of ground truth ingredients
        fuzzy_match: If True, use substring matching (e.g., "soy sauce" matches "low-sodium soy sauce")
        
    Returns:
        Tuple of (precision, recall, f1)
    """
    pred_set = set(normalize_ingredient(ing) for ing in predicted)
    gt_set = set(normalize_ingredient(ing) for ing in ground_truth)
    
    if not pred_set and not gt_set:
        return 1.0, 1.0, 1.0
    
    if not pred_set:
        return 0.0, 0.0, 0.0
    
    if not gt_set:
        return 0.0, 0.0, 0.0
    
    if fuzzy_match:
        # Fuzzy matching: check substring relationships
        # Track both matched predictions and ground truth to avoid double-counting
        matched_pred = set()
        matched_gt = set()
        
        for pred in pred_set:
            for gt in gt_set:
                # Skip if this GT was already matched
                if gt in matched_gt:
                    continue
                    
                # Exact match
                if pred == gt:
                    matched_pred.add(pred)
                    matched_gt.add(gt)
                    break
                # Substring match (fuzzy)
                elif pred in gt or gt in pred:
                    # Only match if significant overlap (avoid matching "salt" with "kosher salt")
                    if len(pred) > 3 and len(gt) > 3:  # Both must be meaningful
                        matched_pred.add(pred)
                        matched_gt.add(gt)
                        break
        
        # Intersection is the number of matched ground truth items (or matched predictions, they should be equal)
        intersection = len(matched_gt)
    else:
        # Exact matching only
        intersection = len(pred_set.intersection(gt_set))
        matched_pred = pred_set.intersection(gt_set)
    
    precision = intersection / len(pred_set) if pred_set else 0.0
    recall = intersection / len(gt_set) if gt_set else 0.0
    
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    return precision, recall, f1


def calculate_exact_match_ratio(predicted: list[str], ground_truth: list[str]) -> float:
    """Calculate Exact Match Ratio (EMR).
    
    EMR = 1 if predicted set exactly matches ground truth set, 0 otherwise.
    """
    pred_set = set(normalize_ingredient(ing) for ing in predicted)
    gt_set = set(normalize_ingredient(ing) for ing in ground_truth)
    
    return 1.0 if pred_set == gt_set else 0.0


def calculate_map_score(
    all_predictions: list[list[str]], 
    all_ground_truth: list[list[str]]
) -> float:
    """Calculate Mean Average Precision (mAP) for multi-label classification.
    
    Args:
        all_predictions: List of predicted ingredient lists for each sample
        all_ground_truth: List of ground truth ingredient lists for each sample
        
    Returns:
        mAP score
    """
    # Get all unique ingredients across all samples
    all_ingredients = set()
    for gt in all_ground_truth:
        for ing in gt:
            all_ingredients.add(normalize_ingredient(ing))
    for pred in all_predictions:
        for ing in pred:
            all_ingredients.add(normalize_ingredient(ing))
    
    all_ingredients = sorted(list(all_ingredients))
    ingredient_to_idx = {ing: idx for idx, ing in enumerate(all_ingredients)}
    
    if len(all_ingredients) == 0:
        return 0.0
    
    # Create binary matrices
    n_samples = len(all_predictions)
    n_classes = len(all_ingredients)
    
    y_true = np.zeros((n_samples, n_classes))
    y_pred = np.zeros((n_samples, n_classes))
    
    for i, (pred, gt) in enumerate(zip(all_predictions, all_ground_truth)):
        # Mark predicted ingredients
        for ing in pred:
            ing_norm = normalize_ingredient(ing)
            if ing_norm in ingredient_to_idx:
                y_pred[i, ingredient_to_idx[ing_norm]] = 1.0
        
        # Mark ground truth ingredients
        for ing in gt:
            ing_norm = normalize_ingredient(ing)
            if ing_norm in ingredient_to_idx:
                y_true[i, ingredient_to_idx[ing_norm]] = 1.0
    
    # Calculate mAP (average precision for each class, then mean)
    # Manual implementation of average precision
    aps = []
    for j in range(n_classes):
        if np.sum(y_true[:, j]) > 0:  # Only calculate if there are positive examples
            # Get predictions and true labels for this class
            y_pred_class = y_pred[:, j]
            y_true_class = y_true[:, j]
            
            # Sort by predicted scores (descending)
            sorted_indices = np.argsort(y_pred_class)[::-1]
            y_pred_sorted = y_pred_class[sorted_indices]
            y_true_sorted = y_true_class[sorted_indices]
            
            # Calculate precision at each threshold
            num_positives = np.sum(y_true_class)
            if num_positives == 0:
                continue
            
            # Calculate precision-recall curve
            tp = 0
            fp = 0
            precisions = []
            recalls = []
            
            for i in range(len(y_pred_sorted)):
                if y_true_sorted[i] == 1:
                    tp += 1
                else:
                    fp += 1
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / num_positives if num_positives > 0 else 0
                
                precisions.append(precision)
                recalls.append(recall)
            
            # Calculate Average Precision using trapezoidal rule
            ap = 0.0
            prev_recall = 0.0
            for i in range(len(recalls)):
                recall = recalls[i]
                precision = precisions[i]
                ap += precision * (recall - prev_recall)
                prev_recall = recall
            
            aps.append(ap)
    
    return np.mean(aps) if aps else 0.0


def evaluate_ingredient_extraction():
    """Main evaluation function."""
    
    print("="*80, flush=True)
    print(f"Ingredient Extraction Evaluation - Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("="*80, flush=True)
    
    # Load test data
    print("\n[Step 1/6] Loading ground truth data...", flush=True)
    input_file = Path("result/ground_truth.json")
    if not input_file.exists():
        print(f"Error: Ground truth file {input_file} not found!", flush=True)
        print("Please run create_ground_truth.py first to generate ground truth.", flush=True)
        return
    
    with open(input_file, 'r', encoding='utf-8') as f:
        recipes = json.load(f)
    
    print(f"✓ Loaded {len(recipes)} recipes from {input_file}", flush=True)
    
    # Limit to 100 recipes
    MAX_RECIPES = 100
    if len(recipes) > MAX_RECIPES:
        print(f"⚠ Limiting to first {MAX_RECIPES} recipes (from {len(recipes)} total)", flush=True)
        recipes = recipes[:MAX_RECIPES]
    else:
        print(f"✓ Using all {len(recipes)} recipes", flush=True)
    
    # Prepare data
    print(f"\n[Step 2/6] Preparing test data...", flush=True)
    ground_truths = []
    descriptions = []
    dish_names = []
    skipped = 0
    
    for i, recipe in enumerate(recipes, 1):
        title = recipe.get('title', '')
        description = recipe.get('description', '')
        description_expand = recipe.get('description_expand', '')
        gt_ingredients = recipe.get('ground_truth_ingredients', [])
        
        if not gt_ingredients:
            print(f"  ⚠ [{i}/{len(recipes)}] Skipping '{title}' - no ground truth ingredients", flush=True)
            skipped += 1
            continue
        
        # Use description_expand if available, otherwise description
        text_input = description_expand if description_expand else description
        if not text_input:
            print(f"  ⚠ [{i}/{len(recipes)}] Skipping '{title}' - no description", flush=True)
            skipped += 1
            continue
        
        ground_truths.append(gt_ingredients)
        descriptions.append(text_input)
        dish_names.append(title)
        
        if i % 20 == 0:
            print(f"  ✓ Processed {i}/{len(recipes)} recipes...", flush=True)
    
    print(f"✓ Prepared {len(ground_truths)} valid test samples (skipped {skipped})", flush=True)
    if dish_names:
        print(f"  Sample: '{dish_names[0]}' with {len(ground_truths[0])} ingredients", flush=True)
    
    # Build ingredient vocabulary for baseline
    print(f"\n[Step 3/6] Building ingredient vocabulary...", flush=True)
    ingredient_vocab = set()
    for gt in ground_truths:
        for ing in gt:
            ingredient_vocab.add(normalize_ingredient(ing))
    
    print(f"✓ Total unique ingredients in ground truth: {len(ingredient_vocab)}", flush=True)
    
    # Initialize Gemma extractor (Ollama)
    print(f"\n[Step 4/6] Initializing Gemma extractor with Ollama...", flush=True)
    print("  ⚠ Make sure Ollama server is running and model 'gemma3:1b' is pulled", flush=True)
    try:
        gemma_extractor = get_gemma_extractor_ollama(preload=True)
        print("✓ Gemma extractor (Ollama) initialized successfully", flush=True)
    except Exception as e:
        print(f"✗ Error initializing Gemma extractor: {e}", flush=True, file=sys.stderr)
        print(f"  Make sure Ollama is running: ollama serve", flush=True)
        print(f"  And model is pulled: ollama pull gemma3:1b", flush=True)
        import traceback
        traceback.print_exc()
        return
    
    # ========== Evaluate Baseline: Keyword Matching ==========
    print("\n" + "="*80, flush=True)
    print("[Step 5/6] Evaluating BASELINE: Keyword Matching từ Description", flush=True)
    print("="*80, flush=True)
    
    baseline_predictions = []
    baseline_precisions = []
    baseline_recalls = []
    baseline_f1s = []
    baseline_emrs = []
    
    total_samples = len(descriptions)
    print(f"Processing {total_samples} samples...\n", flush=True)
    
    for i, (description, gt, dish_name) in enumerate(zip(descriptions, ground_truths, dish_names), 1):
        # Extract using baseline
        pred = baseline_keyword_matching(description, ingredient_vocab)
        baseline_predictions.append(pred)
        
        # Calculate metrics
        precision, recall, f1 = calculate_precision_recall_f1(pred, gt, fuzzy_match=True)
        emr = calculate_exact_match_ratio(pred, gt)
        
        baseline_precisions.append(precision)
        baseline_recalls.append(recall)
        baseline_f1s.append(f1)
        baseline_emrs.append(emr)
        
        # Progress logging
        if i % 10 == 0 or i == 1:
            print(f"  [{i}/{total_samples}] {dish_name[:50]}...", flush=True)
            print(f"      GT: {len(gt)} ingredients | Pred: {len(pred)} ingredients | F1: {f1:.3f}", flush=True)
        
        if i <= 3:  # Print first 3 examples in detail
            print(f"\n    Example {i}: {dish_name}", flush=True)
            print(f"      Ground Truth ({len(gt)}): {gt[:8]}{'...' if len(gt) > 8 else ''}", flush=True)
            print(f"      Baseline ({len(pred)}): {pred[:8]}{'...' if len(pred) > 8 else ''}", flush=True)
            print(f"      Metrics: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}, EMR={emr:.1f}", flush=True)
    
    print(f"\n✓ Baseline evaluation completed ({total_samples} samples)", flush=True)
    
    print("\nCalculating mAP for baseline...", flush=True)
    baseline_map = calculate_map_score(baseline_predictions, ground_truths)
    print("✓ Baseline mAP calculated", flush=True)
    
    print(f"\nBaseline Results (Keyword Matching):", flush=True)
    print(f"  Precision (macro): {np.mean(baseline_precisions):.4f}", flush=True)
    print(f"  Recall (macro): {np.mean(baseline_recalls):.4f}", flush=True)
    print(f"  F1-score (macro): {np.mean(baseline_f1s):.4f}", flush=True)
    print(f"  Exact Match Ratio: {np.mean(baseline_emrs):.4f}", flush=True)
    print(f"  Mean Average Precision (mAP): {baseline_map:.4f}", flush=True)
    
    # ========== Evaluate Gemma 3 1B (Ollama) ==========
    print("\n" + "="*80, flush=True)
    print("[Step 6/6] Evaluating Gemma 3 1B (Ollama): AI Extraction từ Description", flush=True)
    print("="*80, flush=True)
    print(f"Processing {total_samples} samples (this may take longer)...\n", flush=True)
    print(f"⚠ WARNING: Running via Ollama - each sample takes 1-3 seconds!", flush=True)
    print(f"⚠ Estimated time: ~{total_samples * 2} seconds (~{total_samples * 2 / 60:.1f} minutes)\n", flush=True)
    
    gemma_predictions = []
    gemma_precisions = []
    gemma_recalls = []
    gemma_f1s = []
    gemma_emrs = []
    gemma_errors = 0
    
    start_time = datetime.now()
    
    for i, (description, gt, dish_name) in enumerate(zip(descriptions, ground_truths, dish_names), 1):
        # LOG TRƯỚC KHI GỌI GEMMA - Quan trọng để biết đang chạy đến món nào!
        print(f"  [{i}/{total_samples}] 🔄 Processing: {dish_name[:60]}...", flush=True)
        print(f"      Status: Calling Gemma extractor...", flush=True)
        
        try:
            # Extract using Gemma (Ollama) từ description - ĐÂY LÀ BƯỚC CHẬM
            result = gemma_extractor.extract_from_description(description)
            pred = result.get('ingredients', [])
            
            # Normalize predictions
            pred = [normalize_ingredient(ing) for ing in pred]
            gemma_predictions.append(pred)
            
            # Calculate metrics
            precision, recall, f1 = calculate_precision_recall_f1(pred, gt, fuzzy_match=True)
            emr = calculate_exact_match_ratio(pred, gt)
            
            gemma_precisions.append(precision)
            gemma_recalls.append(recall)
            gemma_f1s.append(f1)
            gemma_emrs.append(emr)
            
            # Calculate elapsed time and ETA
            elapsed = (datetime.now() - start_time).total_seconds()
            avg_time = elapsed / i
            remaining = (total_samples - i) * avg_time
            
            # LOG SAU KHI GEMMA HOÀN THÀNH
            print(f"      ✓ Completed! Pred: {len(pred)} ingredients | GT: {len(gt)} ingredients", flush=True)
            print(f"      Metrics: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}, EMR={emr:.1f}", flush=True)
            print(f"      Progress: {i*100/total_samples:.1f}% | Elapsed: {elapsed:.0f}s | ETA: {remaining:.0f}s\n", flush=True)
            
            # Print first few examples in detail
            if i <= 3:
                print(f"    📋 Detailed Example {i}: {dish_name}", flush=True)
                print(f"      Ground Truth ({len(gt)}): {gt[:8]}{'...' if len(gt) > 8 else ''}", flush=True)
                print(f"      Gemma ({len(pred)}): {pred[:8]}{'...' if len(pred) > 8 else ''}", flush=True)
                print(flush=True)
                
        except Exception as e:
            gemma_errors += 1
            elapsed = (datetime.now() - start_time).total_seconds()
            print(f"      ✗ ERROR processing '{dish_name}': {e}", flush=True, file=sys.stderr)
            print(f"      Skipping this sample and continuing...\n", flush=True)
            gemma_predictions.append([])
            gemma_precisions.append(0.0)
            gemma_recalls.append(0.0)
            gemma_f1s.append(0.0)
            gemma_emrs.append(0.0)
    
    elapsed_time = (datetime.now() - start_time).total_seconds()
    print(f"\n{'='*80}", flush=True)
    print(f"✓ Gemma evaluation completed!", flush=True)
    print(f"  Total samples: {total_samples} | Errors: {gemma_errors} | Success: {total_samples - gemma_errors}", flush=True)
    print(f"  Total time: {elapsed_time:.1f}s | Average: {elapsed_time/total_samples:.2f}s per sample", flush=True)
    print(f"{'='*80}\n", flush=True)
    
    print("Calculating mAP for Gemma...", flush=True)
    gemma_map = calculate_map_score(gemma_predictions, ground_truths)
    print("✓ Gemma mAP calculated\n", flush=True)
    
    print(f"Gemma 3 1B (Ollama) Results:", flush=True)
    print(f"  Precision (macro): {np.mean(gemma_precisions):.4f}", flush=True)
    print(f"  Recall (macro): {np.mean(gemma_recalls):.4f}", flush=True)
    print(f"  F1-score (macro): {np.mean(gemma_f1s):.4f}", flush=True)
    print(f"  Exact Match Ratio: {np.mean(gemma_emrs):.4f}", flush=True)
    print(f"  Mean Average Precision (mAP): {gemma_map:.4f}", flush=True)
    
    # ========== Comparison Table ==========
    print("\n" + "="*80, flush=True)
    print("COMPARISON TABLE: Baseline (Keyword Matching) vs Gemma 3 1B (Ollama)", flush=True)
    print("="*80, flush=True)
    print(f"{'Metric':<30} {'Baseline':<20} {'Gemma 3 1B (Ollama)':<20} {'Improvement':<15}", flush=True)
    print("-"*85, flush=True)
    
    baseline_prec = np.mean(baseline_precisions)
    gemma_prec = np.mean(gemma_precisions)
    print(f"{'Precision (macro)':<30} {baseline_prec:<20.4f} {gemma_prec:<20.4f} {gemma_prec - baseline_prec:>+15.4f}", flush=True)
    
    baseline_rec = np.mean(baseline_recalls)
    gemma_rec = np.mean(gemma_recalls)
    print(f"{'Recall (macro)':<30} {baseline_rec:<20.4f} {gemma_rec:<20.4f} {gemma_rec - baseline_rec:>+15.4f}", flush=True)
    
    baseline_f1 = np.mean(baseline_f1s)
    gemma_f1 = np.mean(gemma_f1s)
    print(f"{'F1-score (macro)':<30} {baseline_f1:<20.4f} {gemma_f1:<20.4f} {gemma_f1 - baseline_f1:>+15.4f}", flush=True)
    
    baseline_emr = np.mean(baseline_emrs)
    gemma_emr = np.mean(gemma_emrs)
    print(f"{'Exact Match Ratio':<30} {baseline_emr:<20.4f} {gemma_emr:<20.4f} {gemma_emr - baseline_emr:>+15.4f}", flush=True)
    
    print(f"{'Mean Average Precision (mAP)':<30} {baseline_map:<20.4f} {gemma_map:<20.4f} {gemma_map - baseline_map:>+15.4f}", flush=True)
    print("="*85, flush=True)
    
    # Summary
    print("\n" + "="*80, flush=True)
    print("SUMMARY", flush=True)
    print("="*80, flush=True)
    improvement_pct = ((gemma_f1 - baseline_f1) / baseline_f1 * 100) if baseline_f1 > 0 else 0
    if gemma_f1 > baseline_f1:
        print(f"✓ Gemma 3 1B (Ollama) outperforms Baseline by {improvement_pct:.1f}% in F1-score", flush=True)
        print(f"  - Better at understanding context and extracting complete ingredient lists", flush=True)
    else:
        print(f"✗ Baseline performs better than Gemma 3 1B (Ollama) by {abs(improvement_pct):.1f}% in F1-score", flush=True)
        print(f"  - May need to fine-tune Gemma prompt or adjust extraction strategy", flush=True)
    
    # Save results to JSON
    print(f"\n[Final Step] Saving results...", flush=True)
    results = {
        "evaluation_summary": {
            "total_samples": len(ground_truths),
            "evaluation_date": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "baseline": {
                "precision_macro": float(baseline_prec),
                "recall_macro": float(baseline_rec),
                "f1_macro": float(baseline_f1),
                "exact_match_ratio": float(baseline_emr),
                "map": float(baseline_map)
            },
            "gemma_3_1b_ollama": {
                "precision_macro": float(gemma_prec),
                "recall_macro": float(gemma_rec),
                "f1_macro": float(gemma_f1),
                "exact_match_ratio": float(gemma_emr),
                "map": float(gemma_map),
                "errors": gemma_errors
            }
        }
    }
    
    output_file = Path("result/ingredient_extraction_results_1.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Saved results to {output_file}", flush=True)
    
    print("\n" + "="*80, flush=True)
    print(f"Evaluation completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("="*80, flush=True)


if __name__ == "__main__":
    evaluate_ingredient_extraction()

