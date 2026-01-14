"""
Test GGUF Models với Ollama

Script để tự động test các GGUF models trong thư mục models/gemma-3-1b-it-GGUF:
1. Tự động phát hiện các GGUF files
2. Import từng GGUF file vào Ollama với tên model riêng
3. Chạy evaluation với từng model
4. So sánh kết quả và tạo báo cáo tổng hợp
"""

import json
import sys
import os
from pathlib import Path
from typing import Any
import numpy as np
from datetime import datetime

# Import functions from ingredient_extraction_evaluation.py
from ingredient_extraction_evaluation import (
    normalize_ingredient,
    calculate_precision_recall_f1,
    calculate_map_score,
    calculate_exact_match_ratio,
)
from src.services.gemma_extractor_ollama import GemmaExtractorOllama

# Fix encoding for Windows console and force unbuffered output
if sys.platform == 'win32':
    import io
    # Only wrap if not already wrapped and buffer exists
    if not isinstance(sys.stdout, io.TextIOWrapper) and hasattr(sys.stdout, 'buffer'):
        try:
            sys.stdout = io.TextIOWrapper(
                sys.stdout.buffer, 
                encoding='utf-8',
                line_buffering=True
            )
        except (ValueError, AttributeError):
            # If wrapping fails, try to set encoding without wrapping
            try:
                if hasattr(sys.stdout, 'reconfigure'):
                    sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
            except (AttributeError, ValueError):
                pass
else:
    # For non-Windows, try to reconfigure if possible
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        # Fallback for older Python versions or when reconfigure fails
        try:
            sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
        except (OSError, ValueError):
            # If all else fails, just continue with default buffering
            pass


def discover_gguf_files(models_dir: Path) -> list[Path]:
    """Discover all GGUF files in the models directory.
    
    Args:
        models_dir: Path to directory containing GGUF files.
        
    Returns:
        List of GGUF file paths, sorted by filename.
    """
    if not models_dir.exists():
        raise ValueError(f"Models directory not found: {models_dir}")
    
    gguf_files = sorted(models_dir.glob("*.gguf"))
    print(f"✓ Found {len(gguf_files)} GGUF files in {models_dir}", flush=True)
    for gguf_file in gguf_files:
        print(f"  - {gguf_file.name}", flush=True)
    
    return gguf_files


def run_evaluation_for_model(
    gguf_path: Path,
    max_samples: int = 100,
    ground_truth_file: Path = Path("evaluation/ground_truth.json"),
) -> dict[str, Any]:
    """Run evaluation for a specific GGUF model.
    
    Args:
        gguf_path: Path to GGUF file.
        max_samples: Maximum number of samples to evaluate.
        ground_truth_file: Path to ground truth JSON file.
        
    Returns:
        Dictionary containing evaluation results and metrics.
    """
    model_name = gguf_path.stem  # Get model name from filename
    
    print("\n" + "="*80, flush=True)
    print(f"Evaluating model: {model_name}", flush=True)
    print(f"GGUF file: {gguf_path}", flush=True)
    print("="*80, flush=True)
    
    # Load ground truth
    if not ground_truth_file.exists():
        raise ValueError(f"Ground truth file not found: {ground_truth_file}")
    
    with open(ground_truth_file, 'r', encoding='utf-8') as f:
        recipes = json.load(f)
    
    # Limit samples
    if len(recipes) > max_samples:
        print(f"⚠ Limiting to first {max_samples} recipes (from {len(recipes)} total)", flush=True)
        recipes = recipes[:max_samples]
    
    # Prepare data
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
            skipped += 1
            continue
        
        text_input = description_expand if description_expand else description
        if not text_input:
            skipped += 1
            continue
        
        ground_truths.append(gt_ingredients)
        descriptions.append(text_input)
        dish_names.append(title)
    
    print(f"✓ Prepared {len(ground_truths)} valid test samples (skipped {skipped})", flush=True)
    
    # Initialize extractor with GGUF file path
    print(f"\nInitializing GemmaExtractorOllama with GGUF file...", flush=True)
    try:
        extractor = GemmaExtractorOllama(
            model=str(gguf_path.resolve()),
            preload=True
        )
        print("✓ Extractor initialized successfully", flush=True)
    except Exception as e:
        print(f"✗ Error initializing extractor: {e}", flush=True, file=sys.stderr)
        import traceback
        traceback.print_exc()
        return {
            "model_name": model_name,
            "gguf_file": str(gguf_path),
            "error": str(e),
            "success": False,
        }
    
    # Run evaluation
    print(f"\nRunning evaluation on {len(ground_truths)} samples...", flush=True)
    print(f"⚠ This may take several minutes (~{len(ground_truths) * 2} seconds estimated)\n", flush=True)
    
    predictions = []
    precisions = []
    recalls = []
    f1s = []
    emrs = []
    errors = 0
    
    start_time = datetime.now()
    
    for i, (description, gt, dish_name) in enumerate(zip(descriptions, ground_truths, dish_names), 1):
        print(f"  [{i}/{len(ground_truths)}] Processing: {dish_name[:60]}...", flush=True)
        
        try:
            result = extractor.extract_from_description(description)
            pred = result.get('ingredients', [])
            
            # Normalize predictions
            pred = [normalize_ingredient(ing) for ing in pred]
            predictions.append(pred)
            
            # Calculate metrics
            precision, recall, f1 = calculate_precision_recall_f1(pred, gt, fuzzy_match=True)
            emr = calculate_exact_match_ratio(pred, gt)
            
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)
            emrs.append(emr)
            
            # Progress logging
            elapsed = (datetime.now() - start_time).total_seconds()
            avg_time = elapsed / i
            remaining = (len(ground_truths) - i) * avg_time
            
            print(f"      ✓ Completed! Pred: {len(pred)} | GT: {len(gt)} | F1: {f1:.3f}", flush=True)
            print(f"      Progress: {i*100/len(ground_truths):.1f}% | Elapsed: {elapsed:.0f}s | ETA: {remaining:.0f}s\n", flush=True)
            
        except Exception as e:
            errors += 1
            elapsed = (datetime.now() - start_time).total_seconds()
            print(f"      ✗ ERROR: {e}", flush=True, file=sys.stderr)
            print(f"      Skipping this sample...\n", flush=True)
            predictions.append([])
            precisions.append(0.0)
            recalls.append(0.0)
            f1s.append(0.0)
            emrs.append(0.0)
    
    elapsed_time = (datetime.now() - start_time).total_seconds()
    
    # Calculate mAP
    print("Calculating mAP...", flush=True)
    map_score = calculate_map_score(predictions, ground_truths)
    
    # Compile results
    results = {
        "model_name": model_name,
        "gguf_file": str(gguf_path),
        "success": True,
        "total_samples": len(ground_truths),
        "errors": errors,
        "metrics": {
            "precision_macro": float(np.mean(precisions)),
            "recall_macro": float(np.mean(recalls)),
            "f1_macro": float(np.mean(f1s)),
            "exact_match_ratio": float(np.mean(emrs)),
            "map": float(map_score),
        },
        "timing": {
            "total_seconds": elapsed_time,
            "avg_per_sample": elapsed_time / len(ground_truths) if ground_truths else 0,
        },
        "evaluation_date": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    
    print(f"\n{'='*80}", flush=True)
    print(f"✓ Evaluation completed for {model_name}", flush=True)
    print(f"  Total samples: {len(ground_truths)} | Errors: {errors}", flush=True)
    print(f"  Total time: {elapsed_time:.1f}s | Avg: {elapsed_time/len(ground_truths):.2f}s per sample", flush=True)
    print(f"  Precision: {results['metrics']['precision_macro']:.4f}", flush=True)
    print(f"  Recall: {results['metrics']['recall_macro']:.4f}", flush=True)
    print(f"  F1-score: {results['metrics']['f1_macro']:.4f}", flush=True)
    print(f"  mAP: {results['metrics']['map']:.4f}", flush=True)
    print(f"{'='*80}\n", flush=True)
    
    return results


def compare_model_results(all_results: dict[str, dict]) -> None:
    """Compare results across all models and generate summary report.
    
    Args:
        all_results: Dictionary mapping model names to their evaluation results.
    """
    print("\n" + "="*80, flush=True)
    print("COMPARISON REPORT: All GGUF Models", flush=True)
    print("="*80, flush=True)
    
    # Filter successful results
    successful_results = {
        name: result for name, result in all_results.items()
        if result.get("success", False)
    }
    
    if not successful_results:
        print("✗ No successful evaluations to compare!", flush=True)
        return
    
    # Sort by F1-score (descending)
    sorted_models = sorted(
        successful_results.items(),
        key=lambda x: x[1]["metrics"]["f1_macro"],
        reverse=True
    )
    
    # Print comparison table
    print(f"\n{'Model Name':<40} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'mAP':<12} {'Avg Time':<12}", flush=True)
    print("-"*100, flush=True)
    
    for model_name, result in sorted_models:
        metrics = result["metrics"]
        timing = result["timing"]
        print(
            f"{model_name:<40} "
            f"{metrics['precision_macro']:<12.4f} "
            f"{metrics['recall_macro']:<12.4f} "
            f"{metrics['f1_macro']:<12.4f} "
            f"{metrics['map']:<12.4f} "
            f"{timing['avg_per_sample']:<12.2f}",
            flush=True
        )
    
    # Best model
    best_model_name, best_result = sorted_models[0]
    print(f"\n{'='*80}", flush=True)
    print(f"🏆 BEST MODEL: {best_model_name}", flush=True)
    print(f"   F1-Score: {best_result['metrics']['f1_macro']:.4f}", flush=True)
    print(f"   mAP: {best_result['metrics']['map']:.4f}", flush=True)
    print(f"   Precision: {best_result['metrics']['precision_macro']:.4f}", flush=True)
    print(f"   Recall: {best_result['metrics']['recall_macro']:.4f}", flush=True)
    print(f"   Avg Time per Sample: {best_result['timing']['avg_per_sample']:.2f}s", flush=True)
    print(f"{'='*80}\n", flush=True)
    
    # Save results to JSON
    output_file = Path("evaluation/gguf_models_comparison.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    comparison_data = {
        "comparison_date": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "total_models_tested": len(all_results),
        "successful_evaluations": len(successful_results),
        "best_model": {
            "name": best_model_name,
            "metrics": best_result["metrics"],
        },
        "all_results": all_results,
        "ranking": [
            {
                "rank": i + 1,
                "model_name": name,
                "f1_score": result["metrics"]["f1_macro"],
                "map": result["metrics"]["map"],
            }
            for i, (name, result) in enumerate(sorted_models)
        ],
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(comparison_data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Saved comparison results to {output_file}", flush=True)


def main():
    """Main function to test all GGUF models."""
    print("="*80, flush=True)
    print(f"GGUF Models Evaluation - Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("="*80, flush=True)
    
    # Configuration
    models_dir = Path("models/gemma-3-1b-it-GGUF")
    max_samples = 100
    ground_truth_file = Path("evaluation/ground_truth.json")
    
    # Discover GGUF files
    print(f"\n[Step 1/3] Discovering GGUF files in {models_dir}...", flush=True)
    try:
        gguf_files = discover_gguf_files(models_dir)
    except Exception as e:
        print(f"✗ Error discovering GGUF files: {e}", flush=True, file=sys.stderr)
        return
    
    if not gguf_files:
        print("✗ No GGUF files found!", flush=True)
        return
    
    # Run evaluation for each model
    print(f"\n[Step 2/3] Running evaluation for {len(gguf_files)} models...", flush=True)
    all_results = {}
    
    for i, gguf_file in enumerate(gguf_files, 1):
        print(f"\n[{i}/{len(gguf_files)}] Processing: {gguf_file.name}", flush=True)
        try:
            result = run_evaluation_for_model(
                gguf_file,
                max_samples=max_samples,
                ground_truth_file=ground_truth_file,
            )
            all_results[result["model_name"]] = result
        except Exception as e:
            print(f"✗ Error evaluating {gguf_file.name}: {e}", flush=True, file=sys.stderr)
            import traceback
            traceback.print_exc()
            all_results[gguf_file.stem] = {
                "model_name": gguf_file.stem,
                "gguf_file": str(gguf_file),
                "error": str(e),
                "success": False,
            }
    
    # Compare results
    print(f"\n[Step 3/3] Comparing results...", flush=True)
    compare_model_results(all_results)
    
    print("\n" + "="*80, flush=True)
    print(f"Evaluation completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("="*80, flush=True)


if __name__ == "__main__":
    main()
