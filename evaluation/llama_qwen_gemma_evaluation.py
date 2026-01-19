"""
Multi-Model Ingredient Extraction Evaluation Script

Evaluates and compares:
- Baseline: Keyword Matching từ description
- Llama-3.2-1B: meta-llama/Llama-3.2-1B-Instruct
- Qwen3-1.7B: "Qwen/Qwen2.5-1.5B-Instruct",  
- Gemma 3 1B: google/gemma-3-1b-it

Ground Truth: Parsed từ ingredients field (KHÔNG dùng models để tránh bias)

Metrics:
- Precision, Recall, F1-score (macro)

Features:
- Cache system to avoid re-running models multiple times
- Load models directly from HuggingFace (no local files required)
"""

import json
import re
import sys
import os
import hashlib
import argparse
from pathlib import Path
from typing import Any
import numpy as np
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from huggingface_hub import login as hf_login
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Fix encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Force unbuffered output for real-time logging
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

# Prompt template (same as GemmaExtractor for fairness)
TEXT_PROMPT = """Extract ONLY ingredients that are EXPLICITLY mentioned in this food dish description.

Description: {description}

Return a JSON object with the following structure:
{{
    "dish_name": "Name of the dish if mentioned, otherwise 'Unknown Dish'",
    "ingredients": ["ingredient1", "ingredient2", ...],
    "cuisine": "Name of the country or regional cuisine (e.g., 'vietnamese', 'italian', 'sichuan'), or null if not identifiable",
    "confidence": "high" | "medium" | "low"
}}

CRITICAL GUIDELINES FOR INGREDIENTS:
- Extract ONLY ingredients that are EXPLICITLY mentioned in the description text
- Do NOT infer, assume, or add common ingredients that are not mentioned
- Do NOT add generic ingredients like "salt", "pepper", "water", "oil" unless they are explicitly stated
- If an ingredient is mentioned, extract it (including optional ones marked as "optional")
- Extract specific ingredient names exactly as mentioned, but normalize format:
  * Main ingredients (meats, vegetables, grains, starches) - only if explicitly mentioned
  * Sauces and condiments (e.g., "soy sauce", "fish sauce") - only if explicitly mentioned
  * Garnishes and toppings (e.g., "cilantro", "fried shallots") - only if explicitly mentioned
  * Seasonings and spices - ONLY if explicitly mentioned in the description (do NOT add default salt/pepper)
- Use lowercase for ingredient names
- Be specific with ingredient names (keep modifiers like "ground pork", not just "pork" if description says "ground pork")
- Remove quantities and measurements, keep only the ingredient name
- If the description mentions "with X" or "featuring X", extract X as an ingredient
- If the description says "seasoned with X", extract X as an ingredient

WHAT NOT TO DO:
- Do NOT infer common ingredients (e.g., do NOT add "dough" just because description mentions "pizza")
- Do NOT add ingredients based on dish name alone
- Do NOT add generic cooking ingredients unless explicitly mentioned (no default salt, pepper, water, oil)
- Do NOT extract cooking methods or techniques as ingredients (e.g., "stir-fried" is not an ingredient)
- Do NOT extract serving suggestions or accompaniments unless they are part of the dish itself

Guidelines for cuisine:
- ONLY return a real, recognized country name (e.g., "vietnamese", "japanese", "mexican") or regional cuisine name (e.g., "sichuan", "cantonese", "cajun")
- Use lowercase for cuisine names
- If you cannot confidently identify the cuisine or the dish is fusion/international, return null
- Do NOT make up cuisine names - if unsure, return null

Respond with ONLY the JSON object, no additional text."""


def normalize_ingredient(ingredient: str) -> str:
    """Normalize ingredient name for comparison."""
    if not ingredient:
        return ""
    ing = ingredient.lower().strip()
    ing = re.sub(r'[^\w\s-]', '', ing)  # Remove special chars
    ing = re.sub(r'\s+', ' ', ing).strip()  # Normalize spaces
    return ing


def baseline_keyword_matching(description: str, ingredient_vocab: set[str] | None = None) -> list[str]:
    """Baseline method: Extract ingredients using simple keyword matching từ description."""
    ingredients = []
    
    # Pattern 1: Extract after verbs that typically introduce ingredients
    verb_patterns = [
        r'\b(?:featuring|made with|using|contains|includes|features|with|from|seasoned with|topped with|filled with|enriched with|simmered with|stir-fried with|cooked with|paired with|garnished with)\s+([^.,;:]+)',
        r'\b(?:loaded with|packed with|filled with)\s+([^.,;:]+)',
    ]
    
    for pattern in verb_patterns:
        matches = re.findall(pattern, description, re.IGNORECASE)
        for match in matches:
            parts = re.split(r',\s*and\s+|\s+and\s+|,', match)
            for part in parts:
                part = normalize_ingredient(part.strip())
                if part and len(part) > 2:
                    ingredients.append(part)
    
    # Pattern 2: Extract noun phrases that look like ingredients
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
            for vocab in ingredient_vocab:
                if vocab in ing or ing in vocab:
                    filtered.append(ing)
                    break
        ingredients = filtered
    
    return list(set(ingredients))


def calculate_precision_recall_f1(
    predicted: list[str], 
    ground_truth: list[str],
    fuzzy_match: bool = True
) -> tuple[float, float, float]:
    """Calculate Precision, Recall, F1-score với fuzzy matching support."""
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
    
    precision = intersection / len(pred_set) if pred_set else 0.0
    recall = intersection / len(gt_set) if gt_set else 0.0
    
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    return precision, recall, f1


def compute_ground_truth_hash(descriptions: list[str], ground_truths: list[list[str]]) -> str:
    """Compute hash of ground truth data to detect changes."""
    data_str = json.dumps({
        "descriptions": descriptions,
        "ground_truths": ground_truths
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data_str.encode('utf-8')).hexdigest()


def load_cache(cache_path: Path) -> dict | None:
    """Load predictions from cache file if exists and valid."""
    if not cache_path.exists():
        return None
    
    try:
        with open(cache_path, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        
        # Validate cache structure
        if not isinstance(cache, dict):
            return None
        if 'cache_version' not in cache or 'models' not in cache:
            return None
        
        return cache
    except Exception as e:
        print(f"  ⚠ Error loading cache: {e}", flush=True)
        return None


def save_cache(cache_path: Path, predictions: dict, ground_truth_hash: str, update_existing: bool = False):
    """Save model predictions to cache file.
    
    Args:
        cache_path: Path to cache file
        predictions: Dictionary of model predictions (can be partial - just one model)
        ground_truth_hash: Hash of ground truth data
        update_existing: If True, merge with existing cache instead of overwriting
    """
    if update_existing and cache_path.exists():
        # Load existing cache and merge
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                existing_cache = json.load(f)
            # Merge predictions
            if "models" not in existing_cache:
                existing_cache["models"] = {}
            existing_cache["models"].update(predictions)
            cache = existing_cache
            cache["ground_truth_hash"] = ground_truth_hash
            cache["updated_at"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        except Exception as e:
            print(f"  ⚠ Warning: Could not load existing cache for merge: {e}", flush=True)
            # Fall back to creating new cache
            cache = {
                "cache_version": "1.0",
                "created_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "ground_truth_hash": ground_truth_hash,
                "models": predictions
            }
    else:
        # Create new cache
        cache = {
            "cache_version": "1.0",
            "created_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "ground_truth_hash": ground_truth_hash,
            "models": predictions
        }
    
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Cache saved to {cache_path}", flush=True)


def save_model_metrics(model_name: str, predictions: list[list[str]], 
                      precisions: list[float], recalls: list[float], 
                      f1s: list[float], errors: int, total_samples: int):
    """Save metrics for a single model to a separate JSON file."""
    metrics = {
        "model_name": model_name,
        "evaluated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "total_samples": total_samples,
        "successful_samples": total_samples - errors,
        "errors": errors,
        "error_rate": errors / total_samples * 100 if total_samples > 0 else 0.0,
        "metrics": {
            "precision_macro": float(np.mean(precisions)),
            "recall_macro": float(np.mean(recalls)),
            "f1_macro": float(np.mean(f1s)),
        },
        "per_sample_metrics": {
            "precisions": [float(p) for p in precisions],
            "recalls": [float(r) for r in recalls],
            "f1s": [float(f) for f in f1s],
        }
    }
    
    output_file = Path(f"result/{model_name}_metrics.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Saved {model_name} metrics to {output_file}", flush=True)


def _parse_json_response(text: str) -> dict[str, Any]:
    """Parse JSON from model response, handling markdown code blocks and reasoning tags."""
    text = text.strip()
    
    # Remove reasoning tags
    text = re.sub(r'`<think>`.*?`</think>`', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<reasoning>.*?</reasoning>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
    
    # Handle case where response starts with {```json or similar patterns
    # Remove leading { before markdown code blocks
    text = re.sub(r'^\{?\s*```(?:json)?\s*\n?', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n?\s*```\s*\}?\s*$', '', text, flags=re.MULTILINE)
    
    # Remove markdown code blocks if still present (standard format)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
        text = text.strip()
    
    # Remove any remaining markdown code block markers
    text = re.sub(r'```json\s*\n?', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\n?\s*```', '', text)
    
    # Try to find JSON object - look for the LAST { } pair (most likely the final answer)
    json_objects = []
    brace_count = 0
    start_pos = -1
    
    for i, char in enumerate(text):
        if char == '{':
            if brace_count == 0:
                start_pos = i
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0 and start_pos >= 0:
                json_objects.append((start_pos, i + 1))
                start_pos = -1
    
    if json_objects:
        # Use the last JSON object found (most likely the final answer)
        start, end = json_objects[-1]
        text = text[start:end]
    else:
        # Fallback: try simple pattern
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            text = json_match.group(0)
    
    # Clean up any remaining text
    text = text.strip()
    
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        # Try to extract JSON more aggressively
        first_brace = text.find('{')
        if first_brace >= 0:
            brace_count = 0
            end_pos = -1
            for i, char in enumerate(text[first_brace:], start=first_brace):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_pos = i + 1
                        break
            
            if end_pos > first_brace:
                try:
                    return json.loads(text[first_brace:end_pos])
                except json.JSONDecodeError:
                    pass
        
        raise ValueError(
            f"Failed to parse JSON: {e}\n"
            f"Response text (first 500 chars): {text[:500]}\n"
            f"Response text (last 200 chars): {text[-200:] if len(text) > 200 else text}"
        )


def init_llama_model(device: str | None = None, token: str | None = None):
    """Initialize Llama-3.2-1B-Instruct from HuggingFace.
    
    Args:
        device: Device to run on ('cuda' or 'cpu')
        token: HuggingFace token for accessing gated models. If None, tries to get from HF_API_KEY env var.
    """
    model_id = "meta-llama/Llama-3.2-1B-Instruct"
    print(f"  Loading {model_id}...", flush=True)
    
    # Get token from parameter or environment
    hf_token = token or os.getenv("HF_API_KEY") or os.getenv("HUGGINGFACE_TOKEN")
    if hf_token:
        print(f"  Using HuggingFace token for gated model access...", flush=True)
        try:
            hf_login(token=hf_token, add_to_git_credential=False)
        except Exception as e:
            print(f"  ⚠ Warning: Could not login with token: {e}", flush=True)
    else:
        print(f"  ⚠ Warning: No HuggingFace token found. Model may require authentication.", flush=True)
        print(f"    Set HF_API_KEY or HUGGINGFACE_TOKEN environment variable.", flush=True)
    
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None,
        token=hf_token,
    )
    
    if device == "cpu":
        model = model.to(device)
    
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto" if device == "cuda" else None,
    )
    
    print(f"  ✓ {model_id} loaded on {device}", flush=True)
    return pipe, tokenizer


def init_qwen_model(device: str | None = None, token: str | None = None):
    """Initialize Qwen model from HuggingFace.
    
    
    
    Args:
        device: Device to run on ('cuda' or 'cpu')
        token: HuggingFace token (optional, for private models)
    """
    # Try different Qwen model names
    model_candidates = [
        "Qwen/Qwen2.5-1.5B-Instruct",  # Original attempt
    ]
    
    hf_token = token or os.getenv("HF_API_KEY") or os.getenv("HUGGINGFACE_TOKEN")
    
    model_id = None
    last_error = None
    
    for candidate in model_candidates:
        try:
            print(f"  Trying {candidate}...", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(candidate, token=hf_token)
            model_id = candidate
            print(f"  ✓ Found model: {candidate}", flush=True)
            break
        except Exception as e:
            last_error = e
            print(f"    ✗ {candidate} not found: {type(e).__name__}", flush=True)
            continue
    
    if model_id is None:
        raise OSError(
            f"Could not find any Qwen model. Tried: {', '.join(model_candidates)}. "
            f"Last error: {last_error}"
        )
    
    print(f"  Loading {model_id}...", flush=True)
    
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None,
        token=hf_token,
    )
    
    if device == "cpu":
        model = model.to(device)
    
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto" if device == "cuda" else None,
    )
    
    print(f"  ✓ {model_id} loaded on {device}", flush=True)
    return pipe, tokenizer


def init_gemma_model(device: str | None = None):
    """Initialize Gemma 3 1B from HuggingFace."""
    model_id = "google/gemma-3-1b-it"
    print(f"  Loading {model_id}...", flush=True)
    
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None,
    )
    
    if device == "cpu":
        model = model.to(device)
    
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto" if device == "cuda" else None,
    )
    
    print(f"  ✓ {model_id} loaded on {device}", flush=True)
    return pipe, tokenizer


def extract_with_llama(description: str, pipe, tokenizer) -> dict:
    """Extract ingredients using Llama model."""
    prompt = TEXT_PROMPT.format(description=description)
    
    # Format for Llama chat template
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # Suppress pad_token_id warning by setting it explicitly
    pad_token_id = getattr(tokenizer, 'pad_token_id', None) or getattr(tokenizer, 'eos_token_id', None)
    
    outputs = pipe(
        formatted_prompt,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=pad_token_id,  # Explicitly set to suppress warning
        return_full_text=False,
    )
    
    response_text = outputs[0]["generated_text"]
    result = _parse_json_response(response_text)
    
    return {
        "dish_name": result.get("dish_name", "Unknown Dish") or "Unknown Dish",
        "ingredients": result.get("ingredients", []),
        "cuisine": result.get("cuisine"),
        "confidence": result.get("confidence", "medium"),
        "raw_response": response_text,
    }


def extract_with_qwen(description: str, pipe, tokenizer) -> dict:
    """Extract ingredients using Qwen model."""
    prompt = TEXT_PROMPT.format(description=description)
    
    # Format for Qwen chat template with system message to prevent reasoning
    messages = [
        {
            "role": "system",
            "content": "You must NOT include reasoning or thinking. Output ONLY the final JSON."
        },
        {"role": "user", "content": prompt}
    ]
    
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # Suppress pad_token_id warning by setting it explicitly
    pad_token_id = getattr(tokenizer, 'pad_token_id', None) or getattr(tokenizer, 'eos_token_id', None)
    
    outputs = pipe(
        formatted_prompt,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.3,  # Lower temperature for more deterministic JSON output
        top_p=0.9,
        pad_token_id=pad_token_id,  # Explicitly set to suppress warning
        return_full_text=False,
    )
    
    response_text = outputs[0]["generated_text"]
    
    # Debug: log if response contains reasoning tags
    if "`<think>`" in response_text or "<reasoning>" in response_text or "<think>" in response_text:
        # Response contains reasoning, will be handled by _parse_json_response
        pass
    
    try:
        result = _parse_json_response(response_text)
    except ValueError as e:
        # Log first part of response for debugging (but not full response to avoid spam)
        error_msg = str(e)
        if len(response_text) > 1000:
            print(f"      [DEBUG] Response length: {len(response_text)} chars", flush=True)
            print(f"      [DEBUG] Response preview (first 300): {response_text[:300]}", flush=True)
        raise ValueError(error_msg)
    
    return {
        "dish_name": result.get("dish_name", "Unknown Dish") or "Unknown Dish",
        "ingredients": result.get("ingredients", []),
        "cuisine": result.get("cuisine"),
        "confidence": result.get("confidence", "medium"),
        "raw_response": response_text,
    }


def extract_with_gemma(description: str, pipe, tokenizer) -> dict:
    """Extract ingredients using Gemma model."""
    prompt = TEXT_PROMPT.format(description=description)
    
    # Format for Gemma chat template
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "{"}
    ]
    
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    
    outputs = pipe(
        formatted_prompt,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
        return_full_text=False,
    )
    
    response_text = outputs[0]["generated_text"]
    # Prepend the "{" that we added in the prompt
    response_text = "{" + response_text
    result = _parse_json_response(response_text)
    
    return {
        "dish_name": result.get("dish_name", "Unknown Dish") or "Unknown Dish",
        "ingredients": result.get("ingredients", []),
        "cuisine": result.get("cuisine"),
        "confidence": result.get("confidence", "medium"),
        "raw_response": response_text,
    }


def evaluate_models(refresh_cache: bool = False, models_to_evaluate: list[str] | None = None):
    """Evaluate models for ingredient extraction.
    
    Args:
        refresh_cache: If True, force refresh cache and re-run all models
        models_to_evaluate: List of model names to evaluate. If None, evaluates all models.
    """
    if models_to_evaluate is None:
        models_to_evaluate = ["llama", "qwen", "gemma"]
    
    # Validate model names
    valid_models = {"llama", "qwen", "gemma"}
    models_to_evaluate = [m for m in models_to_evaluate if m in valid_models]
    
    if not models_to_evaluate:
        print("⚠ No valid models to evaluate. Exiting.", flush=True)
        return
    
    print(f"📋 Models to evaluate: {', '.join(models_to_evaluate)}", flush=True)
    
    print("="*80, flush=True)
    print(f"Multi-Model Ingredient Extraction Evaluation - Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("="*80, flush=True)
    
    # Load test data
    print("\n[Step 1/7] Loading ground truth data...", flush=True)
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
    print(f"\n[Step 2/7] Preparing test data...", flush=True)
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
        
        if i % 20 == 0:
            print(f"  ✓ Processed {i}/{len(recipes)} recipes...", flush=True)
    
    print(f"✓ Prepared {len(ground_truths)} valid test samples (skipped {skipped})", flush=True)
    if dish_names:
        print(f"  Sample: '{dish_names[0]}' with {len(ground_truths[0])} ingredients", flush=True)
    
    # Compute ground truth hash
    gt_hash = compute_ground_truth_hash(descriptions, ground_truths)
    print(f"  Ground truth hash: {gt_hash[:16]}...", flush=True)
    
    # Check cache
    cache_path = Path("result/models_extraction_cache.json")
    cache = None
    cache_valid = False
    if not refresh_cache:
        print(f"\n[Step 3/7] Checking cache...", flush=True)
        cache = load_cache(cache_path)
        if cache:
            cache_gt_hash = cache.get("ground_truth_hash", "")
            if cache_gt_hash == gt_hash:
                # Check if all models are in cache
                cache_models = cache.get("models", {})
                required_models = ["llama", "qwen", "gemma"]
                all_models_cached = all(
                    model_name in cache_models 
                    and "predictions" in cache_models[model_name]
                    and len(cache_models[model_name]["predictions"]) == len(descriptions)
                    for model_name in required_models
                )
                
                if all_models_cached:
                    print(f"✓ Cache found and valid (created: {cache.get('created_at', 'unknown')})", flush=True)
                    print(f"  All models cached - loading predictions from cache (skipping model loading)...", flush=True)
                    cache_valid = True
                else:
                    missing_models = [m for m in required_models if m not in cache_models or len(cache_models.get(m, {}).get("predictions", [])) != len(descriptions)]
                    print(f"⚠ Cache found but missing/incomplete models: {missing_models}", flush=True)
                    print(f"  Will load models and extract for missing models", flush=True)
            else:
                print(f"⚠ Cache found but ground truth hash mismatch - will refresh", flush=True)
        else:
            print(f"  No cache found - will load models and extract", flush=True)
    else:
        print(f"\n[Step 3/7] Refresh cache flag set - will load models and extract", flush=True)
    
    # Initialize models (load if cache not valid or refresh requested)
    llama_pipe = None
    llama_tokenizer = None
    qwen_pipe = None
    qwen_tokenizer = None
    gemma_pipe = None
    gemma_tokenizer = None
    
    if not cache_valid:
        print(f"\n[Step 4/7] Initializing models from HuggingFace (this may take a while)...", flush=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Using device: {device}", flush=True)
        
        # Check which models need to be loaded
        models_to_load = []
        if cache:
            cache_models = cache.get("models", {})
            for model_name in models_to_evaluate:
                if model_name not in cache_models or len(cache_models.get(model_name, {}).get("predictions", [])) != len(descriptions):
                    models_to_load.append(model_name)
        else:
            models_to_load = models_to_evaluate.copy()
        
        if models_to_load:
            print(f"  Models to load: {', '.join(models_to_load)}", flush=True)
        else:
            print(f"  All models already in cache", flush=True)
        
        # Get HuggingFace token for gated models
        hf_token = os.getenv("HF_API_KEY") or os.getenv("HUGGINGFACE_TOKEN")
        if hf_token:
            print(f"  Using HuggingFace token from environment", flush=True)
        else:
            print(f"  ⚠ No HuggingFace token found. Some models may require authentication.", flush=True)
            print(f"    Set HF_API_KEY or HUGGINGFACE_TOKEN environment variable.", flush=True)
        
        if "llama" in models_to_load and "llama" in models_to_evaluate:
            try:
                print(f"  Loading Llama model...", flush=True)
                llama_pipe, llama_tokenizer = init_llama_model(device, token=hf_token)
                print(f"  ✓ Llama model loaded successfully", flush=True)
            except Exception as e:
                print(f"  ✗ Error loading Llama: {e}", flush=True, file=sys.stderr)
                print(f"    Note: Llama models are gated. You may need to:", flush=True)
                print(f"    1. Request access at https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct", flush=True)
                print(f"    2. Set HF_API_KEY environment variable with your HuggingFace token", flush=True)
                import traceback
                traceback.print_exc(file=sys.stderr)
        else:
            print(f"  ⏭ Skipping Llama (already in cache)", flush=True)
        
        if "qwen" in models_to_load and "qwen" in models_to_evaluate:
            try:
                print(f"  Loading Qwen model...", flush=True)
                qwen_pipe, qwen_tokenizer = init_qwen_model(device, token=hf_token)
                print(f"  ✓ Qwen model loaded successfully", flush=True)
            except Exception as e:
                print(f"  ✗ Error loading Qwen: {e}", flush=True, file=sys.stderr)
                import traceback
                traceback.print_exc(file=sys.stderr)
        else:
            print(f"  ⏭ Skipping Qwen (already in cache)", flush=True)
        
        if "gemma" in models_to_load and "gemma" in models_to_evaluate:
            try:
                print(f"  Loading Gemma model...", flush=True)
                gemma_pipe, gemma_tokenizer = init_gemma_model(device)
                print(f"  ✓ Gemma model loaded successfully", flush=True)
            except Exception as e:
                print(f"  ✗ Error loading Gemma: {e}", flush=True, file=sys.stderr)
                import traceback
                traceback.print_exc(file=sys.stderr)
        else:
            print(f"  ⏭ Skipping Gemma (already in cache)", flush=True)
    
    # Summary of loaded models
    print(f"\n  Model loading summary:", flush=True)
    print(f"    Llama: {'✓ Loaded' if llama_pipe is not None else '✗ Not loaded'}", flush=True)
    print(f"    Qwen: {'✓ Loaded' if qwen_pipe is not None else '✗ Not loaded'}", flush=True)
    print(f"    Gemma: {'✓ Loaded' if gemma_pipe is not None else '✗ Not loaded'}", flush=True)
    
    # Build ingredient vocabulary for baseline
    print(f"\n[Step 5/7] Building ingredient vocabulary...", flush=True)
    ingredient_vocab = set()
    for gt in ground_truths:
        for ing in gt:
            ingredient_vocab.add(normalize_ingredient(ing))
    
    print(f"✓ Total unique ingredients in ground truth: {len(ingredient_vocab)}", flush=True)
    
    # ========== Evaluate Baseline ==========
    print("\n" + "="*80, flush=True)
    print("[Step 6/7] Evaluating BASELINE: Keyword Matching", flush=True)
    print("="*80, flush=True)
    
    baseline_predictions = []
    baseline_precisions = []
    baseline_recalls = []
    baseline_f1s = []
    
    total_samples = len(descriptions)
    print(f"Processing {total_samples} samples...\n", flush=True)
    
    for i, (description, gt, dish_name) in enumerate(zip(descriptions, ground_truths, dish_names), 1):
        pred = baseline_keyword_matching(description, ingredient_vocab)
        baseline_predictions.append(pred)
        
        precision, recall, f1 = calculate_precision_recall_f1(pred, gt, fuzzy_match=True)
        baseline_precisions.append(precision)
        baseline_recalls.append(recall)
        baseline_f1s.append(f1)
        
        if i % 20 == 0 or i == 1:
            print(f"  [{i}/{total_samples}] {dish_name[:50]}... F1: {f1:.3f}", flush=True)
    
    print(f"\n✓ Baseline evaluation completed", flush=True)
    
    # ========== Evaluate Models ==========
    print("\n" + "="*80, flush=True)
    print("[Step 7/7] Evaluating Models", flush=True)
    print("="*80, flush=True)
    
    # Load or extract predictions for each model
    model_results = {}
    
    # Build list of models to evaluate
    models_config = []
    if "llama" in models_to_evaluate:
        models_config.append(("llama", extract_with_llama, llama_pipe, llama_tokenizer))
    if "qwen" in models_to_evaluate:
        models_config.append(("qwen", extract_with_qwen, qwen_pipe, qwen_tokenizer))
    if "gemma" in models_to_evaluate:
        models_config.append(("gemma", extract_with_gemma, gemma_pipe, gemma_tokenizer))
    
    for model_name, extract_func, pipe, tokenizer in models_config:
        print(f"\n--- Evaluating {model_name.upper()} ---", flush=True)
        
        predictions = []
        precisions = []
        recalls = []
        f1s = []
        errors = 0
        
        # Check if we have valid cache for this model
        use_cache = False
        if cache_valid and cache and model_name in cache.get("models", {}):
            cached_predictions = cache["models"][model_name].get("predictions", [])
            
            if len(cached_predictions) == len(descriptions):
                print(f"  Loading {model_name} predictions from cache...", flush=True)
                use_cache = True
                for i, cached_pred in enumerate(cached_predictions):
                    ingredients = cached_pred.get("ingredients", [])
                    ingredients = [normalize_ingredient(ing) for ing in ingredients]
                    predictions.append(ingredients)
                    
                    precision, recall, f1 = calculate_precision_recall_f1(
                        ingredients, ground_truths[i], fuzzy_match=True
                    )
                    precisions.append(precision)
                    recalls.append(recall)
                    f1s.append(f1)
                
                print(f"  ✓ Loaded {len(predictions)} predictions from cache", flush=True)
            else:
                print(f"  ⚠ Cache size mismatch for {model_name} - will extract fresh", flush=True)
        
        # Extract fresh if not using cache
        if not use_cache:
            if pipe is None or tokenizer is None:
                print(f"  ✗ Model not loaded - skipping {model_name}", flush=True)
                print(f"    pipe is None: {pipe is None}, tokenizer is None: {tokenizer is None}", flush=True)
                if cache_valid:
                    print(f"    Note: Cache is valid but model not in cache. This shouldn't happen.", flush=True)
                else:
                    print(f"    Note: Model loading may have failed. Check error messages above.", flush=True)
                model_results[model_name] = {
                    "predictions": [[]] * total_samples,
                    "precisions": [0.0] * total_samples,
                    "recalls": [0.0] * total_samples,
                    "f1s": [0.0] * total_samples,
                    "errors": total_samples,
                }
                continue
            
            print(f"  Extracting with {model_name} (this may take a while)...", flush=True)
            print(f"  ⚠ Estimated time: ~{total_samples * 2} seconds (~{total_samples * 2 / 60:.1f} minutes)\n", flush=True)
            
            cache_predictions = []
            start_time = datetime.now()
            
            for i, (description, gt, dish_name) in enumerate(zip(descriptions, ground_truths, dish_names), 1):
                sample_start_time = datetime.now()
                print(f"    [{i}/{total_samples}] Processing: {dish_name[:50]}...", flush=True)
                
                try:
                    result = extract_func(description, pipe, tokenizer)
                    ingredients = result.get("ingredients", [])
                    ingredients = [normalize_ingredient(ing) for ing in ingredients]
                    predictions.append(ingredients)
                    
                    precision, recall, f1 = calculate_precision_recall_f1(
                        ingredients, gt, fuzzy_match=True
                    )
                    precisions.append(precision)
                    recalls.append(recall)
                    f1s.append(f1)
                    
                    # Save to cache structure
                    cache_predictions.append({
                        "description": description,
                        "dish_name": result.get("dish_name", "Unknown Dish"),
                        "ingredients": ingredients,
                        "raw_response": result.get("raw_response", ""),
                        "parsed_successfully": True,
                    })
                    
                    # Calculate times
                    sample_elapsed = (datetime.now() - sample_start_time).total_seconds()
                    elapsed = (datetime.now() - start_time).total_seconds()
                    avg_time = elapsed / i
                    remaining = (total_samples - i) * avg_time
                    
                    # Display detailed progress
                    print(f"      ✓ Completed in {sample_elapsed:.1f}s | Pred: {len(ingredients)} ingredients | F1: {f1:.3f}", flush=True)
                    print(f"      Progress: {i}/{total_samples} ({i*100/total_samples:.1f}%) | Elapsed: {elapsed:.0f}s | Avg: {avg_time:.1f}s/sample | ETA: {remaining:.0f}s ({remaining/60:.1f}min)", flush=True)
                    
                except Exception as e:
                    errors += 1
                    sample_elapsed = (datetime.now() - sample_start_time).total_seconds()
                    print(f"      ✗ ERROR after {sample_elapsed:.1f}s: {e}", flush=True, file=sys.stderr)
                    predictions.append([])
                    precisions.append(0.0)
                    recalls.append(0.0)
                    f1s.append(0.0)
                    cache_predictions.append({
                        "description": description,
                        "dish_name": "Unknown Dish",
                        "ingredients": [],
                        "raw_response": "",
                        "parsed_successfully": False,
                        "error": str(e),
                    })
            
            # Save to cache immediately after this model completes
            if not cache:
                cache = {"models": {}}
            cache["models"][model_name] = {
                "model_name": model_name,  # Thêm tên model
                "evaluated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),  # Thêm timestamp
                "total_samples": total_samples,
                "successful_samples": total_samples - errors,
                "errors": errors,
                "predictions": cache_predictions
            }
            
            # Save cache immediately for this model (incremental save)
            print(f"\n  Saving {model_name} results to cache...", flush=True)
            save_cache(cache_path, {model_name: cache["models"][model_name]}, gt_hash, update_existing=True)
            
            # Save metrics immediately after this model completes
            save_model_metrics(
                model_name=model_name,
                predictions=predictions,
                precisions=precisions,
                recalls=recalls,
                f1s=f1s,
                errors=errors,
                total_samples=total_samples
            )
            
            elapsed_time = (datetime.now() - start_time).total_seconds()
            print(f"\n  ✓ {model_name} evaluation completed!", flush=True)
            print(f"    Total samples: {total_samples} | Success: {total_samples - errors} | Errors: {errors}", flush=True)
            print(f"    Total time: {elapsed_time:.1f}s ({elapsed_time/60:.1f} minutes)", flush=True)
            print(f"    Average time per sample: {elapsed_time/total_samples:.2f}s", flush=True)
            if errors > 0:
                print(f"    Error rate: {errors/total_samples*100:.1f}%", flush=True)
        
        model_results[model_name] = {
            "predictions": predictions,
            "precisions": precisions,
            "recalls": recalls,
            "f1s": f1s,
            "errors": errors,
        }
    
    # Note: Cache is already saved incrementally after each model completes
    # This section is kept for backward compatibility but should not be needed
    # since we save after each model now
    
    # ========== Results Summary ==========
    print("\n" + "="*80, flush=True)
    print("RESULTS SUMMARY", flush=True)
    print("="*80, flush=True)
    
    baseline_prec = np.mean(baseline_precisions)
    baseline_rec = np.mean(baseline_recalls)
    baseline_f1 = np.mean(baseline_f1s)
    
    print(f"\nBaseline (Keyword Matching):", flush=True)
    print(f"  Precision (macro): {baseline_prec:.4f}", flush=True)
    print(f"  Recall (macro): {baseline_rec:.4f}", flush=True)
    print(f"  F1-score (macro): {baseline_f1:.4f}", flush=True)
    
    for model_name in models_to_evaluate:
        if model_name in model_results:
            results = model_results[model_name]
            prec = np.mean(results["precisions"])
            rec = np.mean(results["recalls"])
            f1 = np.mean(results["f1s"])
            errors = results["errors"]
            
            print(f"\n{model_name.upper()}:", flush=True)
            print(f"  Precision (macro): {prec:.4f}", flush=True)
            print(f"  Recall (macro): {rec:.4f}", flush=True)
            print(f"  F1-score (macro): {f1:.4f}", flush=True)
            if errors > 0:
                print(f"  Errors: {errors}", flush=True)
    
    # ========== Comparison Table ==========
    print("\n" + "="*80, flush=True)
    print("COMPARISON TABLE", flush=True)
    print("="*80, flush=True)
    
    # Build header dynamically based on models to evaluate
    header_parts = ['Metric', 'Baseline']
    for model_name in models_to_evaluate:
        header_parts.append(model_name.capitalize())
    header_format = " ".join([f"{{:<15}}" for _ in header_parts])
    print(header_format.format(*header_parts), flush=True)
    print("-" * (15 * len(header_parts) + len(header_parts) - 1), flush=True)
    
    print(f"{'Precision (macro)':<30} {baseline_prec:<15.4f} ", end="", flush=True)
    for model_name in models_to_evaluate:
        if model_name in model_results:
            prec = np.mean(model_results[model_name]["precisions"])
            print(f"{prec:<15.4f} ", end="", flush=True)
        else:
            print(f"{'N/A':<15} ", end="", flush=True)
    print(flush=True)
    
    print(f"{'Recall (macro)':<30} {baseline_rec:<15.4f} ", end="", flush=True)
    for model_name in models_to_evaluate:
        if model_name in model_results:
            rec = np.mean(model_results[model_name]["recalls"])
            print(f"{rec:<15.4f} ", end="", flush=True)
        else:
            print(f"{'N/A':<15} ", end="", flush=True)
    print(flush=True)
    
    print(f"{'F1-score (macro)':<30} {baseline_f1:<15.4f} ", end="", flush=True)
    for model_name in models_to_evaluate:
        if model_name in model_results:
            f1 = np.mean(model_results[model_name]["f1s"])
            print(f"{f1:<15.4f} ", end="", flush=True)
        else:
            print(f"{'N/A':<15} ", end="", flush=True)
    print(flush=True)
    print("=" * (15 * len(header_parts) + len(header_parts) - 1), flush=True)
    
    # Save results to JSON
    print(f"\n[Final Step] Saving results...", flush=True)
    output_file = Path("result/llama_qwen_gemma_results.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Load existing results if file exists
    existing_results: dict[str, Any] = {}
    if output_file.exists():
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                existing_results = json.load(f)
            print(f"  Loaded existing results from {output_file}", flush=True)
        except Exception as e:
            print(f"  ⚠ Warning: Could not load existing results: {e}", flush=True)
            existing_results = {}
    
    # Ensure evaluation_summary exists
    if "evaluation_summary" not in existing_results:
        existing_results["evaluation_summary"] = {}
    
    results_summary = existing_results["evaluation_summary"]
    
    # Update metadata
    results_summary["total_samples"] = len(ground_truths)
    results_summary["evaluation_date"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    results_summary["ground_truth_hash"] = gt_hash
    
    # Update baseline only if not present or when evaluating all models
    if "baseline" not in results_summary or set(models_to_evaluate) == {"llama", "qwen", "gemma"}:
        results_summary["baseline"] = {
            "precision_macro": float(baseline_prec),
            "recall_macro": float(baseline_rec),
            "f1_macro": float(baseline_f1),
        }
    
    # Update only the models that were evaluated in this run
    for model_name in models_to_evaluate:
        if model_name in model_results:
            results_summary[model_name] = {
                "precision_macro": float(np.mean(model_results[model_name]["precisions"])),
                "recall_macro": float(np.mean(model_results[model_name]["recalls"])),
                "f1_macro": float(np.mean(model_results[model_name]["f1s"])),
                "errors": model_results[model_name]["errors"],
            }
            print(f"  Updated {model_name} results", flush=True)
    
    # Save merged results back to file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(existing_results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Saved results to {output_file}", flush=True)
    
    print("\n" + "="*80, flush=True)
    print(f"Evaluation completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("="*80, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Model Ingredient Extraction Evaluation")
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Force refresh cache and re-run all models"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["llama", "qwen", "gemma"],
        help="Evaluate only a specific model (llama, qwen, or gemma). If not specified, all models will be evaluated."
    )
    args = parser.parse_args()
    
    models_to_evaluate = [args.model] if args.model else ["llama", "qwen", "gemma"]
    evaluate_models(refresh_cache=args.refresh_cache, models_to_evaluate=models_to_evaluate)
