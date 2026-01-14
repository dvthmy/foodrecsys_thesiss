"""
Script để tạo ground truth từ recipes_test.json

Ground Truth: Parse từ ingredients field (KHÔNG dùng Gemma để tránh bias)
Input: 100 món đầu tiên từ recipes_test.json
Output: ground_truth.json với field ground_truth_ingredients
"""

import json
import re
import sys
from pathlib import Path
from typing import Any

# Fix encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def normalize_ingredient(ingredient: str) -> str:
    """Normalize ingredient name.
    
    Args:
        ingredient: Raw ingredient name
        
    Returns:
        Normalized ingredient name
    """
    if not ingredient:
        return ""
    
    # Lowercase
    ing = ingredient.lower().strip()
    
    # Remove quantities at start: "2-3 tbsp" -> ""
    ing = re.sub(r'^\d+[-\s]*\d*\s*(?:tbsp|tsp|cup|cups|oz|g|kg|lb|lbs|ml|fl oz|c|tablespoon|teaspoon|ounce|gram|kilogram|pound|liter|milliliter)\s*', '', ing, flags=re.IGNORECASE)
    
    # Remove leading numbers: "2 cups" -> "cups"
    ing = re.sub(r'^\d+\s*', '', ing)
    
    # Remove parenthetical notes
    ing = re.sub(r'\([^)]*\)', '', ing)
    
    # Remove special characters except hyphen and space
    ing = re.sub(r'[^\w\s-]', '', ing)
    
    # Normalize whitespace
    ing = re.sub(r'\s+', ' ', ing).strip()
    
    # Remove trailing hyphens or dashes
    ing = ing.rstrip('-').strip()
    
    return ing


def parse_ingredients_field(ingredients_str: str) -> list[str]:
    """Parse ground truth từ ingredients field.
    
    Ground truth phải đến từ nguồn độc lập với Gemma để đảm bảo evaluation công bằng.
    
    Args:
        ingredients_str: Ingredients string từ JSON (có sections [Section])
        
    Returns:
        List of normalized ingredient names
    """
    if not ingredients_str:
        return []
    
    # Remove section markers: [Filling], [Batter], [Assembly], [Chicken], etc.
    text = re.sub(r'\[.*?\]', '', ingredients_str)
    
    # Split by pipes | (between sections) or keep as is
    sections = text.split('|') if '|' in text else [text]
    
    ingredients = []
    for section in sections:
        # Split by commas
        items = [item.strip() for item in section.split(',') if item.strip()]
        
        for item in items:
            # Remove quantities: "200 g rice flour" -> "rice flour"
            # Pattern: numbers + units + ingredient name
            cleaned = re.sub(
                r'^\d+[½¼¾]?\s*(?:cup|cups|tbsp|tsp|oz|g|kg|lb|lbs|ml|fl oz|c|tablespoon|teaspoon|ounce|gram|kilogram|pound|liter|milliliter|\.\d+|\d+\/\d+)\s*',
                '', 
                item, 
                flags=re.IGNORECASE
            )
            
            # Remove remaining leading numbers: "2 cups" -> "cups"
            cleaned = re.sub(r'^\d+\s*', '', cleaned)
            
            # Remove optional markers and common words
            cleaned = re.sub(r'\b(optional|optional:|for|with|to|and|or|if|enough|that|the|a|an|as|in)\b', '', cleaned, flags=re.IGNORECASE)
            
            # Handle parenthetical notes
            if '(' in cleaned and ')' in cleaned:
                # Extract alternatives: "onion or shallot" -> ["onion", "shallot"]
                paren_match = re.search(r'\(([^)]+)\)', cleaned)
                main_text = re.sub(r'\([^)]*\)', '', cleaned).strip()
                
                if main_text:
                    normalized = normalize_ingredient(main_text)
                    if normalized and len(normalized) > 2:
                        ingredients.append(normalized)
                
                # Also add content in parentheses if it's an alternative
                if paren_match:
                    alt_text = paren_match.group(1)
                    # Check if it's "or X" pattern
                    if alt_text.startswith('or '):
                        alt_text = alt_text[3:]
                    # Remove "or" prefix
                    alt_text = re.sub(r'^or\s+', '', alt_text, flags=re.IGNORECASE).strip()
                    if alt_text:
                        normalized = normalize_ingredient(alt_text)
                        if normalized and len(normalized) > 2:
                            ingredients.append(normalized)
                continue
            else:
                # Remove trailing parentheticals
                cleaned = re.sub(r'\([^)]*\)', '', cleaned).strip()
            
            # Handle "or" alternatives: "shallots or 1 large onion" -> ["shallots", "onion"]
            if ' or ' in cleaned.lower():
                parts = re.split(r'\s+or\s+', cleaned, flags=re.IGNORECASE)
                for part in parts:
                    normalized = normalize_ingredient(part)
                    if normalized and len(normalized) > 2:
                        ingredients.append(normalized)
                continue
            
            # Clean up
            cleaned = cleaned.strip().lower()
            cleaned = re.sub(r'[^\w\s-]', '', cleaned)  # Remove special chars except - and space
            cleaned = re.sub(r'\s+', ' ', cleaned).strip()  # Normalize spaces
            
            # Skip if too short or common words
            skip_words = ['optional', 'for', 'with', 'to', 'and', 'or', 'if', 'enough', 'that', 'the', 'a', 'an', 'as', 'in', 'is', 'are', 'was', 'were']
            if len(cleaned) > 2 and cleaned not in skip_words and not cleaned.isdigit():
                ingredients.append(cleaned)
    
    # Remove duplicates while preserving order
    seen = set()
    unique_ingredients = []
    for ing in ingredients:
        ing_normalized = normalize_ingredient(ing)
        if ing_normalized and ing_normalized not in seen and len(ing_normalized) > 2:
            seen.add(ing_normalized)
            unique_ingredients.append(ing_normalized)
    
    return unique_ingredients


def create_ground_truth(
    input_file: str = "evaluation/recipes_test.json",
    output_file: str = "evaluation/ground_truth.json",
    num_recipes: int = 100,
):
    """Tạo ground truth từ recipes_test.json.
    
    Args:
        input_file: Input file path
        output_file: Output file path
        num_recipes: Số lượng recipes để lấy (lấy đầu tiên)
    """
    # Load recipes
    input_path = Path(input_file)
    if not input_path.exists():
        print(f"Error: File {input_file} not found!")
        return
    
    with open(input_path, 'r', encoding='utf-8') as f:
        recipes = json.load(f)
    
    print(f"Loaded {len(recipes)} recipes from {input_file}")
    
    # Select first num_recipes
    selected_recipes = recipes[:num_recipes]
    print(f"Selected {len(selected_recipes)} recipes for ground truth generation")
    
    results = []
    skipped = 0
    
    for i, recipe in enumerate(selected_recipes):
        title = recipe.get('title', 'Unknown')
        description = recipe.get('description', '')
        description_expand = recipe.get('description_expand', '')
        ingredients_field = recipe.get('ingredients', '')
        image_file = recipe.get('image_file', '')
        image_url = recipe.get('image_url', '')
        
        # Use description_expand if available, otherwise description
        text_input = description_expand if description_expand else description
        
        if not ingredients_field:
            print(f"[{i+1}] Skipping '{title}': No ingredients field")
            skipped += 1
            continue
        
        if not text_input:
            print(f"[{i+1}] Skipping '{title}': No description or description_expand")
            skipped += 1
            continue
        
        # Parse ground truth từ ingredients field (KHÔNG dùng Gemma)
        gt_ingredients = parse_ingredients_field(ingredients_field)
        
        if not gt_ingredients:
            print(f"[{i+1}] Warning: '{title}' has no parsed ingredients after parsing")
            # Still add it but with empty list
            gt_ingredients = []
        
        print(f"[{i+1}/{len(selected_recipes)}] {title}: {len(gt_ingredients)} ingredients")
        if i < 5:  # Show first 5 examples
            print(f"    Sample: {gt_ingredients[:10]}")
        
        # Create output entry
        output_entry = {
            "title": title,
            "description": description,
            "description_expand": description_expand if description_expand else None,
            "image_file": image_file,
            "image_url": image_url,
            "ground_truth_ingredients": gt_ingredients,
            "extracted_from": "description_expand" if description_expand else "description",
            "original_ingredients_field": ingredients_field,  # Keep original for reference
        }
        results.append(output_entry)
    
    # Save to JSON
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Saved ground truth to {output_file}")
    print(f"  Total recipes: {len(results)}")
    print(f"  Skipped: {skipped}")
    
    # Statistics
    if results:
        total_ingredients = sum(len(r['ground_truth_ingredients']) for r in results)
        avg_ingredients = total_ingredients / len(results)
        max_ingredients = max((len(r['ground_truth_ingredients']) for r in results), default=0)
        min_ingredients = min((len(r['ground_truth_ingredients']) for r in results), default=0)
        
        print(f"\nStatistics:")
        print(f"  Average ingredients per recipe: {avg_ingredients:.1f}")
        print(f"  Min ingredients: {min_ingredients}")
        print(f"  Max ingredients: {max_ingredients}")
        
        # Count unique ingredients
        all_ingredients = set()
        for r in results:
            all_ingredients.update(r['ground_truth_ingredients'])
        print(f"  Total unique ingredients: {len(all_ingredients)}")
        
        # Show sample
        print(f"\nSample output (first recipe):")
        sample = results[0]
        print(f"  Title: {sample['title']}")
        print(f"  Ground Truth Ingredients ({len(sample['ground_truth_ingredients'])}): {sample['ground_truth_ingredients'][:15]}")
    
    return results


if __name__ == "__main__":
    create_ground_truth(
        input_file="evaluation/recipes_test.json",
        output_file="evaluation/ground_truth.json",
        num_recipes=100
    )

