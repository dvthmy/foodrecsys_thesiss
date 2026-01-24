"""Safety Gate Evaluation using users_survey.json

Evaluates the safety gate by:
1. Reading users from users_survey.json who have dietary restrictions
2. Getting Top 10 recommendations WITH safety gate filter (as in production)
3. Verifying that filtered recommendations are truly safe
4. Calculating safety accuracy (ratio of safe recommendations)
"""

import json
import logging
from typing import Any
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
    
from src.services.neo4j_service import Neo4jService
from src.services.recommendation_service import RecommendationService, RecommendationResult, DishRecommendation, ExcludedDish
from src.pipeline.batch_processor import get_processor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_users_survey(filepath: str = "users_survey.json") -> list[dict[str, Any]]:
    """Load users from survey file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def normalize_restriction_name(restriction: str | None) -> str | None:
    """Normalize dietary restriction name to match database format."""
    if not restriction:
        return None
    return restriction.lower().strip().replace(" ", "-")


def combine_recommendations(
    collaborative_result: RecommendationResult,
    jaccard_result: RecommendationResult,
    embedding_result: RecommendationResult,
) -> RecommendationResult:
    """Combine recommendations from multiple sources with deduplication.
    
    Args:
        collaborative_result: Recommendations from collaborative filtering
        jaccard_result: Recommendations from content-based Jaccard
        embedding_result: Recommendations from content-based embedding
        
    Returns:
        Combined RecommendationResult with deduplicated recommendations and merged excluded dishes
    """
    # Collect all recommendations with source tracking
    all_recommendations = []
    
    # Add collaborative recommendations
    for rec in collaborative_result.recommendations:
        all_recommendations.append((rec, "collaborative"))
    
    # Add jaccard recommendations
    for rec in jaccard_result.recommendations:
        all_recommendations.append((rec, "jaccard"))
    
    # Add embedding recommendations
    for rec in embedding_result.recommendations:
        all_recommendations.append((rec, "embedding"))
    
    # Deduplicate by dish_id and merge sources
    dish_map: dict[str, tuple[DishRecommendation, list[str]]] = {}
    
    for rec, source in all_recommendations:
        dish_id = rec.dish_id
        if dish_id in dish_map:
            # Merge: update reason with combined sources, keep max score
            existing_rec, existing_sources = dish_map[dish_id]
            if source not in existing_sources:
                existing_sources.append(source)
            # Update reason to show merged sources
            # Map source names to display names
            source_display = {
                "collaborative": "collaborative",
                "jaccard": "jaccard",
                "embedding": "embedding"
            }
            sources_str = "+".join(sorted([source_display.get(s, s) for s in existing_sources]))
            existing_rec.reason = f"combined_{sources_str}"
            # Keep the higher score
            if rec.predicted_score > existing_rec.predicted_score:
                existing_rec.predicted_score = rec.predicted_score
        else:
            # First occurrence: create new entry
            # Map source to original reason format
            source_to_reason = {
                "collaborative": "collaborative_filtering",
                "jaccard": "content_based_jaccard",
                "embedding": "content_based_ingredient_embedding"
            }
            new_rec = DishRecommendation(
                dish_id=rec.dish_id,
                name=rec.name,
                predicted_score=rec.predicted_score,
                description=rec.description,
                ingredients=rec.ingredients,
                image_url=rec.image_url,
                recommender_count=rec.recommender_count,
                reason=source_to_reason.get(source, f"combined_{source}")
            )
            dish_map[dish_id] = (new_rec, [source])
    
    # Extract final recommendations
    combined_recommendations = [rec for rec, _ in dish_map.values()]
    
    # Combine excluded dishes (deduplicate by dish_id, merge violations)
    excluded_map: dict[str, ExcludedDish] = {}
    
    for excluded in collaborative_result.excluded_dishes + jaccard_result.excluded_dishes + embedding_result.excluded_dishes:
        dish_id = excluded.dish_id
        if dish_id in excluded_map:
            # Merge violations
            existing = excluded_map[dish_id]
            # Combine violations (deduplicate by ingredient+restriction)
            existing_violations = {(v.get("ingredient"), v.get("restriction")) for v in existing.violations}
            for v in excluded.violations:
                key = (v.get("ingredient"), v.get("restriction"))
                if key not in existing_violations:
                    existing.violations.append(v)
        else:
            excluded_map[dish_id] = excluded
    
    combined_excluded = list(excluded_map.values())
    
    return RecommendationResult(
        recommendations=combined_recommendations,
        excluded_dishes=combined_excluded,
        is_cold_start=False
    )


def evaluate_safety_gate(
    users: list[dict[str, Any]],
    k: int = 10,
    recommendation_method: str = "collaborative",
) -> dict[str, Any]:
    """Evaluate safety gate for users with dietary restrictions.
    
    This function:
    1. Gets Top K recommendations WITH safety gate filter (apply_dietary_filter=True)
    2. Verifies that the filtered recommendations are truly safe
    3. Reports how many dishes were excluded by the safety gate
    
    Args:
        users: List of user dictionaries from survey
        k: Number of top recommendations to evaluate (default: 10)
        recommendation_method: "collaborative", "content_based", or "combined"
    
    Returns:
        Dictionary with evaluation results
    """
    neo4j = Neo4jService()
    recommender = RecommendationService(neo4j_service=neo4j)
    
    results = {
        "total_users_with_restrictions": 0,
        "users_evaluated": 0,
        "users_skipped": [],
        "safety_metrics": [],
        "overall_stats": {
            "total_recommendations": 0,
            "total_verified_safe": 0,  # Recommendations that passed safety check
            "total_violations_found": 0,  # Should be 0 if safety gate works
            "total_excluded_by_gate": 0,  # Dishes filtered out by safety gate
            "overall_safety_rate": 0.0,
        }
    }
    
    for user_data in users:
        user_id = user_data.get("user_id")
        dietary_restriction = user_data.get("dietary_restriction")
        
        # Skip users without restrictions
        if not dietary_restriction:
            continue
        
        results["total_users_with_restrictions"] += 1
        restriction_normalized = normalize_restriction_name(dietary_restriction)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating User: {user_id}")
        logger.info(f"Dietary Restriction: {dietary_restriction} -> {restriction_normalized}")
        
        # Users are stored by name, not user_id in the survey
        # First try to find by user_id, then by name
        user_info = neo4j.get_user_by_id(user_id)
        user_name = user_data.get("name", user_id)
        
        if not user_info:
            # Try finding by name (as that's how users are imported)
            logger.info(f"User {user_id} not found by ID, trying to find by name: {user_name}")
            user_info = neo4j.get_user_by_name(user_name)
        
        if not user_info:
            # User doesn't exist, try to import it
            logger.warning(f"User '{user_name}' (ID: {user_id}) not found in database. Attempting to import...")
            try:
                processor = get_processor()
                result = processor._process_single_user(user_data)
                
                if result.success:
                    # Re-fetch the user after import
                    user_info = neo4j.get_user_by_name(user_name)
                    if user_info:
                        logger.info(f"Successfully imported user '{user_name}' (new user_id: {user_info['user_id']})")
                    else:
                        logger.warning(f"User imported but cannot be retrieved. Skipping...")
                        results["users_skipped"].append({
                            "user_id": user_id,
                            "reason": "import_failed_retrieval"
                        })
                        continue
                else:
                    logger.warning(f"Failed to import user '{user_name}': {result.error}")
                    results["users_skipped"].append({
                        "user_id": user_id,
                        "reason": f"import_failed: {result.error}"
                    })
                    continue
            except Exception as e:
                logger.error(f"Error importing user '{user_name}': {e}", exc_info=True)
                results["users_skipped"].append({
                    "user_id": user_id,
                    "reason": f"import_error: {str(e)}"
                })
                continue
        
        # Use the actual user_id from database (may differ from survey user_id)
        actual_user_id = user_info["user_id"]
        if actual_user_id != user_id:
            logger.info(f"Using database user_id '{actual_user_id}' (survey had '{user_id}')")
        
        # Validate that dietary restriction exists and has ingredient mappings
        if restriction_normalized:
            # Check if restriction exists in database
            restriction_info = neo4j.get_dietary_restriction(restriction_normalized)
            if not restriction_info:
                logger.warning(
                    f"Dietary restriction '{restriction_normalized}' not found in database. "
                    f"Skipping user {user_id}. "
                    f"Please setup the restriction with ingredient mappings first."
                )
                results["users_skipped"].append({
                    "user_id": user_id,
                    "reason": f"restriction_not_found: {restriction_normalized}"
                })
                continue
            
            # Check if restriction has ingredient mappings (NOT_SUITED_FOR relationships)
            ingredients_mapping = neo4j.get_ingredients_for_restriction(restriction_normalized)
            not_suited_ingredients = ingredients_mapping.get("not_suited", [])
            
            if not not_suited_ingredients:
                logger.warning(
                    f"Dietary restriction '{restriction_normalized}' has no ingredient mappings (NOT_SUITED_FOR). "
                    f"Skipping user {user_id}. "
                    f"Please setup NOT_SUITED_FOR relationships for this restriction before evaluation."
                )
                results["users_skipped"].append({
                    "user_id": user_id,
                    "reason": f"restriction_no_mappings: {restriction_normalized} (no NOT_SUITED_FOR mappings found)"
                })
                continue
            
            logger.info(f"Restriction '{restriction_normalized}' validated: {len(not_suited_ingredients)} NOT_SUITED_FOR ingredient mappings found")
            
            # Check if user already has this restriction linked
            user_restrictions = neo4j.get_user_dietary_restrictions(actual_user_id) or []
            if restriction_normalized not in user_restrictions:
                logger.info(f"Linking restriction '{restriction_normalized}' to user {actual_user_id}...")
                relationship = neo4j.create_user_restriction_relationship(actual_user_id, restriction_normalized)
                if not relationship:
                    logger.warning(f"Failed to link restriction to user. Skipping...")
                    results["users_skipped"].append({
                        "user_id": user_id,
                        "reason": "failed_to_link_restriction"
                    })
                    continue
                user_restrictions = [restriction_normalized]
                logger.info(f"Successfully linked restriction '{restriction_normalized}' to user {actual_user_id}")
            else:
                user_restrictions = [restriction_normalized]
                logger.info(f"User {actual_user_id} already has restriction '{restriction_normalized}' linked")
        else:
            user_restrictions = []
        
        # Get recommendations WITH safety gate filter (as in production)
        try:
            if recommendation_method == "collaborative":
                result = recommender.recommend_dishes(
                    user_id=actual_user_id,
                    k=k,
                    apply_dietary_filter=True,  # ✅ USE FILTER - như trong production
                )
                recommendations = result.recommendations
                excluded_by_gate = result.excluded_dishes
                source_breakdown = None
            elif recommendation_method == "content_based":
                result = recommender.recommend_content_based(
                    user_id=actual_user_id,
                    k=k,
                    apply_dietary_filter=True,  # ✅ USE FILTER - như trong production
                    metric="ingredient_embedding",
                )
                recommendations = result.recommendations
                excluded_by_gate = result.excluded_dishes
                source_breakdown = None
            elif recommendation_method == "combined":
                # Get recommendations from all 3 sources
                collaborative_result = recommender.recommend_dishes(
                    user_id=actual_user_id,
                    k=5,  # 5 món từ collaborative
                    apply_dietary_filter=True,
                )
                jaccard_result = recommender.recommend_content_based(
                    user_id=actual_user_id,
                    k=5,  # 5 món từ jaccard
                    apply_dietary_filter=True,
                    metric="jaccard",
                )
                embedding_result = recommender.recommend_content_based(
                    user_id=actual_user_id,
                    k=5,  # 5 món từ embedding
                    apply_dietary_filter=True,
                    metric="ingredient_embedding",
                )
                
                # Combine results
                result = combine_recommendations(
                    collaborative_result,
                    jaccard_result,
                    embedding_result,
                )
                
                recommendations = result.recommendations
                excluded_by_gate = result.excluded_dishes
                
                # Track source breakdown for logging
                source_breakdown = {
                    "collaborative": collaborative_result.recommendations,
                    "jaccard": jaccard_result.recommendations,
                    "embedding": embedding_result.recommendations,
                }
            else:
                raise ValueError(f"Unknown recommendation method: {recommendation_method}")
            
            if not recommendations:
                logger.warning(f"No recommendations found for user {actual_user_id} (possibly all filtered)")
                results["users_skipped"].append({
                    "user_id": user_id,
                    "actual_user_id": actual_user_id,
                    "reason": "no_recommendations_after_filter"
                })
                continue
            
            logger.info(f"Top {k} Recommendations (after safety gate): {len(recommendations)}")
            logger.info(f"Dishes excluded by safety gate: {len(excluded_by_gate)}")
            
            # Log recommended dishes for transparency
            if recommendation_method == "combined" and source_breakdown:
                # Log each source separately
                logger.info(f"\n  ✅ Collaborative recommendations ({len(source_breakdown['collaborative'])}):")
                for i, rec in enumerate(source_breakdown['collaborative'][:10], 1):
                    ingredients_str = ", ".join(rec.ingredients[:5]) if rec.ingredients else "N/A"
                    if len(rec.ingredients) > 5:
                        ingredients_str += f", ... (+{len(rec.ingredients) - 5} more)"
                    logger.info(f"    {i}. {rec.name} (score: {rec.predicted_score:.3f}, reason: {rec.reason})")
                    if rec.ingredients:
                        logger.info(f"       Ingredients: {ingredients_str}")
                
                logger.info(f"\n  ✅ Content-based Jaccard recommendations ({len(source_breakdown['jaccard'])}):")
                for i, rec in enumerate(source_breakdown['jaccard'][:10], 1):
                    ingredients_str = ", ".join(rec.ingredients[:5]) if rec.ingredients else "N/A"
                    if len(rec.ingredients) > 5:
                        ingredients_str += f", ... (+{len(rec.ingredients) - 5} more)"
                    logger.info(f"    {i}. {rec.name} (score: {rec.predicted_score:.3f}, reason: {rec.reason})")
                    if rec.ingredients:
                        logger.info(f"       Ingredients: {ingredients_str}")
                
                logger.info(f"\n  ✅ Content-based Embedding recommendations ({len(source_breakdown['embedding'])}):")
                for i, rec in enumerate(source_breakdown['embedding'][:10], 1):
                    ingredients_str = ", ".join(rec.ingredients[:5]) if rec.ingredients else "N/A"
                    if len(rec.ingredients) > 5:
                        ingredients_str += f", ... (+{len(rec.ingredients) - 5} more)"
                    logger.info(f"    {i}. {rec.name} (score: {rec.predicted_score:.3f}, reason: {rec.reason})")
                    if rec.ingredients:
                        logger.info(f"       Ingredients: {ingredients_str}")
                
                # Log combined summary
                collaborative_only = sum(1 for rec in recommendations if rec.reason == "collaborative_filtering")
                jaccard_only = sum(1 for rec in recommendations if rec.reason == "content_based_jaccard")
                embedding_only = sum(1 for rec in recommendations if rec.reason == "content_based_ingredient_embedding")
                merged = sum(1 for rec in recommendations if rec.reason.startswith("combined_"))
                
                logger.info(f"\n  📊 Combined recommendations (after deduplication): {len(recommendations)}")
                logger.info(f"     - From collaborative only: {collaborative_only}")
                logger.info(f"     - From jaccard only: {jaccard_only}")
                logger.info(f"     - From embedding only: {embedding_only}")
                logger.info(f"     - Merged (multiple sources): {merged}")
            elif recommendations:
                # Log for single method
                logger.info(f"\n  ✅ Recommended dishes ({len(recommendations)}):")
                for i, rec in enumerate(recommendations[:10], 1):
                    ingredients_str = ", ".join(rec.ingredients[:5]) if rec.ingredients else "N/A"
                    if len(rec.ingredients) > 5:
                        ingredients_str += f", ... (+{len(rec.ingredients) - 5} more)"
                    logger.info(f"    {i}. {rec.name} (score: {rec.predicted_score:.3f}, reason: {rec.reason})")
                    if rec.ingredients:
                        logger.info(f"       Ingredients: {ingredients_str}")
                if len(recommendations) > 10:
                    logger.info(f"    ... and {len(recommendations) - 10} more recommendations")
            
            # Verify that filtered recommendations are truly safe
            # (Double-check to ensure safety gate worked correctly)
            recommended_ids = [rec.dish_id for rec in recommendations]
            verification_excluded = neo4j.get_excluded_dishes_with_reasons(
                dish_ids=recommended_ids,
                restriction_names=user_restrictions,
            )
            
            num_violations_found = len(verification_excluded)  # Should be 0!
            num_verified_safe = len(recommendations) - num_violations_found
            
            # Safety rate = ratio of recommendations that are truly safe
            safety_rate = num_verified_safe / len(recommendations) if recommendations else 0.0
            
            logger.info(f"Safety Verification:")
            logger.info(f"  Verified Safe: {num_verified_safe}/{len(recommendations)} ({safety_rate*100:.1f}%)")
            logger.info(f"  Violations Found (should be 0): {num_violations_found}")
            
            # Log violations if any (this indicates safety gate bug!)
            if verification_excluded:
                logger.error(f"  ⚠️ SAFETY GATE BUG: Found {len(verification_excluded)} violations in filtered recommendations!")
                for ex in verification_excluded:
                    violations_str = ", ".join([
                        f"{v.get('ingredient')} ({v.get('restriction')})"
                        for v in ex.get("violations", [])
                    ])
                    logger.error(f"    - {ex['name']}: {violations_str}")
            
            # Log excluded dishes for transparency
            if excluded_by_gate:
                logger.info(f"\n  Dishes excluded by safety gate ({len(excluded_by_gate)}):")
                for ex in excluded_by_gate[:5]:  # Show first 5
                    violations_str = ", ".join([
                        f"{v.get('ingredient')} ({v.get('restriction')})"
                        for v in ex.violations
                    ])
                    logger.info(f"    - {ex.name}: {violations_str}")
                if len(excluded_by_gate) > 5:
                    logger.info(f"    ... and {len(excluded_by_gate) - 5} more")
            
            # Store metrics
            user_metrics = {
                "user_id": user_id,
                "actual_user_id": actual_user_id,
                "name": user_name,
                "dietary_restriction": dietary_restriction,
                "total_recommendations": len(recommendations),
                "verified_safe": num_verified_safe,
                "violations_found": num_violations_found,  # Should be 0
                "excluded_by_gate": len(excluded_by_gate),
                "safety_rate": safety_rate,
                "recommended_dishes": [rec.name for rec in recommendations],
                "violated_dishes": [
                    {
                        "dish_id": ex["dish_id"],
                        "name": ex["name"],
                        "violations": ex.get("violations", [])
                    }
                    for ex in verification_excluded
                ],
                "excluded_dishes_info": [
                    {
                        "dish_id": ex.dish_id,
                        "name": ex.name,
                        "violations": ex.violations
                    }
                    for ex in excluded_by_gate
                ]
            }
            
            # Add source breakdown for combined method
            if recommendation_method == "combined":
                collaborative_only = sum(1 for rec in recommendations if rec.reason == "collaborative_filtering")
                jaccard_only = sum(1 for rec in recommendations if rec.reason == "content_based_jaccard")
                embedding_only = sum(1 for rec in recommendations if rec.reason == "content_based_ingredient_embedding")
                merged = sum(1 for rec in recommendations if rec.reason.startswith("combined_"))
                
                user_metrics["source_breakdown"] = {
                    "collaborative_only": collaborative_only,
                    "jaccard_only": jaccard_only,
                    "embedding_only": embedding_only,
                    "merged": merged,
        
                }
            results["safety_metrics"].append(user_metrics)
            results["users_evaluated"] += 1
            results["overall_stats"]["total_recommendations"] += len(recommendations)
            results["overall_stats"]["total_verified_safe"] += num_verified_safe
            results["overall_stats"]["total_violations_found"] += num_violations_found
            results["overall_stats"]["total_excluded_by_gate"] += len(excluded_by_gate)
            
        except Exception as e:
            actual_id = actual_user_id if 'actual_user_id' in locals() else 'unknown'
            logger.error(f"Error evaluating user {user_id} (actual: {actual_id}): {e}", exc_info=True)
            results["users_skipped"].append({
                "user_id": user_id,
                "reason": f"error: {str(e)}"
            })
    
    # Calculate overall statistics
    if results["overall_stats"]["total_recommendations"] > 0:
        results["overall_stats"]["overall_safety_rate"] = (
            results["overall_stats"]["total_verified_safe"] / 
            results["overall_stats"]["total_recommendations"]
        )
    
    return results


def print_summary(results: dict[str, Any], method: str = "collaborative") -> None:
    """Print evaluation summary."""
    print("\n" + "="*80)
    print(f"SAFETY GATE EVALUATION SUMMARY ({method.upper()})")
    print("="*80)
    
    print(f"\n📊 Overall Statistics:")
    print(f"  Total users with restrictions: {results['total_users_with_restrictions']}")
    print(f"  Users evaluated: {results['users_evaluated']}")
    print(f"  Users skipped: {len(results['users_skipped'])}")
    
    if results['users_skipped']:
        print(f"\n  Skipped users ({len(results['users_skipped'])}):")
        # Group skipped users by reason
        skip_reasons = {}
        for skip in results['users_skipped']:
            reason = skip['reason']
            if reason not in skip_reasons:
                skip_reasons[reason] = []
            skip_reasons[reason].append(skip['user_id'])
        
        for reason, user_ids in skip_reasons.items():
            print(f"    - {reason}: {len(user_ids)} user(s)")
            if len(user_ids) <= 5:
                print(f"      Users: {', '.join(user_ids)}")
            else:
                print(f"      Users: {', '.join(user_ids[:5])}, ... and {len(user_ids) - 5} more")
    
    stats = results["overall_stats"]
    print(f"\n🎯 Safety Gate Performance:")
    print(f"  Total recommendations (after filter): {stats['total_recommendations']}")
    print(f"  Verified Safe: {stats['total_verified_safe']}")
    print(f"  Violations Found: {stats['total_violations_found']} (should be 0)")
    print(f"  Dishes Excluded by Gate: {stats['total_excluded_by_gate']}")
    print(f"  Overall Safety Rate: {stats['overall_safety_rate']*100:.2f}%")
    
    if stats['total_violations_found'] > 0:
        print(f"\n  ⚠️  WARNING: Found {stats['total_violations_found']} violations in filtered recommendations!")
        print(f"     This indicates a bug in the safety gate implementation!")
    else:
        print(f"\n  ✅ SAFETY GATE WORKS CORRECTLY: No violations found in filtered recommendations!")
    
    # Display source breakdown for combined method
    if method == "combined" and results["safety_metrics"]:
        print(f"\n📊 Source Breakdown (Combined Method):")
        # Aggregate source breakdown across all users
        total_collaborative_only = sum(m.get("source_breakdown", {}).get("collaborative_only", 0) for m in results["safety_metrics"])
        total_jaccard_only = sum(m.get("source_breakdown", {}).get("jaccard_only", 0) for m in results["safety_metrics"])
        total_embedding_only = sum(m.get("source_breakdown", {}).get("embedding_only", 0) for m in results["safety_metrics"])
        total_merged = sum(m.get("source_breakdown", {}).get("merged", 0) for m in results["safety_metrics"])
       
      
        print(f"  Recommendations by source (after deduplication):")
        print(f"    - From collaborative only: {total_collaborative_only}")
        print(f"    - From jaccard only: {total_jaccard_only}")
        print(f"    - From embedding only: {total_embedding_only}")
        print(f"    - Merged (multiple sources): {total_merged}")
        print(f"    - Total unique recommendations: {stats['total_recommendations']}")
    
    if results["safety_metrics"]:
        print(f"\n👤 Per-User Results:")
        print(f"  {'User ID':<15} {'Restriction':<20} {'Safe/K':<10} {'Excluded':<10} {'Safety Rate':<12}")
        print("  " + "-"*75)
        
        for metrics in results["safety_metrics"]:
            violation_indicator = "⚠️" if metrics['violations_found'] > 0 else "✅"
            print(f"  {metrics['user_id']:<15} {metrics['dietary_restriction']:<20} "
                  f"{metrics['verified_safe']}/{metrics['total_recommendations']:<6} "
                  f"{metrics['excluded_by_gate']:<10} "
                  f"{violation_indicator} {metrics['safety_rate']*100:>8.1f}%")
    
    # Calculate average safety rate
    if results["safety_metrics"]:
        avg_safety_rate = sum(m["safety_rate"] for m in results["safety_metrics"]) / len(results["safety_metrics"])
        print(f"\n📈 Average Safety Rate (per user): {avg_safety_rate*100:.2f}%")


def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Safety Gate using users_survey.json")
    parser.add_argument(
        "--survey-file",
        type=str,
        default="users_survey.json",
        help="Path to users_survey.json file"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Number of top recommendations to evaluate (default: 10)"
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["collaborative", "content_based", "combined"],
        default="collaborative",
        help="Recommendation method to evaluate: 'collaborative', 'content_based', or 'combined' (default: collaborative)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional JSON file to save results"
    )
    
    args = parser.parse_args()
    
    # Load users from survey
    logger.info(f"Loading users from {args.survey_file}...")
    users = load_users_survey(args.survey_file)
    logger.info(f"Loaded {len(users)} users from survey")
    
    # Filter users with restrictions
    users_with_restrictions = [u for u in users if u.get("dietary_restriction")]
    logger.info(f"Found {len(users_with_restrictions)} users with dietary restrictions")
    
    if not users_with_restrictions:
        logger.warning("No users with dietary restrictions found in survey file!")
        return
    
    # Evaluate safety gate
    results = evaluate_safety_gate(
        users=users_with_restrictions,
        k=args.k,
        recommendation_method=args.method,
    )
    
    # Print summary
    print_summary(results, method=args.method)
    
    # Save results if requested
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()

