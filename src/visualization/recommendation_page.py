"""Streamlit page for dish recommendations.

Displays recommendations using both Collaborative Filtering and Content-Based Filtering.
"""

import streamlit as st
import pandas as pd
import requests
from typing import Any
import base64
from pathlib import Path
from src.config import config


def api_get_recommendations(api_base_url: str, user_id: str, method: str, metric: str) -> dict:
    """Fetch recommendations for a user."""
    try:
        resp = requests.get(
            f"{api_base_url.rstrip('/')}/users/{user_id}/recommendations",
            params={"limit": 3, "method": method, "metric": metric},
            timeout=20
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Failed to fetch recommendations ({method}, {metric}): {e}")
        return {}

def api_get_similar_users(api_base_url: str, user_id: str) -> dict:
    """Fetch similar users."""
    try:
        resp = requests.get(
            f"{api_base_url.rstrip('/')}/users/{user_id}/similar",
            params={"limit": 5},
            timeout=20
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        # Don't show error for similar users as it might be empty/irrelevant for content-based
        return {}


def api_search_by_image(api_base_url: str, image_file: Any) -> dict:
    """Search for dishes by image."""
    try:
        files = {"image": (image_file.name, image_file, image_file.type)}
        resp = requests.post(
            f"{api_base_url.rstrip('/')}/dishes/search-by-image",
            files=files,
            params={"limit": 5, "threshold": 0.6},
            timeout=30
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Search failed: {e}")
        return {}

def build_image_url(api_base_url: str, image_url: str) -> str:
    """Build full image URL from relative path."""
    if not image_url:
        return ""
    if image_url.startswith(("http://", "https://")):
        return image_url
    # Convert api_base_url like http://localhost:8000/api/v1 to http://localhost:8000
    base = api_base_url.replace("/api/v1", "").rstrip("/")
    return f"{base}/{image_url}"


def load_image_as_base64(image_url: str) -> str | None:
    """Load image file and convert to base64 for embedding.
    
    Args:
        image_url: The image URL from database (e.g., "uploads/dishes/beef-pho_abc123.jpg")
        
    Returns:
        Base64 data URL string or None if file not found.
    """
    try:
        # Build absolute path using config's UPLOADS_DIR
        # image_url is like "uploads/dishes/xxx.jpg", we need to extract "dishes/xxx.jpg"
        relative_path = image_url.replace("uploads/", "")
        file_path = config.UPLOADS_DIR / relative_path
        
        if not file_path.exists():
            return None
        with open(file_path, "rb") as f:
            image_data = f.read()
            base64_data = base64.b64encode(image_data).decode("utf-8")
            # Determine MIME type from extension
            ext = file_path.suffix.lower()
            mime_types = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".webp": "image/webp",
                ".gif": "image/gif"
            }
            mime_type = mime_types.get(ext, "image/jpeg")
            return f"data:{mime_type};base64,{base64_data}"
    except Exception:
        return None


def render_recommendation_card(dish: dict, method: str, api_base_url: str = ""):
    """Render a single recommendation card."""
    score_label = "Predicted Rating" if "collaborative" in method else "Score"
    
    with st.container(border=True):
        # Show image if available
        image_url = dish.get("image_url")
        if image_url and image_url.startswith("uploads/"):
            # Load from file system using absolute path
            # (Streamlit can't load from localhost URLs)
            base64_data = load_image_as_base64(image_url)
            
            col_img, col_info = st.columns([1, 2])
            with col_img:
                if base64_data:
                    st.image(base64_data, width=200)
                else:
                    # Fallback: try URL
                    full_url = build_image_url(api_base_url, image_url)
                    try:
                        st.image(full_url, width=200)
                    except Exception:
                        st.caption("Image not available")
                # Score below image (smaller font)
                st.caption(f"**{score_label}:** {dish['predicted_score']:.2f}")
                if "collaborative" in method:
                    st.caption(f"Based on {dish['recommender_count']} similar users")
            
            with col_info:
                # Title in right column
                st.subheader(dish["name"])
                
                if dish.get("description"):
                    st.markdown(f"<p style='font-size: 1.1rem;'>{dish['description']}</p>", unsafe_allow_html=True)
                
                if dish.get("ingredients"):
                    ingredients_text = ', '.join(dish['ingredients'][:5]) + '...'
                    st.markdown(f"<p style='font-size: 1rem;'><strong>Ingredients:</strong> {ingredients_text}</p>", unsafe_allow_html=True)
        else:
            # No image - single column layout
            st.subheader(dish["name"])
            
            if dish.get("description"):
                st.markdown(f"<p style='font-size: 1.1rem;'>{dish['description']}</p>", unsafe_allow_html=True)
            
            if dish.get("ingredients"):
                ingredients_text = ', '.join(dish['ingredients'][:5]) + '...'
                st.markdown(f"<p style='font-size: 1rem;'><strong>Ingredients:</strong> {ingredients_text}</p>", unsafe_allow_html=True)
            
            # Score at bottom (smaller font)
            st.caption(f"**{score_label}:** {dish['predicted_score']:.2f}")
            if "collaborative" in method:
                st.caption(f"Based on {dish['recommender_count']} similar users")

def api_get_popular_dishes(api_base_url: str, limit: int = 10) -> list[dict]:
    """Fetch top rated dishes for no-user case."""
    try:
        resp = requests.get(
            f"{api_base_url.rstrip('/')}/users/anonymous/recommendations",
            params={"limit": limit, "method": "collaborative"},
            timeout=20
        )
        # This might fail, fall back to dishes endpoint
        if resp.status_code == 404:
            resp = requests.get(f"{api_base_url.rstrip('/')}/dishes/", params={"limit": limit}, timeout=20)
            resp.raise_for_status()
            return resp.json().get("dishes", [])
        resp.raise_for_status()
        return resp.json().get("recommendations", [])
    except Exception:
        return []


def api_check_dishes_excluded(api_base_url: str, user_id: str, dish_ids: list[str]) -> dict:
    """Check which dishes are excluded by user's dietary restrictions."""
    if not dish_ids:
        return {"excluded_dishes": [], "restrictions": []}
    try:
        dish_ids_param = ",".join(dish_ids)
        resp = requests.get(
            f"{api_base_url.rstrip('/')}/users/{user_id}/excluded-dishes",
            params={"dish_ids": dish_ids_param, "limit": 100},
            timeout=20
        )
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {"excluded_dishes": [], "restrictions": []}


def render_recommendations_page(api_base_url: str = "https://api.foodrecys.captechvn.com/api/v1") -> None:
    """Render the recommendation page."""
    st.title("🍽️ Dish Recommendations")
    
    tab1, tab2 = st.tabs(["User Recommendations", "Image Search"])
    
    with tab1:
        # Read user from session state (selected in User Profile page)
        selected_user_id = st.session_state.get("selected_user_id")
        selected_user_name = st.session_state.get("selected_user_name")
        dietary_restrictions = st.session_state.get("selected_dietary_restrictions", [])
        
        # Display user info header or prompt to select user
        if selected_user_id and selected_user_name:
            # User info header
            st.markdown(f"**👤 User:** {selected_user_name}")
            if dietary_restrictions:
                st.markdown(f"**🥗 Dietary Restrictions:** {', '.join(dietary_restrictions)}")
            else:
                st.markdown("**🥗 Dietary Restrictions:** None")
            
            st.divider()
            
            # Auto-fetch all 3 recommendation types
            with st.spinner("Loading all recommendations..."):
                cf_rec_data = api_get_recommendations(api_base_url, selected_user_id, "collaborative", "pearson")
                cb_jaccard_data = api_get_recommendations(api_base_url, selected_user_id, "content_based", "jaccard")
                cb_embedding_data = api_get_recommendations(api_base_url, selected_user_id, "content_based", "ingredient_embedding")
                sim_data = api_get_similar_users(api_base_url, selected_user_id)
            
            # Collect excluded dishes directly from API responses (already tracked by backend)
            all_excluded = []
            seen_excluded_ids = set()
            for rec_data in [cf_rec_data, cb_jaccard_data, cb_embedding_data]:
                if rec_data:
                    for ex in rec_data.get("excluded_dishes", []):
                        if ex["dish_id"] not in seen_excluded_ids:
                            all_excluded.append(ex)
                            seen_excluded_ids.add(ex["dish_id"])
            
            # Show excluded dishes section if any
            if all_excluded:
                with st.expander(f"🚫 Dishes Excluded by Dietary Restrictions ({len(all_excluded)})", expanded=True):
                    st.caption(f"Your restrictions: **{', '.join(dietary_restrictions)}**")
                    st.markdown("These recommended dishes were filtered out because they contain unsuitable ingredients:")
                    for dish in all_excluded:
                        violations = dish.get("violations", [])
                        bad_ings = [v.get("ingredient", "unknown") for v in violations]
                        st.markdown(f"- **{dish['name']}** — contains: _{', '.join(bad_ings)}_")
                st.divider()
            
            # Check if user is in cold start (popular_fallback method)
            is_cold_start = False
            if cf_rec_data:
                method_used = cf_rec_data.get("method", "")
                is_cold_start = "popular_fallback" in method_used or "popular_dish" in method_used
            
            if is_cold_start:
                # Cold start: Only show Top Rated Dishes
                st.header("⭐ Top Rated Dishes")
                st.caption("You haven't rated enough dishes yet. Here are the most popular dishes to get you started!")
                
                if cf_rec_data:
                    cf_recs = cf_rec_data.get("recommendations", [])
                    if not cf_recs:
                        st.info("No recommendations found.")
                    else:
                        for dish in cf_recs:
                            render_recommendation_card(dish, "collaborative", api_base_url)
            else:
                # Normal mode: Show all 3 recommendation types
                # Section 1: Collaborative Filtering
                st.header("Collaborative Filtering - Based on Similar Users")
                st.caption("Recommends dishes liked by users with similar taste preferences.")
                
                if cf_rec_data:
                    method_used = cf_rec_data.get("method", "")
                    if "popular_fallback" in method_used:
                        st.info("ℹ️ Showing popular dishes (not enough similar users found)")
                    
                    cf_recs = cf_rec_data.get("recommendations", [])
                    if not cf_recs:
                        st.info("No recommendations found.")
                    else:
                        for dish in cf_recs:
                            render_recommendation_card(dish, "collaborative", api_base_url)
                        
                        # Show similar users expander
                        if "collaborative_filtering" in method_used and sim_data and sim_data.get("similar_users"):
                            with st.expander("👥 Similar Users"):
                                sim_users = sim_data["similar_users"]
                                df = pd.DataFrame(sim_users)
                                st.dataframe(
                                    df[["name", "similarity", "shared_dishes"]],
                                    hide_index=True,
                                    use_container_width=True
                                )
                
                st.divider()
                
                # Section 2: Content-Based - Ingredient Embedding (Semantic Match)
                st.header("Content-Based - Semantic Match")
                st.caption("Discovers dishes with ingredients that have similar flavors and culinary properties using semantic analysis.")
                
                if cb_embedding_data:
                    embedding_recs = cb_embedding_data.get("recommendations", [])
                    if not embedding_recs:
                        st.info("No recommendations found. Try rating more dishes.")
                    else:
                        for dish in embedding_recs:
                            render_recommendation_card(dish, "content_based", api_base_url)
                
                st.divider()
                
                # Section 3: Content-Based - Jaccard (Ingredient Match)
                st.header("Content-Based - Ingredient Match")
                st.caption("Finds dishes that share the most common ingredients with your favorites.")
                
                if cb_jaccard_data:
                    jaccard_recs = cb_jaccard_data.get("recommendations", [])
                    if not jaccard_recs:
                        st.info("No recommendations found. Try rating more dishes.")
                    else:
                        for dish in jaccard_recs:
                            render_recommendation_card(dish, "content_based", api_base_url)
        
        else:
            # No user selected - show top rated dishes
            st.info("👤 No user selected. Please go to **User Profile** page to select a user.")
            st.caption("Showing top rated dishes below:")
            st.divider()
            
            st.header("⭐ Top Rated Dishes")
            popular = api_get_popular_dishes(api_base_url, limit=15)
            if popular:
                for dish in popular:
                    # Popular dishes might have different structure
                    if "predicted_score" not in dish:
                        dish["predicted_score"] = dish.get("avg_rating", 0)
                    if "recommender_count" not in dish:
                        dish["recommender_count"] = 0
                    render_recommendation_card(dish, "popular", api_base_url)
            else:
                st.info("No popular dishes found.")
    
    with tab2:
        st.header("📷 Search by Image")
        st.caption("Upload a food image to find similar dishes and their ingredients.")
        
        # Show user info if selected (for suitability check)
        selected_user_id = st.session_state.get("selected_user_id")
        selected_user_name = st.session_state.get("selected_user_name")
        dietary_restrictions = st.session_state.get("selected_dietary_restrictions", [])
        
        if selected_user_id and selected_user_name:
            st.markdown(f"**👤 User:** {selected_user_name}")
            if dietary_restrictions:
                st.markdown(f"**🥗 Dietary Restrictions:** {', '.join(dietary_restrictions)}")
                st.caption("_Results will show suitability based on your dietary restrictions_")
            st.divider()
        
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded Image", width=300)
            
            if st.button("Search Similar Dishes"):
                with st.spinner("Searching..."):
                    # Reset file pointer
                    uploaded_file.seek(0)
                    data = api_search_by_image(api_base_url, uploaded_file)
                    
                if data and data.get("results"):
                    st.success(f"Found {data['count']} similar dishes!")
                    
                    # Check suitability if user has dietary restrictions
                    excluded_map = {}  # dish_id -> violations
                    if selected_user_id and dietary_restrictions:
                        dish_ids = [r["dish_id"] for r in data["results"]]
                        excluded_data = api_check_dishes_excluded(api_base_url, selected_user_id, dish_ids)
                        for dish in excluded_data.get("excluded_dishes", []):
                            excluded_map[dish["dish_id"]] = dish.get("violations", [])
                    
                    for result in data["results"]:
                        dish_id = result.get("dish_id")
                        is_excluded = dish_id in excluded_map
                        violations = excluded_map.get(dish_id, [])
                        
                        with st.container(border=True):
                            # Check if dish has image
                            image_url = result.get("image_url")
                            has_image = image_url and image_url.startswith("uploads/")
                            
                            if has_image:
                                col_img, col_info = st.columns([1, 2])
                                with col_img:
                                    base64_data = load_image_as_base64(image_url)
                                    if base64_data:
                                        st.image(base64_data, width=150)
                                    else:
                                        st.caption("🖼️")
                                    # Score below image (smaller font)
                                    st.caption(f"**Similarity:** {result['score']:.2f}")
                                
                                with col_info:
                                    st.subheader(result["name"])
                                    if result.get("description"):
                                        st.markdown(f"<p style='font-size: 1.1rem;'>{result['description']}</p>", unsafe_allow_html=True)
                                    
                                    if result.get("ingredients"):
                                        ingredients_text = ", ".join(result["ingredients"])
                                        st.markdown(f"<p style='font-size: 1rem;'><strong>Ingredients:</strong> {ingredients_text}</p>", unsafe_allow_html=True)
                                    
                                    # Show "Not suitable" note below ingredients if excluded
                                    if is_excluded and violations:
                                        bad_ings = [v.get("ingredient", "unknown") for v in violations]
                                        st.markdown(f"<p style='color: #ff6b6b; font-size: 1rem; font-weight: 600; margin-top: 8px;'>⚠️ Not suitable — contains: {', '.join(bad_ings)}</p>", unsafe_allow_html=True)
                            else:
                                # No image - single column layout
                                st.subheader(result["name"])
                                if result.get("description"):
                                    st.markdown(f"<p style='font-size: 1.1rem;'>{result['description']}</p>", unsafe_allow_html=True)
                                
                                if result.get("ingredients"):
                                    ingredients_text = ", ".join(result["ingredients"])
                                    st.markdown(f"<p style='font-size: 1rem;'><strong>Ingredients:</strong> {ingredients_text}</p>", unsafe_allow_html=True)
                                
                                # Show "Not suitable" note below ingredients if excluded
                                if is_excluded and violations:
                                    bad_ings = [v.get("ingredient", "unknown") for v in violations]
                                    st.markdown(f"<p style='color: #ff6b6b; font-size: 1rem; font-weight: 600; margin-top: 8px;'>⚠️ Not suitable — contains: {', '.join(bad_ings)}</p>", unsafe_allow_html=True)
                                
                                # Score at bottom (smaller font)
                                st.caption(f"**Similarity:** {result['score']:.2f}")
                else:
                    st.info("No similar dishes found.")
