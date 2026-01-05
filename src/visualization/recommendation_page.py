"""Streamlit page for dish recommendations.

Displays recommendations using both Collaborative Filtering and Content-Based Filtering.
"""

import streamlit as st
import pandas as pd
import requests
from typing import Any


@st.cache_data(ttl=300)
def api_get_dietary_restrictions(api_base_url: str) -> list[dict]:
    """Fetch available dietary restrictions (allergies/diets)."""
    try:
        resp = requests.get(f"{api_base_url.rstrip('/')}/dietary-restrictions", timeout=20)
        resp.raise_for_status()
        return resp.json().get("restrictions", [])
    except Exception as e:
        st.error(f"Failed to fetch dietary restrictions: {e}")
        return []


def api_get_users(api_base_url: str) -> list[dict]:
    """Fetch all users."""
    try:
        resp = requests.get(f"{api_base_url.rstrip('/')}/users", params={"limit": 1000}, timeout=10)
        resp.raise_for_status()
        return resp.json().get("users", [])
    except Exception as e:
        st.error(f"Failed to fetch users: {e}")
        return []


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


def api_get_excluded_dishes(api_base_url: str, user_id: str) -> dict:
    """Fetch dishes excluded by user's dietary restrictions."""
    try:
        resp = requests.get(
            f"{api_base_url.rstrip('/')}/users/{user_id}/excluded-dishes",
            params={"limit": 3},
            timeout=20
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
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

def render_recommendation_card(dish: dict, method: str):
    """Render a single recommendation card."""
    with st.container(border=True):
        st.subheader(dish["name"])
        
        col1, col2 = st.columns([1, 2])
        with col1:
            score_label = "Predicted Rating" if "collaborative" in method else "Score"
            st.metric(score_label, f"{dish['predicted_score']:.2f}")
            
            if "collaborative" in method:
                st.caption(f"Based on {dish['recommender_count']} similar users")
        
        with col2:
            if dish.get("description"):
                st.write(dish["description"])
            
            if dish.get("ingredients"):
                st.caption(f"**Ingredients:** {', '.join(dish['ingredients'][:5])}...")

def render_recommendations_page(api_base_url: str = "https://api.foodrecys.captechvn.com/api/v1") -> None:
    """Render the recommendation page."""
    st.title("🍽️ Dish Recommendations")
    
    tab1, tab2 = st.tabs(["User Recommendations", "Image Search"])
    
    with tab1:
        # User Selection
        users = api_get_users(api_base_url)
        restrictions = api_get_dietary_restrictions(api_base_url)
        restriction_options = ["No dietary filter"] + [r["name"] for r in restrictions] if restrictions else ["No dietary filter"]
        if not users:
            st.warning("No users found. Please create users in the User Profile page first.")
        
        if users:
            # Row 1: dietary filter + user
            col_diet, col_user = st.columns([1.5, 2])
            with col_diet:
                selected_restriction = st.selectbox(
                    "Dietary Mode",
                    options=restriction_options,
                    help="Choose allergy/diet filter (informational; applies when backend supports it).",
                )
                diet_filter = None if selected_restriction == "No dietary filter" else selected_restriction
                # Apply dietary filter to users list
                if diet_filter:
                    filtered_users = [
                        u for u in users
                        if diet_filter in (u.get("dietary_restrictions") or [])
                    ]
                else:
                    filtered_users = users

            with col_user:
                
                if filtered_users:
                    # Build user options with short ID
                    all_user_options = {f"{u['name']} ({u['user_id'][:8]}...)": u['user_id'] for u in filtered_users}
                    
                    # Pre-populate from session state if available
                    default_index = 0
                    session_user_id = st.session_state.get("selected_user_id")
                    if session_user_id and session_user_id in all_user_options.values():
                        # Find the label that corresponds to this user_id
                        for label, uid in all_user_options.items():
                            if uid == session_user_id:
                                user_options_list = [""] + list(all_user_options.keys())
                                default_index = user_options_list.index(label)
                                break
                    
                    # Single searchable selectbox
                    selected_user_label = st.selectbox(
                        "Select User",
                        options=[""] + list(all_user_options.keys()),  # Empty first option
                        index=default_index,
                        placeholder="Type to search user...",
                        key=f"user_select_{diet_filter or 'all'}",
                    )
                    
                    # Handle empty selection
                    if not selected_user_label:
                        selected_user_label = None
                else:
                    st.warning("No users match this dietary mode.")
                    selected_user_label = None
            
            
            if selected_user_label:
                selected_user_id = all_user_options[selected_user_label]
                
                # Save to session state for cross-page access
                st.session_state["selected_user_id"] = selected_user_id
                
                st.divider()
                
                # Auto-fetch all 3 recommendation types
                with st.spinner("Loading all recommendations..."):
                    # Fetch all recommendations in parallel (Streamlit runs sequentially but we organize them together)
                    cf_rec_data = api_get_recommendations(api_base_url, selected_user_id, "collaborative", "pearson")
                    cb_jaccard_data = api_get_recommendations(api_base_url, selected_user_id, "content_based", "jaccard")
                    cb_embedding_data = api_get_recommendations(api_base_url, selected_user_id, "content_based", "ingredient_embedding")
                    sim_data = api_get_similar_users(api_base_url, selected_user_id)
                    excluded_data = api_get_excluded_dishes(api_base_url, selected_user_id)
                
                # Section 1: Collaborative Filtering
                st.header(" Collaborative Filtering - Based on Similar Users")
                st.caption("Recommends dishes liked by users with similar taste preferences.")
                if diet_filter:
                    st.caption(f"Dietary filter: {diet_filter} (if available in backend)")
                
                if cf_rec_data:
                    method_used = cf_rec_data.get("method", "")
                    if "popular_fallback" in method_used:
                        st.info("ℹ️ Showing popular dishes (not enough similar users found)")
                    
                    cf_recs = cf_rec_data.get("recommendations", [])
                    if not cf_recs:
                        st.info("No recommendations found.")
                    else:
                        for dish in cf_recs:
                            render_recommendation_card(dish, "collaborative")
                        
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
                
                # Section 2: Content-Based - Jaccard
                st.header(" Content-Based - Ingredient Match")
                st.caption("Finds dishes that share the most common ingredients with your favorites.")
                if diet_filter:
                    st.caption(f"Dietary filter: {diet_filter} (if available in backend)")
                
                if cb_jaccard_data:
                    jaccard_recs = cb_jaccard_data.get("recommendations", [])
                    if not jaccard_recs:
                        st.info("No recommendations found. Try rating more dishes.")
                    else:
                        for dish in jaccard_recs:
                            render_recommendation_card(dish, "content_based")
                
                st.divider()
                
                # Section 3: Content-Based - Ingredient Embedding
                st.header("Content-Based - Semantic Match")
                st.caption("Discovers dishes with ingredients that have similar flavors and culinary properties using semantic analysis.")
                if diet_filter:
                    st.caption(f"Dietary filter: {diet_filter} (if available in backend)")
                
                if cb_embedding_data:
                    embedding_recs = cb_embedding_data.get("recommendations", [])
                    if not embedding_recs:
                        st.info("No recommendations found. Try rating more dishes.")
                    else:
                        for dish in embedding_recs:
                            render_recommendation_card(dish, "content_based")
                
                st.divider()
                
                # Show excluded dishes for users with dietary restrictions
                if excluded_data and excluded_data.get("excluded_dishes"):
                    restrictions = excluded_data.get("restrictions", [])
                    excluded = excluded_data.get("excluded_dishes", [])
                    with st.expander(f"🚫 Dishes Excluded by Dietary Restrictions ({len(excluded)})"):
                        st.caption(f"Your restrictions: **{', '.join(restrictions)}**")
                        st.markdown("These dishes were filtered out because they contain unsuitable ingredients:")
                        for dish in excluded:
                            violations = dish.get("violations", [])
                            bad_ings = [v.get("ingredient", "unknown") for v in violations]
                            st.markdown(f"- **{dish['name']}** — contains: _{', '.join(bad_ings)}_")
    with tab2:
        st.header("📷 Search by Image")
        st.caption("Upload a food image to find similar dishes and their ingredients.")
        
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
                    
                    for result in data["results"]:
                        with st.container(border=True):
                            col1, col2 = st.columns([1, 3])
                            with col1:
                                st.metric("Similarity", f"{result['score']:.2f}")
                                    
                            with col2:
                                st.subheader(result["name"])
                                if result.get("description"):
                                    st.write(result["description"])
                                
                                if result.get("ingredients"):
                                    st.markdown("**Ingredients:**")
                                    st.write(", ".join(result["ingredients"]))
                else:
                    st.info("No similar dishes found.")
