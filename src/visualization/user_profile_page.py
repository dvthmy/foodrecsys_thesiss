"""Streamlit page for user profile and rating history.

Displays user information and their rating history with edit/delete functionality.
"""

import streamlit as st
import requests
from typing import Any
from src.config import config


def api_get_user(api_base_url: str, user_id: str) -> dict | None:
    """Fetch user data with ratings."""
    try:
        resp = requests.get(f"{api_base_url.rstrip('/')}/users/{user_id}", timeout=20)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Failed to fetch user: {e}")
        return None


def api_get_users(api_base_url: str) -> list[dict]:
    """Fetch all users."""
    try:
        resp = requests.get(f"{api_base_url.rstrip('/')}/users", params={"limit": 1000}, timeout=10)
        resp.raise_for_status()
        return resp.json().get("users", [])
    except Exception as e:
        st.error(f"Failed to fetch users: {e}")
        return []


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


def api_create_user(
    api_base_url: str,
    name: str,
    age: int | None = None,
    gender: str | None = None,
    nationality: str | None = None,
    dietary_restrictions: list[str] | None = None,
) -> dict | None:
    """Create a new user."""
    try:
        resp = requests.post(
            f"{api_base_url.rstrip('/')}/users",
            json={
                "name": name,
                "age": age,
                "gender": gender,
                "nationality": nationality,
                "dietary_restrictions": dietary_restrictions or [],
            },
            timeout=20,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Failed to create user: {e}")
        return None


def api_update_rating(
    api_base_url: str,
    user_id: str,
    dish_name: str,
    score: int,
) -> dict | None:
    """Create or update a rating."""
    try:
        resp = requests.post(
            f"{api_base_url.rstrip('/')}/users/{user_id}/ratings",
            json={"dish_name": dish_name, "score": score},
            timeout=20,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Failed to update rating: {e}")
        return None


def api_delete_rating(api_base_url: str, user_id: str, dish_id: str) -> dict | None:
    """Delete a rating."""
    try:
        resp = requests.delete(
            f"{api_base_url.rstrip('/')}/users/{user_id}/ratings/{dish_id}",
            timeout=20,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Failed to delete rating: {e}")
        return None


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
    import base64
    from pathlib import Path
    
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


def render_rating_card(rating: dict, user_id: str, api_base_url: str, key_prefix: str):
    """Render a single rating card with edit/delete buttons."""
    dish_name = rating.get("dish_name", "Unknown")
    dish_id = rating.get("dish_id", "")
    score = rating.get("score", 0)
    image_url = rating.get("image_url")
    
    
    description = rating.get("description", "")
    
    with st.container(border=True):
        # Show image if available - only show if it's a proper uploads path
        if image_url and image_url.startswith("uploads/"):
            # Image on left (smaller), content on right (larger, closer to image)
            col_img, col_info, col_actions = st.columns([2, 5, 2])
            with col_img:
                # Load image directly from file system using absolute path
                base64_data = load_image_as_base64(image_url)
                if base64_data:
                    st.image(base64_data, width=200, caption="")
                else:
                    full_url = build_image_url(api_base_url, image_url)
                    try:
                        st.image(full_url, width=200, caption="")
                    except Exception:
                        st.caption("🖼️")
            
            with col_info:
                st.subheader(dish_name)
                # Display stars
                stars = "⭐" * score + "☆" * (5 - score)
                st.caption(f"{stars} ({score}/5)")
                # Show description if available
                if description:
                    st.caption(description[:150] + "..." if len(description) > 150 else description)
            
            with col_actions:
                # Edit button
                edit_key = f"{key_prefix}_edit_{dish_id}"
                if st.button("✏️ Edit", key=edit_key, use_container_width=True):
                    st.session_state[f"editing_{dish_id}"] = True
                # Delete button
                delete_key = f"{key_prefix}_delete_{dish_id}"
                if st.button("🗑️ Delete", key=delete_key, use_container_width=True):
                    st.session_state[f"deleting_{dish_id}"] = True
        else:
            # No image - use simpler layout
            col_info, col_actions = st.columns([6, 2])
            
            with col_info:
                st.subheader(dish_name)
                # Display stars
                stars = "⭐" * score + "☆" * (5 - score)
                st.caption(f"{stars} ({score}/5)")
                # Show description if available
                if description:
                    st.caption(description[:150] + "..." if len(description) > 150 else description)
            
            with col_actions:
                # Edit button
                edit_key = f"{key_prefix}_edit_{dish_id}"
                if st.button("✏️ Edit", key=edit_key, use_container_width=True):
                    st.session_state[f"editing_{dish_id}"] = True
                # Delete button
                delete_key = f"{key_prefix}_delete_{dish_id}"
                if st.button("🗑️ Delete", key=delete_key, use_container_width=True):
                    st.session_state[f"deleting_{dish_id}"] = True
        
        # Edit form (shown when edit button is clicked)
        if st.session_state.get(f"editing_{dish_id}", False):
            with st.form(key=f"edit_form_{dish_id}"):
                st.write("**Edit Rating**")
                new_score = st.selectbox(
                    "New Rating",
                    options=[1, 2, 3, 4, 5],
                    index=score - 1,
                    key=f"edit_score_{dish_id}",
                )
                col_submit, col_cancel = st.columns(2)
                with col_submit:
                    submit = st.form_submit_button("Save", type="primary")
                with col_cancel:
                    cancel = st.form_submit_button("Cancel")
                
                if submit:
                    result = api_update_rating(api_base_url, user_id, dish_name, new_score)
                    if result and result.get("success"):
                        st.success(result.get("message", "Rating updated!"))
                        st.session_state[f"editing_{dish_id}"] = False
                        st.rerun()
                    else:
                        st.error("Failed to update rating")
                
                if cancel:
                    st.session_state[f"editing_{dish_id}"] = False
                    st.rerun()
        
        # Delete confirmation (shown when delete button is clicked)
        if st.session_state.get(f"deleting_{dish_id}", False):
            st.warning(f"⚠️ Are you sure you want to delete your rating for '{dish_name}'?")
            col_confirm, col_cancel_del = st.columns(2)
            with col_confirm:
                if st.button("Yes, Delete", key=f"confirm_delete_{dish_id}", type="primary"):
                    result = api_delete_rating(api_base_url, user_id, dish_id)
                    if result and result.get("success"):
                        st.success(result.get("message", "Rating deleted!"))
                        st.session_state[f"deleting_{dish_id}"] = False
                        st.rerun()
                    else:
                        st.error("Failed to delete rating")
            with col_cancel_del:
                if st.button("Cancel", key=f"cancel_delete_{dish_id}"):
                    st.session_state[f"deleting_{dish_id}"] = False
                    st.rerun()


def render_user_profile_page(api_base_url: str = "http://localhost:8000/api/v1") -> None:
    """Render the user profile page."""
    st.title("👤 User Profile")
    st.caption("View user information and rating history")
    
    # Fetch users and restrictions
    users = api_get_users(api_base_url)
    restrictions = api_get_dietary_restrictions(api_base_url)
    
    # Create New User Section
    with st.expander("➕ Create New User", expanded=not users):
        
        col_name, col_age = st.columns(2)
        with col_name:
            new_user_name = st.text_input("Name", key="new_user_name", placeholder="Enter user name")
        with col_age:
            new_user_age = st.number_input("Age (optional)", min_value=1, max_value=120, value=None, key="new_user_age")
        
        col_gender, col_nationality = st.columns(2)
        with col_gender:
            new_user_gender = st.selectbox("Gender (optional)", options=["", "Male", "Female", "Other"], key="new_user_gender")
        with col_nationality:
            new_user_nationality = st.text_input("Nationality (optional)", key="new_user_nationality")
        
        restriction_names = [r["name"] for r in restrictions] if restrictions else []
        new_user_restrictions = st.multiselect(
            "Dietary Restrictions (optional)",
            options=restriction_names,
            key="new_user_restrictions",
        )
        
        if st.button("Create User", type="primary", key="create_user_btn"):
            if not new_user_name or not new_user_name.strip():
                st.error("Please enter a user name.")
            else:
                result = api_create_user(
                    api_base_url,
                    name=new_user_name.strip(),
                    age=new_user_age if new_user_age else None,
                    gender=new_user_gender if new_user_gender else None,
                    nationality=new_user_nationality.strip() if new_user_nationality else None,
                    dietary_restrictions=new_user_restrictions if new_user_restrictions else None,
                )
                if result and result.get("success"):
                    st.success(f"✅ {result.get('message', 'User created!')}")
                    st.caption(f"User ID: `{result.get('user_id')}`")
                    st.rerun()
    
    if not users:
        st.info("No users found. Please create a user above to get started.")
        return
    
    # Dietary filter + User selection in 2 columns
    restriction_names = [r["name"] for r in restrictions] if restrictions else []
    restriction_options = ["All Users"] + restriction_names
    
    col_diet, col_user = st.columns([1, 2])
    
    with col_diet:
        selected_restriction = st.selectbox(
            "Filter by Dietary Restriction",
            options=restriction_options,
            index=0,
            help="Filter users by their dietary restrictions",
            key="user_profile_diet_filter",
        )
        diet_filter = None if selected_restriction == "All Users" else selected_restriction
        
        # Filter users by dietary restriction
        if diet_filter:
            filtered_users = [
                u for u in users
                if diet_filter in (u.get("dietary_restrictions") or [])
            ]
        else:
            filtered_users = users
    
    with col_user:
        if not filtered_users:
            st.warning(f"No users with '{diet_filter}' restriction found.")
            selected_user_label = None
        else:
            # Build user options from filtered users
            user_options = {f"{u['name']} ({u['user_id'][:8]}...)": u for u in filtered_users}
            
            selected_user_label = st.selectbox(
                "Select User",
                options=[""] + list(user_options.keys()),
                index=0,
                placeholder="Choose a user...",
                key=f"user_profile_select_{diet_filter or 'all'}",
            )
    
    if not selected_user_label:
        st.info("Please select a user to view their profile.")
        return
    
    selected_user_data = user_options[selected_user_label]
    selected_user_id = selected_user_data["user_id"]
    
    # Save to session state for cross-page access (Recommendation page will use these)
    st.session_state["selected_user_id"] = selected_user_id
    st.session_state["selected_user_name"] = selected_user_data.get("name")
    st.session_state["selected_dietary_restrictions"] = selected_user_data.get("dietary_restrictions", [])
    
    # Fetch user data
    with st.spinner("Loading user profile..."):
        user_data = api_get_user(api_base_url, selected_user_id)
    
    if not user_data:
        st.error("Failed to load user data.")
        return
    
    # Display User Info Section
    st.header("📋 Profile Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"**Name:** {user_data.get('name', 'N/A')}")
        st.markdown(f"**User ID:** `{user_data.get('user_id', 'N/A')}`")
        if user_data.get('age'):
            st.markdown(f"**Age:** {user_data.get('age')}")
        if user_data.get('gender'):
            gender_display = user_data.get('gender')
            if isinstance(gender_display, int):
                gender_display = "Male" if gender_display == 1 else "Female" if gender_display == 0 else "Other"
            st.markdown(f"**Gender:** {gender_display}")
    
    with col2:
        if user_data.get('nationality'):
            st.markdown(f"**Nationality:** {user_data.get('nationality')}")
        
        dietary_restrictions = user_data.get('dietary_restrictions', [])
        if dietary_restrictions:
            st.markdown(f"**Dietary Restrictions:** {', '.join(dietary_restrictions)}")
        else:
            st.markdown("**Dietary Restrictions:** None")
    
    st.divider()
    
    # Display Rating History Section
    st.header("⭐ Rating History")
    
    ratings = user_data.get('ratings', [])
    
    if not ratings:
        st.info("This user hasn't rated any dishes yet.")
    else:
        st.caption(f"Total ratings: {len(ratings)}")
        
        # Display ratings in cards
        for idx, rating in enumerate(ratings):
            render_rating_card(rating, selected_user_id, api_base_url, f"rating_{idx}")




