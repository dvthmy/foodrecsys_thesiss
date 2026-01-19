"""Streamlit page for uploading and processing dishes via API.

Provides UI for:
- Uploading dish images (single or batch)
- Adding dish names and descriptions
- Monitoring processing job status
- Viewing processing results
"""

import os
import time
import io
import json
import csv
from typing import Any

import requests
import streamlit as st
from PIL import Image


def parse_json_file(file_content: bytes) -> list[dict]:
    """Parse JSON file and extract dish data.

    JSON is expected to provide only image URLs for upload purposes.
    Any image_file fields in the JSON are ignored by the pipeline.
    """
    data = json.loads(file_content.decode("utf-8"))

    if isinstance(data, dict) and "dishes" in data:
        dishes = data.get("dishes", [])
    elif isinstance(data, list):
        dishes = data
    else:
        dishes = [data]

    parsed: list[dict] = []
    for dish in dishes:
        if not isinstance(dish, dict):
            continue
        name = dish.get("title") or dish.get("name") or dish.get("dish_name") or ""
        description = (
            dish.get("description_expand")
            or dish.get("description")
            or dish.get("desc")
            or ""
        )
        image_url = dish.get("image_url") or dish.get("imageUrl") or ""

        if name or description or image_url:
            parsed.append(
                {
                    "name": name,
                    "description": description,
                    "image_url": image_url,
                }
            )

    return parsed


def parse_csv_file(file_content: bytes) -> list[dict]:
    """Parse CSV file and extract dish data."""
    content = file_content.decode("utf-8")
    reader = csv.DictReader(io.StringIO(content))

    parsed: list[dict] = []
    for row in reader:
        name = row.get("name") or row.get("title") or row.get("dish_name") or ""
        description = (
            row.get("description")
            or row.get("desc")
            or row.get("description_expand")
            or ""
        )
        image_url = row.get("image_url") or row.get("imageUrl") or ""

        if name or description or image_url:
            parsed.append(
                {
                    "name": name,
                    "description": description,
                    "image_url": image_url,
                }
            )

    return parsed


def api_upload_and_process(
    api_base_url: str,
    images: list[tuple[str, bytes, str]] | None = None,
    image_urls: list[str] | None = None,
    names: list[str] | None = None,
    descriptions: list[str] | None = None,
) -> dict:
    """Upload images and start processing via API.
    
    Args:
        api_base_url: Base URL for the FastAPI server
        images: List of (filename, content, content_type) tuples (optional)
        image_urls: List of image URLs (optional)
        names: List of dish names
        descriptions: List of dish descriptions
        
    Returns:
        API response dict
    """
    url = f"{api_base_url.rstrip('/')}/dishes/upload-and-process"

    # Prepare files (if any)
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    if images:
        files = [
            ("images", (filename, content, content_type))
            for filename, content, content_type in images
        ]

    # Backend expects Form(...), not JSON body
    data: dict[str, Any] = {}
    if names:
        data["names"] = names
    if descriptions:
        data["descriptions"] = descriptions
    if image_urls:
        data["image_urls"] = image_urls

    # Always send form-data (data=...), with or without files
    if files:
        response = requests.post(url, files=files, data=data, timeout=60)
    else:
        response = requests.post(url, data=data, timeout=60)

    response.raise_for_status()
    return response.json()


def api_get_job_status(api_base_url: str, job_id: str) -> dict:
    """Get job status from API.
    
    Args:
        api_base_url: Base URL for the FastAPI server
        job_id: The job ID to check
        
    Returns:
        Job status dict
    """
    url = f"{api_base_url.rstrip('/')}/jobs/{job_id}/status"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def api_get_all_dishes(api_base_url: str) -> list[dict]:
    """Get all dishes from the database.
    
    Args:
        api_base_url: Base URL for the FastAPI server
        
    Returns:
        List of dishes
    """
    try:
        url = f"{api_base_url.rstrip('/')}/dishes/"
        response = requests.get(url, params={"limit": 1000}, timeout=30)
        response.raise_for_status()
        return response.json().get("dishes", [])
    except Exception as e:
        st.error(f"Failed to fetch dishes: {e}")
        return []


def api_upload_dish_image(api_base_url: str, dish_id: str, image_file: Any) -> dict:
    """Upload image for an existing dish.
    
    Args:
        api_base_url: Base URL for the FastAPI server
        dish_id: ID of the dish
        image_file: Image file to upload
        
    Returns:
        API response dict
    """
    url = f"{api_base_url.rstrip('/')}/dishes/{dish_id}/image"
    files = {"image": (image_file.name, image_file, image_file.type)}
    response = requests.post(url, files=files, timeout=30)
    response.raise_for_status()
    return response.json()


def render_upload_form() -> tuple[list, list[str], list[str], list[str]]:
    """Render the upload form and return collected data.
    
    Returns:
        Tuple of (uploaded_files, names, descriptions, image_urls)
    """
    st.subheader("📤 Upload Dish Images")

    # Option: upload metadata file (JSON/CSV)
    metadata_file = st.file_uploader(
        "Upload JSON or CSV metadata (optional)",
        type=["json", "csv"],
        help="Provide dish metadata with name, description, image_url fields",
        key="metadata_file",
    )

    uploaded_files: list[Any] = []
    names: list[str] = []
    descriptions: list[str] = []
    image_urls: list[str] = []

    if metadata_file:
        try:
            content = metadata_file.read()
            if metadata_file.name.lower().endswith(".json"):
                dishes = parse_json_file(content)
            else:
                dishes = parse_csv_file(content)

            st.success(f"Loaded {len(dishes)} dishes from metadata file.")

            # Detailed preview for each dish (title, description, image_url)
            with st.expander("Preview", expanded=False):
                for i, dish in enumerate(dishes):
                    name = dish.get("name") or "<no name>"
                    desc = dish.get("description", "") or ""
                    image_url = dish.get("image_url") or ""

                    st.markdown(f"### Dish {i+1}")
                    st.markdown(f"**Title**: {name}")

                    st.markdown("**Description:**")
                    st.write(desc)

                    st.markdown("**Image URL:**")
                    if image_url:
                        st.code(image_url, language="text")
                    else:
                        st.caption("No image_url provided")

                    st.markdown("---")

            # Populate output lists for downstream processing
            for dish in dishes:
                name = dish.get("name") or ""
                names.append(name)
                descriptions.append(dish.get("description", "") or "")
                image_urls.append(dish.get("image_url", "") or "")
                uploaded_files.append(None)  # No local files in metadata mode

            return uploaded_files, names, descriptions, image_urls
        except Exception as e:
            st.error(f"Failed to parse metadata file: {e}")

    # Manual entry mode
    st.markdown("---")  # Divider before number input
    num_dishes = st.number_input(
        "Number of dishes to add",
        min_value=1,
        max_value=100,
        value=1,
        step=1,
        help="Add multiple dishes at once. Each dish can use an uploaded file or an image URL.",
    )

    st.subheader("📝 Dish Details")
    st.markdown(
        "Provide names,descriptions and image for each dish."
    )

    for i in range(num_dishes):
        with st.expander(f"Dish {i+1}", expanded=(i < 3)):
            # Show both file and URL options together
            col_file, col_url = st.columns(2)

            file_obj = None
            image_url = ""

            with col_file:
                file_obj = st.file_uploader(
                    "Choose image",
                    type=["jpg", "jpeg", "png", "gif", "webp"],
                    key=f"file_{i}",
                )
                if file_obj:
                    try:
                        image = Image.open(file_obj)
                        st.image(image, width=200, caption=file_obj.name)
                        file_obj.seek(0)
                    except Exception as e:
                        st.warning(f"Cannot preview: {e}")

            with col_url:
                image_url = st.text_input(
                    "Image URL",
                    key=f"url_{i}",
                    placeholder="https://example.com/image.jpg",
                )
                if image_url:
                    try:
                        resp = requests.get(image_url, timeout=5)
                        resp.raise_for_status()
                        img = Image.open(io.BytesIO(resp.content))
                        st.image(img, width=200, caption="Preview")
                    except Exception as e:
                        st.warning(f"Could not preview URL: {e}")

            name = st.text_input(
                "Dish Name",
                key=f"name_{i}",
                placeholder="e.g., Pad Thai, Pho, Spaghetti Carbonara",
            )
            description = st.text_area(
                "Description (required)",
                key=f"desc_{i}",
                placeholder="Describe the dish and its main ingredients...",
                height=120,
            )

            uploaded_files.append(file_obj)
            image_urls.append(image_url)
            names.append(name)
            descriptions.append(description)

    return uploaded_files, names, descriptions, image_urls


def render_job_status(api_base_url: str, job_id: str) -> dict | None:
    """Render job status with auto-refresh.
    
    Args:
        api_base_url: Base URL for the FastAPI server
        job_id: The job ID to monitor
        
    Returns:
        Final job status dict or None if still processing
    """
    status_container = st.empty()
    progress_bar = st.progress(0)
    
    while True:
        try:
            job_status = api_get_job_status(api_base_url, job_id)
        except requests.exceptions.ReadTimeout:
            st.warning(
                "⏱️ API timeout when getting job status. "
                "The server may be restarting or busy. Please try again in a few seconds."
            )
            return None
        except Exception as e:
            st.error(f"Failed to get job status: {e}")
            return None
        
        status = job_status.get("status", "unknown")
        progress = job_status.get("progress", 0)
        total = job_status.get("total_items", 0)
        completed = job_status.get("completed", 0)
        failed = job_status.get("failed", 0)
        
        # Update progress bar
        progress_bar.progress(min(progress, 1.0))
        
        # Status display
        with status_container.container():
            if status == "processing":
                st.info(f"⏳ Processing... {completed}/{total} items ({progress*100:.0f}%)")
            elif status == "completed":
                st.success(f"✅ Completed! {completed}/{total} items processed successfully.")
                if failed > 0:
                    st.warning(f"⚠️ {failed} items failed.")
            elif status == "failed":
                st.error(f"❌ Job failed. {failed}/{total} items failed.")
            else:
                st.info(f"Status: {status}")
        
        # If job is done, break the loop
        if status in ["completed", "failed"]:
            return job_status
        
        # Wait before next poll (reduced call frequency to ease API load)
        time.sleep(2)


def render_job_results(job_status: dict) -> None:
    """Render the results of a completed job.
    
    Args:
        job_status: The final job status dict
    """
    st.markdown("---")
    st.subheader("📊 Processing Results")
    
    results = job_status.get("results", {})
    
    # Handle both dict and list formats
    if isinstance(results, dict):
        results_list = list(results.values())
    else:
        results_list = results
    
    if not results_list:
        st.info("No results available.")
        return
    
    # Summary metrics
    col1, col2, col3 = st.columns(3)
    
    success_count = sum(1 for r in results_list if isinstance(r, dict) and r.get("success", False))
    failed_count = len(results_list) - success_count
    
    with col1:
        st.metric("Total Items", len(results_list))
    with col2:
        st.metric("Successful", success_count, delta=None)
    with col3:
        st.metric("Failed", failed_count, delta=None if failed_count == 0 else f"-{failed_count}")
    
    # Detailed results
    for i, result in enumerate(results_list):
        if not isinstance(result, dict):
            continue
            
        success = result.get("success", False)
        dish_name = result.get("dish_name") or result.get("name") or result.get("original_name", f"Item {i+1}")
        
        icon = "✅" if success else "❌"
        
        with st.expander(f"{icon} {dish_name}", expanded=not success):
            if success:
                # Show extracted ingredients
                ingredients = result.get("ingredients", [])
                if ingredients:
                    st.markdown("**Extracted Ingredients:**")
                    cols = st.columns(3)
                    for j, ing in enumerate(ingredients):
                        cols[j % 3].markdown(f"• {ing}")
                else:
                    st.info("No ingredients extracted.")
                
                # Show dish description if available
                description = result.get("description")
                if description:
                    st.markdown("**Dish Description:**")
                    st.markdown(description)
                
                # Show dish ID if available
                dish_id = result.get("dish_id")
                if dish_id:
                    st.caption(f"Dish ID: `{dish_id}`")
                    
                # Show embedding status
                has_embedding = result.get("has_embedding", False)
                if has_embedding:
                    st.caption("✅ Image embedding generated")
            else:
                # Show error
                error = result.get("error", "Unknown error")
                st.error(f"Error: {error}")


def render_upload_page(api_base_url: str) -> None:
    """Render the main upload page.
    
    Args:
        api_base_url: Base URL for the FastAPI server
    """
    st.title("🍜 Upload & Process Dishes")
    st.markdown(
        "Upload dish images with descriptions to extract ingredients and store in the database. "
        "The system uses **Gemma 3** for ingredient extraction from text and **CLIP** for image embeddings."
    )
    
    # Create tabs
    tab1, tab2 = st.tabs(["Upload New Dishes", "Add Images to Existing Dishes"])
    
    with tab1:
        # Check if there's an ongoing job in session state
        if "current_job_id" in st.session_state and st.session_state.current_job_id:
            st.info(f"📋 Monitoring job: `{st.session_state.current_job_id}`")
            
            col1, col2 = st.columns([1, 4])
            with col1:
                if st.button("🔄 Refresh Status"):
                    st.rerun()
            with col2:
                if st.button("🗑️ Clear & Upload New"):
                    st.session_state.current_job_id = None
                    st.rerun()
            
            # Show job status
            job_status = render_job_status(api_base_url, st.session_state.current_job_id)
            
            if job_status:
                render_job_results(job_status)
                
                # Option to start new upload
                if st.button("📤 Upload More Dishes"):
                    st.session_state.current_job_id = None
                    st.rerun()
        
        else:
            # Render upload form
            uploaded_files, names, descriptions, image_urls = render_upload_form()
            
            has_any_input = any(f is not None for f in uploaded_files) or any(
                url.strip() for url in image_urls
            )
            
            if not has_any_input:
                

                # Show example/instructions
                with st.expander("ℹ️ How it works"):
                    st.markdown(
                        """
### Processing Pipeline

1. **Provide dish metadata**
   - Option A: Upload a JSON/CSV metadata file (with title/name, description, image_url).
   - Option B: Manually add dishes using **Choose image** (file upload) or **Image URL**.

2. **Describe each dish**
   - Each dish should have:
     - A **Dish Name**
     - A detailed **Description**.

3. **Process**
   - The system starts a **background job** that:
     - Uses **Gemma 3** to extract ingredients from the description text.
     - Uses **CLIP** to generate image embeddings from images.
     - Stores dishes, ingredients, and embeddings in the **Neo4j** graph database.

4. **Review**
   - Check extracted ingredients and processing results.
                        """
                    )
            else:
                # Validation
                missing_descriptions = [
                    names[i] or f"Dish {i+1}"
                    for i in range(len(names))
                    if i >= len(descriptions) or not descriptions[i].strip()
                ]
                missing_sources = [
                    names[i] or f"Dish {i+1}"
                    for i in range(len(names))
                    if (i >= len(uploaded_files) or uploaded_files[i] is None)
                    and (i >= len(image_urls) or not image_urls[i].strip())
                ]
                
                if missing_descriptions:
                    st.warning(
                        f"⚠️ Missing descriptions for: {', '.join(missing_descriptions[:3])}"
                        f"{'...' if len(missing_descriptions) > 3 else ''}. "
                        "Descriptions are required for ingredient extraction."
                    )
                
                if missing_sources:
                    st.warning(
                        f"⚠️ Missing image source (file or URL) for: {', '.join(missing_sources[:3])}"
                        f"{'...' if len(missing_sources) > 3 else ''}."
                    )
                
                # Submit button
                st.markdown("---")
                
                col1, col2, col3 = st.columns([1, 2, 1])
                
                with col2:
                    submit_disabled = (
                        not all(d.strip() for d in descriptions)
                        or bool(missing_sources)
                    )
                    
                    if st.button(
                        "🚀 Upload & Process",
                        type="primary",
                        use_container_width=True,
                        disabled=submit_disabled,
                    ):
                        if api_base_url:
                            images_data: list[tuple[str, bytes, str]] = []
                            names_to_send: list[str] = []
                            urls_to_send: list[str] = []

                            for i in range(len(names)):
                                file_obj = uploaded_files[i] if i < len(uploaded_files) else None
                                url = image_urls[i] if i < len(image_urls) else ""
                                clean_name = names[i].strip() or f"Dish {i+1}"
                                names_to_send.append(clean_name)

                                if file_obj:
                                    content = file_obj.read()
                                    content_type = getattr(file_obj, "type", None) or "image/jpeg"
                                    filename = file_obj.name
                                    images_data.append((filename, content, content_type))
                                    urls_to_send.append("")  # placeholder
                                else:
                                    urls_to_send.append(url.strip())

                            try:
                                with st.spinner("Uploading and starting processing..."):
                                    response = api_upload_and_process(
                                        api_base_url,
                                        images_data if images_data else None,
                                        urls_to_send if any(urls_to_send) else None,
                                        names_to_send,
                                        descriptions,
                                    )
                                
                                job_id = response.get("job_id")
                                if job_id:
                                    st.session_state.current_job_id = job_id
                                    st.success(f"✅ Upload successful! Job ID: `{job_id}`")
                                    
                                    # Show upload errors if any
                                    upload_errors = response.get("upload_errors", [])
                                    if upload_errors:
                                        st.warning(f"⚠️ {len(upload_errors)} item(s) had upload errors:")
                                        for err in upload_errors:
                                            st.error(f"  • {err.get('filename')}: {err.get('error')}")
                                    
                                    st.rerun()
                                else:
                                    st.error("No job ID returned from API.")
                                    
                            except requests.exceptions.ConnectionError:
                                st.error(
                                    f"❌ Cannot connect to API at `{api_base_url}`. "
                                    "Please check if the server is running."
                                )
                            except requests.exceptions.HTTPError as e:
                                st.error(f"❌ API error: {e.response.text if e.response else str(e)}")
                            except Exception as e:
                                st.error(f"❌ Unexpected error: {e}")
                        else:
                            st.error("Please configure the API base URL in the sidebar.")
                    
                    if submit_disabled:
                        st.caption("Please fill in all descriptions and image sources to enable processing.")
    
    with tab2:
        render_image_upload_for_existing_dishes(api_base_url)


def render_image_upload_for_existing_dishes(api_base_url: str) -> None:
    """Render UI for uploading images to existing dishes.
    
    Args:
        api_base_url: Base URL for the FastAPI server
    """
    st.subheader("📷 Upload Images for Existing Dishes")
    st.markdown("Add images to dishes that are already in the database.")
    
    if not api_base_url:
        st.error("⚠️ API URL not configured. Please set it in the sidebar.")
        return
    
    # Fetch all dishes
    try:
        all_dishes = api_get_all_dishes(api_base_url)
    except Exception as e:
        st.error(f"❌ Error fetching dishes: {e}")
        return
    
    if not all_dishes:
        st.warning("No dishes found in database. Please upload some dishes first.")
        st.info("💡 Go to 'Upload New Dishes' tab to add dishes first.")
        return
    
    # Separate dishes with and without images
    # Consider only real images (not temp paths)
    def has_valid_image(dish):
        img_url = dish.get("image_url")
        if not img_url:
            return False
        # Ignore temp paths
        if img_url.startswith("/tmp/") or img_url.startswith("\\tmp\\"):
            return False
        # Check if it's a proper uploads path
        return img_url.startswith("uploads/")
    
    dishes_with_images = [d for d in all_dishes if has_valid_image(d)]
    dishes_without_images = [d for d in all_dishes if not has_valid_image(d)]
    
    # Show statistics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Dishes", len(all_dishes))
    with col2:
        st.metric("With Images", len(dishes_with_images))
    with col3:
        st.metric("Without Images", len(dishes_without_images))
    
    st.markdown("---")
    
    # Single dish upload
    st.markdown("### 🖼️ Upload Image for a Dish")
    
    if not dishes_without_images:
        st.success("🎉 All dishes have images!")
        st.info("You can still update images for existing dishes below.")
        dishes_to_show = all_dishes
    else:
        # Option to show all dishes or only those without images
        show_all = st.checkbox("Show all dishes (including those with images)", value=False)
        dishes_to_show = all_dishes if show_all else dishes_without_images
    
    # Create dish selection dropdown
    dish_options = {f"{d['name']} ({d['dish_id'][:8]}...)": d['dish_id'] for d in dishes_to_show}
    
    if not dish_options:
        st.warning("No dishes available.")
        return
    
    selected_dish_label = st.selectbox(
        "Select Dish",
        options=[""] + list(dish_options.keys()),
        index=0,
        placeholder="Choose a dish...",
        key="dish_image_upload_select",
    )
    
    if selected_dish_label:
        selected_dish_id = dish_options[selected_dish_label]
        
        # Find the dish details
        selected_dish = next((d for d in all_dishes if d['dish_id'] == selected_dish_id), None)
        
        if selected_dish:
            # Show current status
            if selected_dish.get('image_url'):
                st.info(f"ℹ️ This dish already has an image. You can replace it.")
            
            # File uploader
            uploaded_image = st.file_uploader(
                "Choose an image",
                type=["jpg", "jpeg", "png", "gif", "webp"],
                key=f"image_uploader_{selected_dish_id}",
            )
            
            if uploaded_image:
                # Show preview
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.image(uploaded_image, caption="Preview", width=200)
                with col2:
                    st.write(f"**Dish:** {selected_dish['name']}")
                    if selected_dish.get('description'):
                        st.caption(f"Description: {selected_dish['description']}")
                
                # Upload button
                if st.button("📤 Upload Image", type="primary", key=f"upload_btn_{selected_dish_id}"):
                    try:
                        with st.spinner("Uploading image..."):
                            # Reset file pointer
                            uploaded_image.seek(0)
                            result = api_upload_dish_image(api_base_url, selected_dish_id, uploaded_image)
                        
                        if result.get("success"):
                            st.success(f"✅ {result.get('message')}")
                            st.caption(f"Image URL: `{result.get('image_url')}`")
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error("Upload failed. Please try again.")
                    
                    except requests.exceptions.HTTPError as e:
                        st.error(f"❌ API error: {e.response.text if e.response else str(e)}")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")


def render_batch_upload_page(api_base_url: str) -> None:
    """Render batch upload page with CSV/JSON support.
    
    Args:
        api_base_url: Base URL for the FastAPI server
    """
    st.title("📦 Batch Upload")
    st.markdown("Upload multiple dishes at once using a metadata file.")
    
    st.info("🚧 Batch upload with metadata file coming soon!")
    
    # Placeholder for future implementation
    with st.expander("📋 Expected Format"):
        st.markdown("""
        ### JSON Format
        ```json
        {
            "dishes": [
                {
                    "name": "Pad Thai",
                    "description": "Thai stir-fried noodles with...",
                    "image_path": "images/pad_thai.jpg"
                }
            ]
        }
        ```
        
        ### CSV Format
        ```csv
        name,description,image_path
        Pad Thai,"Thai stir-fried noodles with...",images/pad_thai.jpg
        ```
        """)
