"""File storage service for managing dish images.

Handles saving, retrieving, and managing dish image files.
"""

import os
import re
import uuid
from pathlib import Path
from typing import BinaryIO

from src.config import config


def sanitize_filename(name: str) -> str:
    """Convert a dish name to a safe filename.
    
    Args:
        name: Original dish name (e.g., "Phở Bò Hà Nội")
        
    Returns:
        Safe filename (e.g., "pho-bo-ha-noi")
    """
    # Convert to lowercase
    name = name.lower()
    # Replace Vietnamese characters with ASCII equivalents
    vietnamese_map = {
        'à': 'a', 'á': 'a', 'ả': 'a', 'ã': 'a', 'ạ': 'a',
        'ă': 'a', 'ằ': 'a', 'ắ': 'a', 'ẳ': 'a', 'ẵ': 'a', 'ặ': 'a',
        'â': 'a', 'ầ': 'a', 'ấ': 'a', 'ẩ': 'a', 'ẫ': 'a', 'ậ': 'a',
        'è': 'e', 'é': 'e', 'ẻ': 'e', 'ẽ': 'e', 'ẹ': 'e',
        'ê': 'e', 'ề': 'e', 'ế': 'e', 'ể': 'e', 'ễ': 'e', 'ệ': 'e',
        'ì': 'i', 'í': 'i', 'ỉ': 'i', 'ĩ': 'i', 'ị': 'i',
        'ò': 'o', 'ó': 'o', 'ỏ': 'o', 'õ': 'o', 'ọ': 'o',
        'ô': 'o', 'ồ': 'o', 'ố': 'o', 'ổ': 'o', 'ỗ': 'o', 'ộ': 'o',
        'ơ': 'o', 'ờ': 'o', 'ớ': 'o', 'ở': 'o', 'ỡ': 'o', 'ợ': 'o',
        'ù': 'u', 'ú': 'u', 'ủ': 'u', 'ũ': 'u', 'ụ': 'u',
        'ư': 'u', 'ừ': 'u', 'ứ': 'u', 'ử': 'u', 'ữ': 'u', 'ự': 'u',
        'ỳ': 'y', 'ý': 'y', 'ỷ': 'y', 'ỹ': 'y', 'ỵ': 'y',
        'đ': 'd',
    }
    for viet, ascii_char in vietnamese_map.items():
        name = name.replace(viet, ascii_char)
    # Replace spaces and special characters with hyphens
    name = re.sub(r'[^a-z0-9]+', '-', name)
    # Remove leading/trailing hyphens
    name = name.strip('-')
    # Limit length
    return name[:50] if name else "dish"


class FileStorageService:
    """Service for managing permanent file storage."""

    def __init__(self):
        """Initialize the file storage service."""
        # Ensure uploads directory and dishes subdirectory exist
        config.ensure_uploads_dir()
        (config.UPLOADS_DIR / "dishes").mkdir(parents=True, exist_ok=True)

    def save_dish_image(
        self,
        file: BinaryIO,
        dish_id: str,
        original_filename: str,
        dish_name: str | None = None,
    ) -> str:
        """Save a dish image to permanent storage.

        Args:
            file: Binary file object to save.
            dish_id: ID of the dish this image belongs to.
            original_filename: Original filename of the uploaded image.
            dish_name: Optional name of the dish to include in filename.

        Returns:
            Relative path to the saved image (e.g., "uploads/dishes/pho-bo_abc123.jpg").
        """
        # Get file extension
        ext = self._get_extension(original_filename)
        if not ext:
            ext = ".jpg"  # Default extension

        # Generate filename with dish name if provided
        # Use first 8 chars of dish_id to keep filename shorter
        short_id = dish_id[:8] if len(dish_id) > 8 else dish_id
        if dish_name:
            safe_name = sanitize_filename(dish_name)
            filename = f"{safe_name}_{short_id}{ext}"
        else:
            filename = f"{dish_id}{ext}"
        
        filepath = config.UPLOADS_DIR / "dishes" / filename

        # Save file
        with open(filepath, "wb") as f:
            f.write(file.read())

        # Return relative path for database storage
        return f"uploads/dishes/{filename}"

    def get_image_path(self, image_url: str) -> Path:
        """Get the absolute path for an image URL.

        Args:
            image_url: Relative URL from database (e.g., "uploads/dishes/dish_001.jpg").

        Returns:
            Absolute path to the image file.
        """
        return Path(image_url)

    def image_exists(self, image_url: str) -> bool:
        """Check if an image file exists.

        Args:
            image_url: Relative URL from database.

        Returns:
            True if the file exists, False otherwise.
        """
        filepath = self.get_image_path(image_url)
        return filepath.exists()

    def delete_image(self, image_url: str) -> bool:
        """Delete an image file.

        Args:
            image_url: Relative URL from database.

        Returns:
            True if deleted successfully, False otherwise.
        """
        filepath = self.get_image_path(image_url)
        try:
            if filepath.exists():
                filepath.unlink()
                return True
            return False
        except OSError:
            return False

    @staticmethod
    def _get_extension(filename: str) -> str:
        """Extract file extension from filename.

        Args:
            filename: Original filename.

        Returns:
            File extension including dot (e.g., ".jpg").
        """
        _, ext = os.path.splitext(filename)
        return ext.lower()


# Singleton instance
_file_storage_service: FileStorageService | None = None


def get_file_storage_service() -> FileStorageService:
    """Get or create the singleton FileStorageService instance.

    Returns:
        Singleton FileStorageService instance.
    """
    global _file_storage_service
    if _file_storage_service is None:
        _file_storage_service = FileStorageService()
    return _file_storage_service

