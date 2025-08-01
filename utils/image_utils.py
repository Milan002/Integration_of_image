# Image utility functions for loading, saving, and validating images

import cv2
import numpy as np
from pathlib import Path
import logging
from typing import Union, Tuple, Optional

logger = logging.getLogger(__name__)

def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """
    Load an image from file path.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Image as numpy array in RGB format
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If image cannot be loaded
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Load image using OpenCV (BGR format)
    image_bgr = cv2.imread(str(image_path))
    
    if image_bgr is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    logger.info(f"Loaded image: {image_path} - Shape: {image_rgb.shape}")
    return image_rgb

def save_image(image: np.ndarray, output_path: Union[str, Path]) -> None:
    """
    Save an image to file.
    
    Args:
        image: Image as numpy array (RGB format)
        output_path: Path to save the image
    """
    output_path = Path(output_path)
    
    # Create directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert RGB to BGR for OpenCV
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = image
    
    # Save image
    success = cv2.imwrite(str(output_path), image_bgr)
    
    if success:
        logger.info(f"Image saved: {output_path}")
    else:
        logger.error(f"Failed to save image: {output_path}")
        raise ValueError(f"Could not save image: {output_path}")

def validate_image(image: np.ndarray, image_name: str = "image") -> None:
    """
    Validate image format and properties.
    
    Args:
        image: Image to validate
        image_name: Name for logging purposes
        
    Raises:
        ValueError: If image format is invalid
    """
    if not isinstance(image, np.ndarray):
        raise ValueError(f"{image_name} must be a numpy array")
    
    if len(image.shape) not in [2, 3]:
        raise ValueError(f"{image_name} must be 2D or 3D array, got shape: {image.shape}")
    
    if len(image.shape) == 3:
        if image.shape[2] not in [1, 3, 4]:
            raise ValueError(f"{image_name} must have 1, 3, or 4 channels, got: {image.shape[2]}")
    
    if image.dtype not in [np.uint8, np.float32, np.float64]:
        logger.warning(f"{image_name} has unusual dtype: {image.dtype}")
    
    logger.debug(f"Validated {image_name}: shape={image.shape}, dtype={image.dtype}")

def resize_image(image: np.ndarray, target_size: Tuple[int, int], 
                maintain_aspect: bool = True) -> np.ndarray:
    """
    Resize image to target size.
    
    Args:
        image: Input image
        target_size: Target (width, height)
        maintain_aspect: Whether to maintain aspect ratio
        
    Returns:
        Resized image
    """
    target_width, target_height = target_size
    current_height, current_width = image.shape[:2]
    
    if maintain_aspect:
        # Calculate scaling factor to fit within target size
        scale_w = target_width / current_width
        scale_h = target_height / current_height
        scale = min(scale_w, scale_h)
        
        new_width = int(current_width * scale)
        new_height = int(current_height * scale)
    else:
        new_width = target_width
        new_height = target_height
    
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
    
    return resized

def crop_image(image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Crop image to bounding box.
    
    Args:
        image: Input image
        bbox: Bounding box as (x, y, width, height)
        
    Returns:
        Cropped image
    """
    x, y, width, height = bbox
    
    # Ensure coordinates are within image bounds
    h, w = image.shape[:2]
    x = max(0, min(x, w))
    y = max(0, min(y, h))
    x2 = max(x, min(x + width, w))
    y2 = max(y, min(y + height, h))
    
    cropped = image[y:y2, x:x2]
    return cropped

def normalize_image(image: np.ndarray, target_range: Tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    """
    Normalize image to target range.
    
    Args:
        image: Input image
        target_range: Target (min, max) values
        
    Returns:
        Normalized image
    """
    min_val, max_val = target_range
    
    # Convert to float
    image_float = image.astype(np.float32)
    
    # Get current range
    current_min = np.min(image_float)
    current_max = np.max(image_float)
    
    if current_max > current_min:
        # Normalize to 0-1 first
        normalized = (image_float - current_min) / (current_max - current_min)
        
        # Scale to target range
        normalized = normalized * (max_val - min_val) + min_val
    else:
        normalized = np.full_like(image_float, min_val)
    
    return normalized

def apply_gamma_correction(image: np.ndarray, gamma: float) -> np.ndarray:
    """
    Apply gamma correction to image.
    
    Args:
        image: Input image (0-255 range)
        gamma: Gamma value (>1 makes image darker, <1 makes it brighter)
        
    Returns:
        Gamma corrected image
    """
    # Normalize to 0-1
    normalized = image.astype(np.float32) / 255.0
    
    # Apply gamma correction
    corrected = np.power(normalized, gamma)
    
    # Convert back to 0-255
    result = (corrected * 255.0).astype(np.uint8)
    
    return result

def calculate_image_statistics(image: np.ndarray) -> dict:
    """
    Calculate basic statistics for an image.
    
    Args:
        image: Input image
        
    Returns:
        Dictionary with statistics
    """
    stats = {
        'shape': image.shape,
        'dtype': str(image.dtype),
        'min': float(np.min(image)),
        'max': float(np.max(image)),
        'mean': float(np.mean(image)),
        'std': float(np.std(image))
    }
    
    if len(image.shape) == 3 and image.shape[2] == 3:
        # Color image statistics per channel
        stats['channel_means'] = [float(np.mean(image[:, :, i])) for i in range(3)]
        stats['channel_stds'] = [float(np.std(image[:, :, i])) for i in range(3)]
    
    return stats

def create_thumbnail(image: np.ndarray, max_size: int = 256) -> np.ndarray:
    """
    Create a thumbnail of the image.
    
    Args:
        image: Input image
        max_size: Maximum dimension size
        
    Returns:
        Thumbnail image
    """
    height, width = image.shape[:2]
    
    if max(height, width) <= max_size:
        return image.copy()
    
    if height > width:
        new_height = max_size
        new_width = int(width * max_size / height)
    else:
        new_width = max_size
        new_height = int(height * max_size / width)
    
    thumbnail = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return thumbnail

def blend_images(image1: np.ndarray, image2: np.ndarray, alpha: float) -> np.ndarray:
    """
    Blend two images with alpha blending.
    
    Args:
        image1: First image
        image2: Second image
        alpha: Blending factor (0.0 = all image1, 1.0 = all image2)
        
    Returns:
        Blended image
    """
    alpha = np.clip(alpha, 0.0, 1.0)
    
    # Ensure images have same shape
    if image1.shape != image2.shape:
        # Resize image2 to match image1
        image2 = cv2.resize(image2, (image1.shape[1], image1.shape[0]))
    
    # Convert to float for blending
    img1_float = image1.astype(np.float32)
    img2_float = image2.astype(np.float32)
    
    # Blend
    blended = img1_float * (1 - alpha) + img2_float * alpha
    
    # Convert back to appropriate type
    if image1.dtype == np.uint8:
        blended = np.clip(blended, 0, 255).astype(np.uint8)
    
    return blended

def enhance_contrast(image: np.ndarray, factor: float = 1.2) -> np.ndarray:
    """
    Enhance image contrast.
    
    Args:
        image: Input image
        factor: Contrast factor (>1 increases contrast, <1 decreases)
        
    Returns:
        Contrast enhanced image
    """
    # Convert to float
    image_float = image.astype(np.float32)
    
    # Calculate mean
    mean = np.mean(image_float)
    
    # Apply contrast enhancement
    enhanced = (image_float - mean) * factor + mean
    
    # Clip values
    if image.dtype == np.uint8:
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
    else:
        enhanced = enhanced.astype(image.dtype)
    
    return enhanced

def adjust_brightness(image: np.ndarray, delta: float) -> np.ndarray:
    """
    Adjust image brightness.
    
    Args:
        image: Input image
        delta: Brightness adjustment (-255 to 255 for uint8 images)
        
    Returns:
        Brightness adjusted image
    """
    if image.dtype == np.uint8:
        # For uint8 images
        adjusted = image.astype(np.float32) + delta
        adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
    else:
        # For float images
        adjusted = image + delta
    
    return adjusted

def create_mask_from_color(image: np.ndarray, target_color: Tuple[int, int, int], 
                          tolerance: int = 10) -> np.ndarray:
    """
    Create a mask based on color similarity.
    
    Args:
        image: Input image (RGB)
        target_color: Target color (R, G, B)
        tolerance: Color tolerance
        
    Returns:
        Binary mask
    """
    # Calculate color distance
    diff = np.abs(image.astype(np.float32) - np.array(target_color))
    distance = np.sqrt(np.sum(diff ** 2, axis=2))
    
    # Create mask
    mask = (distance <= tolerance).astype(np.uint8)
    
    return mask
