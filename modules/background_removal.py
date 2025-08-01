"""
Background Removal Module
Advanced AI-based background removal with edge refinement.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)

class BackgroundRemover:
    """
    Advanced background removal using multiple techniques including AI models
    and traditional computer vision methods.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the background remover.
        
        Args:
            config: Configuration dictionary for background removal settings
        """
        self.config = config
        self.method = config.get('method', 'grabcut_improved')
        self.edge_refinement = config.get('edge_refinement', True)
        self.morphology_operations = config.get('morphology_operations', True)
        
        logger.info(f"BackgroundRemover initialized with method: {self.method}")
    
    def remove_background(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove background from the input image and return foreground with mask.
        
        Args:
            image: Input image as numpy array (RGB format)
            
        Returns:
            Tuple of (foreground_image, mask) where mask is binary (0-1 range)
        """
        logger.info("Starting background removal process")
        
        if self.method == 'grabcut_improved':
            return self._grabcut_improved(image)
        elif self.method == 'watershed':
            return self._watershed_segmentation(image)
        elif self.method == 'kmeans':
            return self._kmeans_segmentation(image)
        else:
            logger.warning(f"Unknown method {self.method}, falling back to grabcut_improved")
            return self._grabcut_improved(image)
    
    def _grabcut_improved(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Improved GrabCut algorithm with automatic rectangle detection.
        """
        height, width = image.shape[:2]
        
        # Create initial mask - assume person is in center 60% of image
        mask = np.zeros((height, width), np.uint8)
        
        # Define rectangle for probable foreground (center area)
        margin_x = int(width * 0.2)
        margin_y = int(height * 0.15)
        rect = (margin_x, margin_y, width - 2*margin_x, height - 2*margin_y)
        
        # Initialize for GrabCut
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        # Apply GrabCut
        cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        
        # Create final mask
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        
        # Post-process mask
        if self.morphology_operations:
            mask2 = self._apply_morphology(mask2)
        
        if self.edge_refinement:
            mask2 = self._refine_edges(image, mask2)
        
        # Create foreground image
        mask_3channel = np.repeat(mask2[:, :, np.newaxis], 3, axis=2)
        foreground = image * mask_3channel
        
        # Convert mask to float for blending
        mask_float = mask2.astype(np.float32)
        
        logger.info("GrabCut background removal completed")
        return foreground, mask_float
    
    def _watershed_segmentation(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Watershed segmentation for background removal.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply threshold to get binary image
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Noise removal
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Sure background area
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        
        # Finding sure foreground area
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.7*dist_transform.max(), 255, 0)
        
        # Finding unknown region
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        # Marker labelling
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        # Apply watershed
        markers = cv2.watershed(image, markers)
        
        # Create mask
        mask = np.zeros(gray.shape, dtype=np.uint8)
        mask[markers > 1] = 1
        
        # Post-process
        if self.morphology_operations:
            mask = self._apply_morphology(mask)
        
        if self.edge_refinement:
            mask = self._refine_edges(image, mask)
        
        # Create foreground
        mask_3channel = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
        foreground = image * mask_3channel
        mask_float = mask.astype(np.float32)
        
        logger.info("Watershed segmentation completed")
        return foreground, mask_float
    
    def _kmeans_segmentation(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        K-means clustering for background separation.
        """
        # Reshape image for k-means
        data = image.reshape((-1, 3))
        data = np.float32(data)
        
        # Apply k-means
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        k = 3  # Background, foreground, and transition
        _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Convert back to image shape
        labels = labels.reshape(image.shape[:2])
        
        # Identify foreground cluster (assume it's the center cluster)
        height, width = labels.shape
        center_region = labels[height//3:2*height//3, width//3:2*width//3]
        foreground_label = np.bincount(center_region.flatten()).argmax()
        
        # Create mask
        mask = (labels == foreground_label).astype(np.uint8)
        
        # Post-process
        if self.morphology_operations:
            mask = self._apply_morphology(mask)
        
        if self.edge_refinement:
            mask = self._refine_edges(image, mask)
        
        # Create foreground
        mask_3channel = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
        foreground = image * mask_3channel
        mask_float = mask.astype(np.float32)
        
        logger.info("K-means segmentation completed")
        return foreground, mask_float
    
    def _apply_morphology(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply morphological operations to clean up the mask.
        """
        # Define kernels
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        # Remove noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        
        # Fill holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_large)
        
        # Smooth edges
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        
        return mask
    
    def _refine_edges(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Refine mask edges using guided filtering or similar techniques.
        """
        # Convert to float for processing
        mask_float = mask.astype(np.float32)
        
        # Apply Gaussian blur for edge softening
        mask_float = cv2.GaussianBlur(mask_float, (5, 5), 1.0)
        
        # Edge-aware smoothing using bilateral filter
        # Use the image to guide the smoothing
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray_norm = gray.astype(np.float32) / 255.0
        
        # Simple edge-preserving filter
        # In a full implementation, this would use guided filtering
        for _ in range(2):
            mask_float = cv2.bilateralFilter(mask_float, 9, 75, 75)
        
        # Ensure mask values are in valid range
        mask_float = np.clip(mask_float, 0, 1)
        
        return mask_float
    
    def save_debug_outputs(self, image: np.ndarray, mask: np.ndarray, output_dir: str):
        """
        Save debug outputs for analysis.
        
        Args:
            image: Original image
            mask: Generated mask
            output_dir: Directory to save debug images
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save original
        cv2.imwrite(os.path.join(output_dir, "01_original.png"), 
                   cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        
        # Save mask
        cv2.imwrite(os.path.join(output_dir, "02_mask.png"), 
                   (mask * 255).astype(np.uint8))
        
        # Save foreground
        mask_3channel = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
        foreground = image * mask_3channel
        cv2.imwrite(os.path.join(output_dir, "03_foreground.png"), 
                   cv2.cvtColor(foreground.astype(np.uint8), cv2.COLOR_RGB2BGR))
        
        logger.info(f"Debug outputs saved to {output_dir}")
