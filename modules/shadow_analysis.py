"""
Shadow Analysis Module
Advanced shadow detection and classification for both hard and soft shadows.
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple
import logging
from scipy import ndimage
from skimage import filters, morphology, measure

logger = logging.getLogger(__name__)

class ShadowAnalyzer:
    """
    Comprehensive shadow analysis including detection, classification, and strength measurement.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the shadow analyzer.
        
        Args:
            config: Configuration dictionary for shadow analysis settings
        """
        self.config = config
        self.method = config.get('method', 'hybrid')
        self.hard_shadow_threshold = config.get('hard_shadow_threshold', 30)
        self.soft_shadow_threshold = config.get('soft_shadow_threshold', 15)
        self.morphology_kernel_size = config.get('morphology_kernel_size', 5)
        
        logger.info(f"ShadowAnalyzer initialized with method: {self.method}")
    
    def analyze_shadows(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Comprehensive shadow analysis of the background image.
        
        Args:
            image: Input background image as numpy array (RGB format)
            
        Returns:
            Dictionary containing shadow analysis results
        """
        logger.info("Starting shadow analysis")
        
        # Convert to different color spaces for analysis
        lab_image = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect hard shadows
        hard_shadows = self._detect_hard_shadows(image, lab_image, gray_image)
        
        # Detect soft shadows
        soft_shadows = self._detect_soft_shadows(image, lab_image, hsv_image)
        
        # Analyze shadow strength
        shadow_strength = self._analyze_shadow_strength(image, hard_shadows, soft_shadows)
        
        # Detect shadow boundaries
        shadow_boundaries = self._detect_shadow_boundaries(hard_shadows, soft_shadows)
        
        # Classify shadow types
        shadow_classification = self._classify_shadows(hard_shadows, soft_shadows, image)
        
        results = {
            'hard_shadows': hard_shadows,
            'soft_shadows': soft_shadows,
            'shadow_strength': shadow_strength,
            'shadow_boundaries': shadow_boundaries,
            'shadow_classification': shadow_classification,
            'combined_shadows': np.maximum(hard_shadows, soft_shadows * 0.7),
            'shadow_statistics': self._calculate_shadow_statistics(hard_shadows, soft_shadows)
        }
        
        logger.info("Shadow analysis completed")
        return results
    
    def _detect_hard_shadows(self, image: np.ndarray, lab_image: np.ndarray, 
                           gray_image: np.ndarray) -> np.ndarray:
        """
        Detect hard shadows using edge detection and contrast analysis.
        """
        # Use L channel from LAB color space for better shadow detection
        l_channel = lab_image[:, :, 0]
        
        # Edge detection to find sharp transitions
        edges = cv2.Canny(l_channel, 50, 150)
        
        # Morphological operations to connect edge fragments
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Find contours and analyze them
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create hard shadow mask
        hard_shadow_mask = np.zeros(gray_image.shape, dtype=np.float32)
        
        for contour in contours:
            # Check if contour could be a shadow boundary
            area = cv2.contourArea(contour)
            if area > 100:  # Minimum area threshold
                # Create mask for this contour
                temp_mask = np.zeros(gray_image.shape, dtype=np.uint8)
                cv2.fillPoly(temp_mask, [contour], 255)
                
                # Check contrast across the boundary
                mean_inside = np.mean(l_channel[temp_mask > 0])
                
                # Create dilated mask to get outside region
                kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
                dilated_mask = cv2.dilate(temp_mask, kernel_dilate)
                outside_mask = dilated_mask - temp_mask
                
                if np.sum(outside_mask > 0) > 0:
                    mean_outside = np.mean(l_channel[outside_mask > 0])
                    
                    # If inside is significantly darker, it's likely a shadow
                    if mean_outside - mean_inside > self.hard_shadow_threshold:
                        hard_shadow_mask[temp_mask > 0] = 1.0
        
        # Apply morphological closing to fill gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                         (self.morphology_kernel_size, self.morphology_kernel_size))
        hard_shadow_mask = cv2.morphologyEx(hard_shadow_mask, cv2.MORPH_CLOSE, kernel)
        
        return hard_shadow_mask
    
    def _detect_soft_shadows(self, image: np.ndarray, lab_image: np.ndarray, 
                           hsv_image: np.ndarray) -> np.ndarray:
        """
        Detect soft shadows using gradient analysis and texture features.
        """
        # Use L channel for luminance analysis
        l_channel = lab_image[:, :, 0].astype(np.float32)
        
        # Calculate gradients
        grad_x = cv2.Sobel(l_channel, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(l_channel, cv2.CV_32F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Smooth gradient for soft shadow detection
        gradient_smooth = cv2.GaussianBlur(gradient_magnitude, (15, 15), 5)
        
        # Detect regions with low gradients (potential soft shadows)
        low_gradient_mask = gradient_smooth < np.percentile(gradient_smooth, 30)
        
        # Use luminance to identify darker regions
        l_normalized = l_channel / 100.0  # LAB L channel is 0-100
        dark_regions = l_normalized < np.mean(l_normalized) - 0.1
        
        # Combine gradient and luminance information
        soft_shadow_candidates = low_gradient_mask & dark_regions
        
        # Use saturation from HSV to refine detection
        # Shadows often have lower saturation
        s_channel = hsv_image[:, :, 1] / 255.0
        low_saturation = s_channel < np.mean(s_channel) - 0.05
        
        # Combine all criteria
        soft_shadows = soft_shadow_candidates & low_saturation
        
        # Convert to float and apply morphological operations
        soft_shadow_mask = soft_shadows.astype(np.float32)
        
        # Smooth the mask
        soft_shadow_mask = cv2.GaussianBlur(soft_shadow_mask, (7, 7), 2)
        
        # Apply threshold to create final mask
        soft_shadow_mask = (soft_shadow_mask > 0.3).astype(np.float32)
        
        return soft_shadow_mask
    
    def _analyze_shadow_strength(self, image: np.ndarray, hard_shadows: np.ndarray, 
                               soft_shadows: np.ndarray) -> Dict[str, float]:
        """
        Analyze the strength and opacity of detected shadows.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Calculate average intensity in shadow regions
        hard_shadow_intensity = np.mean(gray[hard_shadows > 0.5]) if np.any(hard_shadows > 0.5) else 0
        soft_shadow_intensity = np.mean(gray[soft_shadows > 0.5]) if np.any(soft_shadows > 0.5) else 0
        
        # Calculate average intensity in non-shadow regions
        non_shadow_mask = (hard_shadows < 0.1) & (soft_shadows < 0.1)
        non_shadow_intensity = np.mean(gray[non_shadow_mask]) if np.any(non_shadow_mask) else 128
        
        # Calculate shadow strength as relative intensity difference
        hard_shadow_strength = (non_shadow_intensity - hard_shadow_intensity) / non_shadow_intensity if non_shadow_intensity > 0 else 0
        soft_shadow_strength = (non_shadow_intensity - soft_shadow_intensity) / non_shadow_intensity if non_shadow_intensity > 0 else 0
        
        return {
            'hard_shadow_strength': float(hard_shadow_strength),
            'soft_shadow_strength': float(soft_shadow_strength),
            'average_shadow_strength': float((hard_shadow_strength + soft_shadow_strength) / 2),
            'shadow_contrast_ratio': float(non_shadow_intensity / max(soft_shadow_intensity, 1))
        }
    
    def _detect_shadow_boundaries(self, hard_shadows: np.ndarray, 
                                soft_shadows: np.ndarray) -> np.ndarray:
        """
        Detect boundaries between shadow and non-shadow regions.
        """
        # Combine shadow masks
        combined_shadows = np.maximum(hard_shadows, soft_shadows)
        
        # Apply Gaussian blur to smooth boundaries
        blurred_shadows = cv2.GaussianBlur(combined_shadows, (5, 5), 1)
        
        # Calculate gradient to find boundaries
        grad_x = cv2.Sobel(blurred_shadows, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred_shadows, cv2.CV_32F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Threshold to get boundary mask
        boundary_mask = gradient_magnitude > np.percentile(gradient_magnitude, 85)
        
        return boundary_mask.astype(np.float32)
    
    def _classify_shadows(self, hard_shadows: np.ndarray, soft_shadows: np.ndarray, 
                        image: np.ndarray) -> Dict[str, Any]:
        """
        Classify shadows by type and characteristics.
        """
        # Calculate shadow area percentages
        total_pixels = hard_shadows.size
        hard_shadow_area = np.sum(hard_shadows > 0.5) / total_pixels
        soft_shadow_area = np.sum(soft_shadows > 0.5) / total_pixels
        total_shadow_area = hard_shadow_area + soft_shadow_area
        
        # Determine dominant shadow type
        if hard_shadow_area > soft_shadow_area:
            dominant_type = "hard"
        elif soft_shadow_area > hard_shadow_area:
            dominant_type = "soft"
        else:
            dominant_type = "mixed"
        
        # Classify shadow distribution
        if total_shadow_area < 0.1:
            distribution = "sparse"
        elif total_shadow_area < 0.3:
            distribution = "moderate"
        else:
            distribution = "extensive"
        
        return {
            'dominant_type': dominant_type,
            'distribution': distribution,
            'hard_shadow_percentage': float(hard_shadow_area * 100),
            'soft_shadow_percentage': float(soft_shadow_area * 100),
            'total_shadow_percentage': float(total_shadow_area * 100)
        }
    
    def _calculate_shadow_statistics(self, hard_shadows: np.ndarray, 
                                   soft_shadows: np.ndarray) -> Dict[str, float]:
        """
        Calculate statistical measures of shadow distribution.
        """
        # Connected component analysis
        hard_labels = measure.label(hard_shadows > 0.5)
        soft_labels = measure.label(soft_shadows > 0.5)
        
        hard_regions = measure.regionprops(hard_labels)
        soft_regions = measure.regionprops(soft_labels)
        
        # Calculate statistics
        hard_count = len(hard_regions)
        soft_count = len(soft_regions)
        
        # Average region sizes
        hard_avg_size = np.mean([region.area for region in hard_regions]) if hard_regions else 0
        soft_avg_size = np.mean([region.area for region in soft_regions]) if soft_regions else 0
        
        return {
            'hard_shadow_regions': hard_count,
            'soft_shadow_regions': soft_count,
            'average_hard_shadow_size': float(hard_avg_size),
            'average_soft_shadow_size': float(soft_avg_size),
            'shadow_fragmentation': float((hard_count + soft_count) / max(hard_avg_size + soft_avg_size, 1))
        }
    
    def visualize_shadows(self, image: np.ndarray, shadow_analysis: Dict[str, Any], 
                         output_path: str = None) -> np.ndarray:
        """
        Create a visualization of detected shadows.
        
        Args:
            image: Original image
            shadow_analysis: Results from analyze_shadows()
            output_path: Optional path to save the visualization
            
        Returns:
            Visualization image
        """
        # Create visualization
        vis_image = image.copy()
        
        # Overlay hard shadows in red
        hard_shadow_overlay = np.zeros_like(image)
        hard_shadow_overlay[:, :, 0] = shadow_analysis['hard_shadows'] * 255
        vis_image = cv2.addWeighted(vis_image, 0.7, hard_shadow_overlay, 0.3, 0)
        
        # Overlay soft shadows in blue
        soft_shadow_overlay = np.zeros_like(image)
        soft_shadow_overlay[:, :, 2] = shadow_analysis['soft_shadows'] * 255
        vis_image = cv2.addWeighted(vis_image, 0.8, soft_shadow_overlay, 0.2, 0)
        
        # Add boundary lines in yellow
        boundaries = shadow_analysis['shadow_boundaries']
        boundary_overlay = np.zeros_like(image)
        boundary_overlay[boundaries > 0] = [255, 255, 0]
        vis_image = cv2.addWeighted(vis_image, 0.9, boundary_overlay, 0.1, 0)
        
        if output_path:
            cv2.imwrite(output_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
        
        return vis_image
