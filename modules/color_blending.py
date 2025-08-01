"""
Color Blending Module
Advanced color matching, relighting, and blending for photorealistic integration.
"""

import cv2
import numpy as np
import math
from typing import Dict, Any, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class ColorBlender:
    """
    Comprehensive color blending including color matching, relighting, and atmospheric effects.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the color blender.
        
        Args:
            config: Configuration dictionary for color blending settings
        """
        self.config = config
        self.technique = config.get('technique', 'advanced_blend')
        self.color_matching_method = config.get('color_matching_method', 'histogram_matching')
        self.relighting_strength = config.get('relighting_strength', 0.8)
        self.atmospheric_effect_strength = config.get('atmospheric_effect_strength', 0.3)
        
        logger.info(f"ColorBlender initialized with technique: {self.technique}")
    
    def blend_colors_and_lighting(
        self,
        person_foreground: np.ndarray,
        person_mask: np.ndarray,
        background_image: np.ndarray,
        lighting_analysis: Dict[str, Any]
    ) -> np.ndarray:
        """
        Perform comprehensive color matching and relighting of the person.
        
        Args:
            person_foreground: Person image with background removed
            person_mask: Binary mask of the person
            background_image: Background scene image
            lighting_analysis: Results from lighting estimation
            
        Returns:
            Color-matched and relit person image
        """
        logger.info("Starting color blending and relighting process")
        
        # Step 1: Color temperature adjustment
        temp_adjusted_person = self._adjust_color_temperature(
            person_foreground, 
            lighting_analysis.get('color_temperature', 5500)
        )
        
        # Step 2: Histogram matching for color consistency
        color_matched_person = self._match_colors(temp_adjusted_person, background_image, person_mask)
        
        # Step 3: Apply relighting based on scene lighting
        relit_person = self._apply_relighting(
            color_matched_person, 
            person_mask, 
            lighting_analysis
        )
        
        # Step 4: Apply atmospheric effects
        atmospheric_person = self._apply_atmospheric_effects(
            relit_person, 
            person_mask, 
            background_image, 
            lighting_analysis
        )
        
        # Step 5: Final color grading for cohesion
        final_person = self._apply_final_color_grading(
            atmospheric_person, 
            background_image, 
            person_mask
        )
        
        logger.info("Color blending and relighting completed")
        return final_person
    
    def _adjust_color_temperature(self, image: np.ndarray, target_temperature: float) -> np.ndarray:
        """
        Adjust color temperature to match the scene lighting.
        """
        # Convert to LAB color space for better color temperature control
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
        
        # Calculate adjustment based on target temperature
        # Higher temperature (cooler) -> more blue, less red
        # Lower temperature (warmer) -> more red, less blue
        
        temp_factor = (target_temperature - 5500) / 2000.0  # Normalize around daylight
        temp_factor = np.clip(temp_factor, -1.0, 1.0)
        
        # Adjust A and B channels
        lab[:, :, 1] -= temp_factor * 10  # A channel (green-red)
        lab[:, :, 2] -= temp_factor * 15  # B channel (blue-yellow)
        
        # Convert back to RGB
        lab = np.clip(lab, 0, 255)
        adjusted_image = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
        
        return adjusted_image
    
    def _match_colors(self, person_image: np.ndarray, background_image: np.ndarray, 
                     person_mask: np.ndarray) -> np.ndarray:
        """
        Match colors between person and background using histogram matching.
        """
        if self.color_matching_method == 'histogram_matching':
            return self._histogram_matching(person_image, background_image, person_mask)
        elif self.color_matching_method == 'mean_variance_matching':
            return self._mean_variance_matching(person_image, background_image, person_mask)
        else:
            logger.warning(f"Unknown color matching method: {self.color_matching_method}")
            return person_image
    
    def _histogram_matching(self, person_image: np.ndarray, background_image: np.ndarray,
                          person_mask: np.ndarray) -> np.ndarray:
        """
        Match histogram of person to background for color consistency.
        """
        matched_image = person_image.copy()
        
        # Process each color channel separately
        for channel in range(3):
            person_channel = person_image[:, :, channel][person_mask > 0.1]
            background_channel = background_image[:, :, channel].flatten()
            
            if len(person_channel) > 0:
                # Calculate histograms
                person_hist, person_bins = np.histogram(person_channel, 256, [0, 256])
                background_hist, background_bins = np.histogram(background_channel, 256, [0, 256])
                
                # Calculate cumulative distribution functions
                person_cdf = np.cumsum(person_hist).astype(np.float32)
                background_cdf = np.cumsum(background_hist).astype(np.float32)
                
                # Normalize CDFs
                person_cdf /= person_cdf[-1]
                background_cdf /= background_cdf[-1]
                
                # Create lookup table for histogram matching
                lookup_table = np.zeros(256, dtype=np.uint8)
                
                for i in range(256):
                    # Find closest value in background CDF
                    closest_idx = np.argmin(np.abs(background_cdf - person_cdf[i]))
                    lookup_table[i] = closest_idx
                
                # Apply lookup table to person image
                matched_channel = cv2.LUT(person_image[:, :, channel], lookup_table)
                matched_image[:, :, channel] = matched_channel
        
        # Blend original and matched based on mask
        mask_3channel = np.repeat(person_mask[:, :, np.newaxis], 3, axis=2)
        result = person_image * (1 - mask_3channel) + matched_image * mask_3channel
        
        return result.astype(np.uint8)
    
    def _mean_variance_matching(self, person_image: np.ndarray, background_image: np.ndarray,
                              person_mask: np.ndarray) -> np.ndarray:
        """
        Match mean and variance of person colors to background.
        """
        matched_image = person_image.copy().astype(np.float32)
        
        for channel in range(3):
            person_pixels = person_image[:, :, channel][person_mask > 0.1].astype(np.float32)
            background_pixels = background_image[:, :, channel].astype(np.float32)
            
            if len(person_pixels) > 0:
                # Calculate statistics
                person_mean = np.mean(person_pixels)
                person_std = np.std(person_pixels)
                background_mean = np.mean(background_pixels)
                background_std = np.std(background_pixels)
                
                # Avoid division by zero
                if person_std > 0:
                    # Apply transformation
                    channel_data = matched_image[:, :, channel]
                    channel_data = (channel_data - person_mean) * (background_std / person_std) + background_mean
                    matched_image[:, :, channel] = channel_data
        
        # Blend and clip values
        mask_3channel = np.repeat(person_mask[:, :, np.newaxis], 3, axis=2)
        result = person_image.astype(np.float32) * (1 - mask_3channel) + matched_image * mask_3channel
        result = np.clip(result, 0, 255)
        
        return result.astype(np.uint8)
    
    def _apply_relighting(self, person_image: np.ndarray, person_mask: np.ndarray,
                         lighting_analysis: Dict[str, Any]) -> np.ndarray:
        """
        Apply relighting based on scene lighting analysis.
        """
        # Get lighting direction
        light_direction = lighting_analysis.get('primary_light_direction', (0, 0, 1))
        lighting_intensity = lighting_analysis.get('lighting_intensity', 0.5)
        
        # Create simple normal map for the person (simplified approach)
        normal_map = self._estimate_person_normals(person_image, person_mask)
        
        # Calculate lighting effect
        lighting_effect = self._calculate_lighting_effect(normal_map, light_direction, lighting_intensity)
        
        # Apply lighting to the person image
        relit_image = self._apply_lighting_effect(person_image, lighting_effect, person_mask)
        
        return relit_image
    
    def _estimate_person_normals(self, person_image: np.ndarray, person_mask: np.ndarray) -> np.ndarray:
        """
        Estimate surface normals for the person (simplified approach).
        """
        # Convert to grayscale for depth estimation
        gray = cv2.cvtColor(person_image, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur to smooth
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        
        # Calculate gradients
        grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        
        # Estimate normals (simplified)
        # In a full implementation, this would use more sophisticated methods
        normal_x = -grad_x / 255.0
        normal_y = -grad_y / 255.0
        normal_z = np.ones_like(normal_x) * 0.8  # Assume mostly facing forward
        
        # Normalize normal vectors
        norm = np.sqrt(normal_x**2 + normal_y**2 + normal_z**2)
        norm = np.maximum(norm, 1e-6)  # Avoid division by zero
        
        normal_x /= norm
        normal_y /= norm
        normal_z /= norm
        
        # Stack into normal map
        normal_map = np.stack([normal_x, normal_y, normal_z], axis=2)
        
        # Apply mask
        mask_3channel = np.repeat(person_mask[:, :, np.newaxis], 3, axis=2)
        normal_map *= mask_3channel
        
        return normal_map
    
    def _calculate_lighting_effect(self, normal_map: np.ndarray, light_direction: Tuple[float, float, float],
                                 lighting_intensity: float) -> np.ndarray:
        """
        Calculate lighting effect based on normals and light direction.
        """
        light_x, light_y, light_z = light_direction
        
        # Calculate dot product between normals and light direction
        dot_product = (normal_map[:, :, 0] * light_x + 
                      normal_map[:, :, 1] * light_y + 
                      normal_map[:, :, 2] * light_z)
        
        # Clamp to positive values (surfaces facing the light)
        dot_product = np.maximum(dot_product, 0.1)  # Minimum ambient lighting
        
        # Apply lighting intensity
        lighting_effect = dot_product * lighting_intensity
        
        # Add ambient lighting
        ambient_level = 0.3
        lighting_effect = lighting_effect * (1 - ambient_level) + ambient_level
        
        return lighting_effect
    
    def _apply_lighting_effect(self, person_image: np.ndarray, lighting_effect: np.ndarray,
                             person_mask: np.ndarray) -> np.ndarray:
        """
        Apply calculated lighting effect to the person image.
        """
        # Convert to float for processing
        image_float = person_image.astype(np.float32)
        
        # Apply lighting effect to each channel
        lighting_3channel = np.repeat(lighting_effect[:, :, np.newaxis], 3, axis=2)
        lit_image = image_float * lighting_3channel
        
        # Blend with original based on relighting strength
        strength = self.relighting_strength
        blended_image = image_float * (1 - strength) + lit_image * strength
        
        # Apply mask and convert back
        mask_3channel = np.repeat(person_mask[:, :, np.newaxis], 3, axis=2)
        result = person_image.astype(np.float32) * (1 - mask_3channel) + blended_image * mask_3channel
        result = np.clip(result, 0, 255)
        
        return result.astype(np.uint8)
    
    def _apply_atmospheric_effects(self, person_image: np.ndarray, person_mask: np.ndarray,
                                 background_image: np.ndarray, lighting_analysis: Dict[str, Any]) -> np.ndarray:
        """
        Apply atmospheric perspective and depth-based effects.
        """
        # Estimate depth based on position in image (simplified)
        depth_factor = self._estimate_depth_factor(person_mask)
        
        # Apply atmospheric haze effect
        haze_effect = self._calculate_atmospheric_haze(background_image, depth_factor)
        
        # Apply the effect
        atmospheric_image = self._blend_atmospheric_effect(person_image, haze_effect, person_mask)
        
        return atmospheric_image
    
    def _estimate_depth_factor(self, person_mask: np.ndarray) -> float:
        """
        Estimate depth factor based on person position and size.
        """
        # Find the centroid of the person
        moments = cv2.moments(person_mask)
        if moments["m00"] > 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            height, width = person_mask.shape
            cx, cy = width // 2, height // 2
        
        # Calculate depth based on vertical position (higher = farther)
        height = person_mask.shape[0]
        depth_factor = 1.0 - (cy / height)  # 0 = near, 1 = far
        
        # Clamp to reasonable range
        depth_factor = np.clip(depth_factor, 0.0, 0.8)
        
        return depth_factor
    
    def _calculate_atmospheric_haze(self, background_image: np.ndarray, depth_factor: float) -> np.ndarray:
        """
        Calculate atmospheric haze effect based on background and depth.
        """
        # Calculate average background color (atmospheric color)
        avg_color = np.mean(background_image, axis=(0, 1))
        
        # Create haze effect (blend toward atmospheric color)
        haze_strength = depth_factor * self.atmospheric_effect_strength
        
        return avg_color, haze_strength
    
    def _blend_atmospheric_effect(self, person_image: np.ndarray, haze_effect: Tuple,
                                person_mask: np.ndarray) -> np.ndarray:
        """
        Blend atmospheric effect with the person image.
        """
        atmospheric_color, haze_strength = haze_effect
        
        # Create atmospheric overlay
        overlay = np.full_like(person_image, atmospheric_color, dtype=np.float32)
        
        # Blend with original image
        image_float = person_image.astype(np.float32)
        atmospheric_image = image_float * (1 - haze_strength) + overlay * haze_strength
        
        # Apply mask
        mask_3channel = np.repeat(person_mask[:, :, np.newaxis], 3, axis=2)
        result = person_image.astype(np.float32) * (1 - mask_3channel) + atmospheric_image * mask_3channel
        result = np.clip(result, 0, 255)
        
        return result.astype(np.uint8)
    
    def _apply_final_color_grading(self, person_image: np.ndarray, background_image: np.ndarray,
                                 person_mask: np.ndarray) -> np.ndarray:
        """
        Apply final color grading for overall cohesion.
        """
        # Calculate global color statistics
        bg_mean = np.mean(background_image, axis=(0, 1))
        bg_std = np.std(background_image, axis=(0, 1))
        
        person_pixels = person_image[person_mask > 0.1]
        if len(person_pixels) > 0:
            person_mean = np.mean(person_pixels, axis=0)
            person_std = np.std(person_pixels, axis=0)
            
            # Apply subtle adjustment toward background characteristics
            adjustment_strength = 0.2
            
            person_float = person_image.astype(np.float32)
            
            for channel in range(3):
                if person_std[channel] > 0:
                    # Adjust contrast and brightness slightly
                    channel_data = person_float[:, :, channel]
                    
                    # Normalize
                    normalized = (channel_data - person_mean[channel]) / person_std[channel]
                    
                    # Apply background characteristics
                    adjusted = normalized * bg_std[channel] + bg_mean[channel]
                    
                    # Blend with original
                    person_float[:, :, channel] = (channel_data * (1 - adjustment_strength) + 
                                                 adjusted * adjustment_strength)
            
            # Apply mask and convert
            mask_3channel = np.repeat(person_mask[:, :, np.newaxis], 3, axis=2)
            result = person_image.astype(np.float32) * (1 - mask_3channel) + person_float * mask_3channel
            result = np.clip(result, 0, 255)
            
            return result.astype(np.uint8)
        
        return person_image
    
    def apply_color_correction(self, image: np.ndarray, correction_params: Dict[str, float]) -> np.ndarray:
        """
        Apply manual color correction based on parameters.
        
        Args:
            image: Input image
            correction_params: Dictionary with correction parameters
                             (brightness, contrast, saturation, hue_shift, etc.)
        """
        corrected = image.copy().astype(np.float32)
        
        # Apply brightness adjustment
        if 'brightness' in correction_params:
            corrected += correction_params['brightness']
        
        # Apply contrast adjustment
        if 'contrast' in correction_params:
            corrected = (corrected - 128) * correction_params['contrast'] + 128
        
        # Apply saturation adjustment
        if 'saturation' in correction_params:
            hsv = cv2.cvtColor(corrected.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 1] *= correction_params['saturation']
            corrected = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
        
        # Clip values and convert back
        corrected = np.clip(corrected, 0, 255)
        return corrected.astype(np.uint8)
    
    def create_debug_visualization(self, original: np.ndarray, processed: np.ndarray,
                                 mask: np.ndarray, output_path: str = None) -> np.ndarray:
        """
        Create a side-by-side visualization of original vs processed person.
        """
        # Create side-by-side comparison
        height, width = original.shape[:2]
        comparison = np.zeros((height, width * 2, 3), dtype=np.uint8)
        
        # Left side: original
        comparison[:, :width] = original
        
        # Right side: processed
        comparison[:, width:] = processed
        
        # Add dividing line
        comparison[:, width-1:width+1] = [255, 255, 255]
        
        if output_path:
            cv2.imwrite(output_path, cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
        
        return comparison
