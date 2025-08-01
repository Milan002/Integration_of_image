"""
Final Compositor Module
Advanced composition techniques for seamless integration with shadow generation.
"""

import cv2
import numpy as np
import math
from typing import Dict, Any, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class FinalCompositor:
    """
    Final composition with shadow generation, perspective correction, and advanced blending.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the final compositor.
        
        Args:
            config: Configuration dictionary for composition settings
        """
        self.config = config
        self.blending_method = config.get('blending_method', 'poisson')
        self.shadow_generation = config.get('shadow_generation', True)
        self.perspective_correction = config.get('perspective_correction', True)
        self.edge_feathering = config.get('edge_feathering', True)
        
        logger.info(f"FinalCompositor initialized with blending method: {self.blending_method}")
    
    def create_composite(
        self,
        background_image: np.ndarray,
        person_image: np.ndarray,
        person_mask: np.ndarray,
        lighting_analysis: Dict[str, Any],
        position: Optional[Tuple[int, int]] = None,
        scale_factor: float = 1.0
    ) -> np.ndarray:
        """
        Create the final composite with all effects.
        
        Args:
            background_image: Background scene image
            person_image: Processed person image
            person_mask: Person mask
            lighting_analysis: Lighting analysis results
            position: Optional position to place the person
            scale_factor: Scale factor for the person
            
        Returns:
            Final composite image
        """
        logger.info("Starting final composition")
        
        # Step 1: Prepare person image (scale and position)
        prepared_person, prepared_mask = self._prepare_person_image(
            person_image, person_mask, background_image.shape[:2], position, scale_factor
        )
        
        # Step 2: Generate shadows
        if self.shadow_generation:
            cast_shadow, contact_shadow = self._generate_shadows(
                prepared_person, prepared_mask, lighting_analysis
            )
        else:
            cast_shadow = np.zeros(background_image.shape[:2], dtype=np.float32)
            contact_shadow = np.zeros(background_image.shape[:2], dtype=np.float32)
        
        # Step 3: Apply perspective correction if needed
        if self.perspective_correction:
            prepared_person, prepared_mask = self._apply_perspective_correction(
                prepared_person, prepared_mask, background_image
            )
        
        # Step 4: Edge feathering for smooth boundaries
        if self.edge_feathering:
            prepared_mask = self._apply_edge_feathering(prepared_mask)
        
        # Step 5: Composite all layers
        composite = self._composite_layers(
            background_image, prepared_person, prepared_mask, cast_shadow, contact_shadow
        )
        
        # Step 6: Final post-processing
        final_composite = self._apply_final_post_processing(composite, background_image)
        
        logger.info("Final composition completed")
        return final_composite
    
    def _prepare_person_image(
        self,
        person_image: np.ndarray,
        person_mask: np.ndarray,
        target_shape: Tuple[int, int],
        position: Optional[Tuple[int, int]],
        scale_factor: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare person image by scaling and positioning.
        """
        target_height, target_width = target_shape
        person_height, person_width = person_image.shape[:2]
        
        # Apply scaling
        if scale_factor != 1.0:
            new_width = int(person_width * scale_factor)
            new_height = int(person_height * scale_factor)
            
            person_scaled = cv2.resize(person_image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
            mask_scaled = cv2.resize(person_mask, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        else:
            person_scaled = person_image.copy()
            mask_scaled = person_mask.copy()
            new_width, new_height = person_width, person_height
        
        # Create target-sized images
        prepared_person = np.zeros((target_height, target_width, 3), dtype=np.uint8)
        prepared_mask = np.zeros((target_height, target_width), dtype=np.float32)
        
        # Calculate position
        if position is None:
            # Center the person
            start_x = (target_width - new_width) // 2
            start_y = (target_height - new_height) // 2
        else:
            start_x, start_y = position
        
        # Ensure the person fits within the target image
        start_x = max(0, min(start_x, target_width - new_width))
        start_y = max(0, min(start_y, target_height - new_height))
        end_x = min(start_x + new_width, target_width)
        end_y = min(start_y + new_height, target_height)
        
        # Calculate the region to copy from the scaled person
        copy_width = end_x - start_x
        copy_height = end_y - start_y
        
        # Place the person in the target image
        prepared_person[start_y:end_y, start_x:end_x] = person_scaled[:copy_height, :copy_width]
        prepared_mask[start_y:end_y, start_x:end_x] = mask_scaled[:copy_height, :copy_width]
        
        return prepared_person, prepared_mask
    
    def _generate_shadows(
        self,
        person_image: np.ndarray,
        person_mask: np.ndarray,
        lighting_analysis: Dict[str, Any]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate cast shadows and contact shadows.
        """
        # Generate cast shadow
        cast_shadow = self._generate_cast_shadow(person_mask, lighting_analysis)
        
        # Generate contact shadow
        contact_shadow = self._generate_contact_shadow(person_mask)
        
        return cast_shadow, contact_shadow
    
    def _generate_cast_shadow(
        self,
        person_mask: np.ndarray,
        lighting_analysis: Dict[str, Any]
    ) -> np.ndarray:
        """
        Generate cast shadow based on lighting direction.
        """
        # Get light direction
        light_direction = lighting_analysis.get('primary_light_direction', (0, 0, 1))
        light_x, light_y, light_z = light_direction
        
        # Calculate shadow offset based on light direction
        if light_z > 0.1:  # Avoid division by very small numbers
            shadow_offset_x = int(-light_x / light_z * 50)  # Shadow scale factor
            shadow_offset_y = int(-light_y / light_z * 50)
        else:
            shadow_offset_x, shadow_offset_y = 0, 0
        
        # Create shadow by offsetting the mask
        height, width = person_mask.shape
        shadow_mask = np.zeros_like(person_mask)
        
        # Calculate bounds for the shifted shadow
        if shadow_offset_x >= 0:
            start_x_src, end_x_src = 0, width - shadow_offset_x
            start_x_dst, end_x_dst = shadow_offset_x, width
        else:
            start_x_src, end_x_src = -shadow_offset_x, width
            start_x_dst, end_x_dst = 0, width + shadow_offset_x
        
        if shadow_offset_y >= 0:
            start_y_src, end_y_src = 0, height - shadow_offset_y
            start_y_dst, end_y_dst = shadow_offset_y, height
        else:
            start_y_src, end_y_src = -shadow_offset_y, height
            start_y_dst, end_y_dst = 0, height + shadow_offset_y
        
        # Copy the shifted mask
        if (end_x_src > start_x_src and end_y_src > start_y_src and 
            end_x_dst > start_x_dst and end_y_dst > start_y_dst):
            shadow_mask[start_y_dst:end_y_dst, start_x_dst:end_x_dst] = \
                person_mask[start_y_src:end_y_src, start_x_src:end_x_src]
        
        # Remove overlap with person (shadows don't appear under the person)
        shadow_mask = np.maximum(shadow_mask - person_mask, 0)
        
        # Apply perspective distortion (simple skew)
        if abs(shadow_offset_x) > 0 or abs(shadow_offset_y) > 0:
            shadow_mask = self._apply_shadow_perspective(shadow_mask, shadow_offset_x, shadow_offset_y)
        
        # Blur the shadow for realism
        shadow_softness = lighting_analysis.get('lighting_softness', 0.5)
        blur_size = int(5 + shadow_softness * 10)
        if blur_size % 2 == 0:
            blur_size += 1
        
        shadow_mask = cv2.GaussianBlur(shadow_mask, (blur_size, blur_size), blur_size / 3)
        
        # Adjust shadow strength
        shadow_strength = self._calculate_shadow_strength(lighting_analysis)
        shadow_mask *= shadow_strength
        
        return shadow_mask
    
    def _generate_contact_shadow(self, person_mask: np.ndarray) -> np.ndarray:
        """
        Generate contact shadows where the person meets the ground.
        """
        # Find the bottom edge of the person
        height, width = person_mask.shape
        bottom_edge = np.zeros_like(person_mask)
        
        # Find the lowest point for each column
        for x in range(width):
            column = person_mask[:, x]
            nonzero_indices = np.nonzero(column)[0]
            if len(nonzero_indices) > 0:
                bottom_y = nonzero_indices[-1]
                # Create a small contact shadow at the bottom
                for dy in range(min(5, height - bottom_y)):
                    if bottom_y + dy < height:
                        bottom_edge[bottom_y + dy, x] = column[bottom_y] * (1.0 - dy / 5.0)
        
        # Blur for soft contact shadow
        contact_shadow = cv2.GaussianBlur(bottom_edge, (7, 3), 1.0)
        
        # Reduce intensity
        contact_shadow *= 0.3
        
        return contact_shadow
    
    def _apply_shadow_perspective(
        self,
        shadow_mask: np.ndarray,
        offset_x: int,
        offset_y: int
    ) -> np.ndarray:
        """
        Apply perspective distortion to shadow for realism.
        """
        height, width = shadow_mask.shape
        
        # Create simple perspective transformation
        # This is a simplified approach - a full implementation would use proper 3D projection
        if abs(offset_y) > 10:  # Only apply if there's significant vertical offset
            # Create a slight perspective skew
            skew_factor = offset_y / height * 0.1  # Small skew amount
            
            # Apply perspective transformation
            src_points = np.float32([[0, 0], [width, 0], [0, height], [width, height]])
            dst_points = np.float32([[0, 0], [width, 0], 
                                   [skew_factor * width, height], 
                                   [width + skew_factor * width, height]])
            
            transform_matrix = cv2.getPerspectiveTransform(src_points, dst_points)
            shadow_transformed = cv2.warpPerspective(shadow_mask, transform_matrix, (width, height))
            
            return shadow_transformed
        
        return shadow_mask
    
    def _calculate_shadow_strength(self, lighting_analysis: Dict[str, Any]) -> float:
        """
        Calculate shadow strength based on lighting conditions.
        """
        # Base shadow strength
        base_strength = 0.4
        
        # Adjust based on lighting intensity
        lighting_intensity = lighting_analysis.get('lighting_intensity', 0.5)
        intensity_factor = min(lighting_intensity * 1.5, 1.0)
        
        # Adjust based on shadow sharpness
        shadow_sharpness = lighting_analysis.get('shadow_sharpness', 0.5)
        sharpness_factor = 0.7 + shadow_sharpness * 0.3
        
        # Calculate final strength
        shadow_strength = base_strength * intensity_factor * sharpness_factor
        
        return np.clip(shadow_strength, 0.1, 0.8)
    
    def _apply_perspective_correction(
        self,
        person_image: np.ndarray,
        person_mask: np.ndarray,
        background_image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply perspective correction to match the background viewpoint.
        """
        # This is a simplified implementation
        # In a full system, this would analyze the background perspective and apply appropriate transformation
        
        # For now, apply a subtle perspective adjustment based on position
        height, width = person_image.shape[:2]
        
        # Find person centroid
        moments = cv2.moments(person_mask)
        if moments["m00"] > 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            cx, cy = width // 2, height // 2
        
        # Apply subtle perspective based on position
        bg_height, bg_width = background_image.shape[:2]
        
        # If person is in lower part of image, apply slight perspective
        if cy > bg_height * 0.6:
            perspective_factor = (cy - bg_height * 0.6) / (bg_height * 0.4) * 0.1
            
            # Create perspective transformation
            src_points = np.float32([[0, 0], [width, 0], [0, height], [width, height]])
            dst_points = np.float32([[perspective_factor * width, 0], 
                                   [width - perspective_factor * width, 0],
                                   [0, height], 
                                   [width, height]])
            
            transform_matrix = cv2.getPerspectiveTransform(src_points, dst_points)
            
            person_corrected = cv2.warpPerspective(person_image, transform_matrix, (width, height))
            mask_corrected = cv2.warpPerspective(person_mask, transform_matrix, (width, height))
            
            return person_corrected, mask_corrected
        
        return person_image, person_mask
    
    def _apply_edge_feathering(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply edge feathering to create smooth boundaries.
        """
        # Distance transform for smooth edge falloff
        distance_transform = cv2.distanceTransform((mask > 0.1).astype(np.uint8), 
                                                 cv2.DIST_L2, 3)
        
        # Create feathered mask
        feather_distance = 3.0
        feathered_mask = np.clip(distance_transform / feather_distance, 0, 1)
        
        # Combine with original mask
        final_mask = mask * feathered_mask
        
        # Apply Gaussian blur for additional smoothing
        final_mask = cv2.GaussianBlur(final_mask, (3, 3), 0.5)
        
        return final_mask
    
    def _composite_layers(
        self,
        background: np.ndarray,
        person: np.ndarray,
        person_mask: np.ndarray,
        cast_shadow: np.ndarray,
        contact_shadow: np.ndarray
    ) -> np.ndarray:
        """
        Composite all layers using the selected blending method.
        """
        if self.blending_method == 'poisson':
            return self._poisson_blending(background, person, person_mask, cast_shadow, contact_shadow)
        elif self.blending_method == 'multiband':
            return self._multiband_blending(background, person, person_mask, cast_shadow, contact_shadow)
        else:
            return self._alpha_blending(background, person, person_mask, cast_shadow, contact_shadow)
    
    def _alpha_blending(
        self,
        background: np.ndarray,
        person: np.ndarray,
        person_mask: np.ndarray,
        cast_shadow: np.ndarray,
        contact_shadow: np.ndarray
    ) -> np.ndarray:
        """
        Simple alpha blending composition.
        """
        # Start with background
        composite = background.copy().astype(np.float32)
        
        # Apply cast shadows
        shadow_combined = np.maximum(cast_shadow, contact_shadow)
        shadow_effect = 1.0 - shadow_combined
        for channel in range(3):
            composite[:, :, channel] *= shadow_effect
        
        # Blend person
        person_mask_3channel = np.repeat(person_mask[:, :, np.newaxis], 3, axis=2)
        composite = composite * (1 - person_mask_3channel) + person.astype(np.float32) * person_mask_3channel
        
        return np.clip(composite, 0, 255).astype(np.uint8)
    
    def _poisson_blending(
        self,
        background: np.ndarray,
        person: np.ndarray,
        person_mask: np.ndarray,
        cast_shadow: np.ndarray,
        contact_shadow: np.ndarray
    ) -> np.ndarray:
        """
        Poisson blending for seamless integration.
        """
        # For this implementation, we'll use a simplified version
        # Full Poisson blending requires solving a complex system of equations
        
        # Apply shadows first
        composite = background.copy().astype(np.float32)
        shadow_combined = np.maximum(cast_shadow, contact_shadow)
        shadow_effect = 1.0 - shadow_combined
        for channel in range(3):
            composite[:, :, channel] *= shadow_effect
        
        # Create a smooth blending mask
        blending_mask = cv2.GaussianBlur(person_mask, (5, 5), 1.0)
        
        # Apply gradient-domain blending (simplified)
        for channel in range(3):
            # Calculate gradients
            person_grad_x = cv2.Sobel(person[:, :, channel].astype(np.float32), cv2.CV_32F, 1, 0)
            person_grad_y = cv2.Sobel(person[:, :, channel].astype(np.float32), cv2.CV_32F, 0, 1)
            
            bg_grad_x = cv2.Sobel(composite[:, :, channel], cv2.CV_32F, 1, 0)
            bg_grad_y = cv2.Sobel(composite[:, :, channel], cv2.CV_32F, 0, 1)
            
            # Blend gradients
            mask_grad = cv2.GaussianBlur(blending_mask, (3, 3), 0.5)
            mask_grad_3d = np.repeat(mask_grad[:, :, np.newaxis], 1, axis=2).squeeze()
            
            blended_grad_x = bg_grad_x * (1 - mask_grad_3d) + person_grad_x * mask_grad_3d
            blended_grad_y = bg_grad_y * (1 - mask_grad_3d) + person_grad_y * mask_grad_3d
            
            # Simplified integration (would normally use Poisson solver)
            blended_channel = composite[:, :, channel] * (1 - blending_mask) + person[:, :, channel].astype(np.float32) * blending_mask
            composite[:, :, channel] = blended_channel
        
        return np.clip(composite, 0, 255).astype(np.uint8)
    
    def _multiband_blending(
        self,
        background: np.ndarray,
        person: np.ndarray,
        person_mask: np.ndarray,
        cast_shadow: np.ndarray,
        contact_shadow: np.ndarray
    ) -> np.ndarray:
        """
        Multi-band blending for frequency-domain composition.
        """
        # This is a simplified multi-band blending
        # Apply shadows
        composite = background.copy().astype(np.float32)
        shadow_combined = np.maximum(cast_shadow, contact_shadow)
        shadow_effect = 1.0 - shadow_combined
        for channel in range(3):
            composite[:, :, channel] *= shadow_effect
        
        # Create Laplacian pyramids for multi-scale blending
        levels = 4
        
        # Create mask pyramid
        mask_pyramid = [person_mask]
        for i in range(levels - 1):
            mask_down = cv2.pyrDown(mask_pyramid[i])
            mask_pyramid.append(mask_down)
        
        final_result = composite.copy()
        
        for channel in range(3):
            # Create Laplacian pyramids
            bg_pyramid = self._create_laplacian_pyramid(composite[:, :, channel], levels)
            person_pyramid = self._create_laplacian_pyramid(person[:, :, channel].astype(np.float32), levels)
            
            # Blend pyramids
            blended_pyramid = []
            for i in range(levels):
                # Resize mask to match pyramid level
                if i < len(mask_pyramid):
                    mask_level = mask_pyramid[i]
                else:
                    mask_level = cv2.resize(person_mask, bg_pyramid[i].shape[::-1])
                
                blended_level = bg_pyramid[i] * (1 - mask_level) + person_pyramid[i] * mask_level
                blended_pyramid.append(blended_level)
            
            # Reconstruct from pyramid
            result_channel = self._reconstruct_from_laplacian_pyramid(blended_pyramid)
            
            # Resize to match original if needed
            if result_channel.shape != final_result[:, :, channel].shape:
                result_channel = cv2.resize(result_channel, final_result.shape[1::-1])
            
            final_result[:, :, channel] = result_channel
        
        return np.clip(final_result, 0, 255).astype(np.uint8)
    
    def _create_laplacian_pyramid(self, image: np.ndarray, levels: int) -> list:
        """
        Create Laplacian pyramid for multi-band blending.
        """
        gaussian_pyramid = [image.copy()]
        
        # Create Gaussian pyramid
        for i in range(levels - 1):
            down = cv2.pyrDown(gaussian_pyramid[i])
            gaussian_pyramid.append(down)
        
        # Create Laplacian pyramid
        laplacian_pyramid = []
        for i in range(levels - 1):
            up = cv2.pyrUp(gaussian_pyramid[i + 1])
            # Ensure sizes match
            if up.shape != gaussian_pyramid[i].shape:
                up = cv2.resize(up, gaussian_pyramid[i].shape[::-1])
            laplacian = gaussian_pyramid[i] - up
            laplacian_pyramid.append(laplacian)
        
        # Add the smallest Gaussian level
        laplacian_pyramid.append(gaussian_pyramid[-1])
        
        return laplacian_pyramid
    
    def _reconstruct_from_laplacian_pyramid(self, pyramid: list) -> np.ndarray:
        """
        Reconstruct image from Laplacian pyramid.
        """
        result = pyramid[-1].copy()
        
        for i in range(len(pyramid) - 2, -1, -1):
            up = cv2.pyrUp(result)
            if up.shape != pyramid[i].shape:
                up = cv2.resize(up, pyramid[i].shape[::-1])
            result = up + pyramid[i]
        
        return result
    
    def _apply_final_post_processing(self, composite: np.ndarray, background: np.ndarray) -> np.ndarray:
        """
        Apply final post-processing for quality enhancement.
        """
        # Noise matching
        composite_with_noise = self._match_noise(composite, background)
        
        # Final color adjustment
        final_result = self._final_color_adjustment(composite_with_noise, background)
        
        # Sharpening
        sharpened = self._apply_sharpening(final_result)
        
        return sharpened
    
    def _match_noise(self, composite: np.ndarray, background: np.ndarray) -> np.ndarray:
        """
        Match noise characteristics between composite and background.
        """
        # Estimate noise level in background
        gray_bg = cv2.cvtColor(background, cv2.COLOR_RGB2GRAY)
        blur_bg = cv2.GaussianBlur(gray_bg, (5, 5), 1.0)
        noise_bg = gray_bg.astype(np.float32) - blur_bg.astype(np.float32)
        noise_std = np.std(noise_bg)
        
        # Add similar noise to composite
        gray_comp = cv2.cvtColor(composite, cv2.COLOR_RGB2GRAY)
        blur_comp = cv2.GaussianBlur(gray_comp, (5, 5), 1.0)
        noise_comp = gray_comp.astype(np.float32) - blur_comp.astype(np.float32)
        comp_noise_std = np.std(noise_comp)
        
        if comp_noise_std > 0:
            # Adjust noise level
            noise_factor = noise_std / comp_noise_std * 0.3  # Reduced factor
            height, width = composite.shape[:2]
            noise = np.random.normal(0, noise_factor, (height, width, 3))
            
            result = composite.astype(np.float32) + noise
            result = np.clip(result, 0, 255)
            
            return result.astype(np.uint8)
        
        return composite
    
    def _final_color_adjustment(self, composite: np.ndarray, background: np.ndarray) -> np.ndarray:
        """
        Final global color adjustment for cohesion.
        """
        # Subtle color balance adjustment
        comp_mean = np.mean(composite, axis=(0, 1))
        bg_mean = np.mean(background, axis=(0, 1))
        
        # Apply subtle adjustment
        adjustment = (bg_mean - comp_mean) * 0.1
        
        result = composite.astype(np.float32)
        result += adjustment
        result = np.clip(result, 0, 255)
        
        return result.astype(np.uint8)
    
    def _apply_sharpening(self, image: np.ndarray) -> np.ndarray:
        """
        Apply subtle sharpening to enhance final quality.
        """
        # Create sharpening kernel
        kernel = np.array([[-0.1, -0.1, -0.1],
                          [-0.1,  1.8, -0.1],
                          [-0.1, -0.1, -0.1]])
        
        # Apply with reduced intensity
        sharpened = cv2.filter2D(image, -1, kernel)
        
        # Blend with original for subtle effect
        result = cv2.addWeighted(image, 0.7, sharpened, 0.3, 0)
        
        return result
