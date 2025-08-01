"""
Lighting Estimation Module
Advanced lighting direction estimation for both outdoor and indoor scenes.
"""

import cv2
import numpy as np
import math
from typing import Dict, Any, Tuple, List, Optional
import logging

logger = logging.getLogger(__name__)

class LightingEstimator:
    """
    Comprehensive lighting estimation including direction, intensity, and type analysis.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the lighting estimator.
        
        Args:
            config: Configuration dictionary for lighting estimation settings
        """
        self.config = config
        self.method = config.get('method', 'shadow_based')
        self.min_shadow_area = config.get('min_shadow_area', 100)
        self.shadow_length_threshold = config.get('shadow_length_threshold', 50)
        
        logger.info(f"LightingEstimator initialized with method: {self.method}")
    
    def estimate_lighting(self, image: np.ndarray, shadow_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Estimate lighting conditions from the background image and shadow analysis.
        
        Args:
            image: Input background image as numpy array (RGB format)
            shadow_analysis: Results from shadow analysis
            
        Returns:
            Dictionary containing lighting analysis results
        """
        logger.info("Starting lighting estimation")
        
        # Detect scene type (indoor/outdoor)
        scene_type = self._detect_scene_type(image)
        
        if scene_type == 'outdoor':
            lighting_result = self._estimate_outdoor_lighting(image, shadow_analysis)
        else:
            lighting_result = self._estimate_indoor_lighting(image, shadow_analysis)
        
        # Add common lighting characteristics
        lighting_result.update({
            'scene_type': scene_type,
            'ambient_light_level': self._estimate_ambient_light(image),
            'color_temperature': self._estimate_color_temperature(image),
            'lighting_uniformity': self._estimate_lighting_uniformity(image),
            'dominant_light_color': self._estimate_dominant_light_color(image)
        })
        
        logger.info(f"Lighting estimation completed for {scene_type} scene")
        return lighting_result
    
    def _detect_scene_type(self, image: np.ndarray) -> str:
        """
        Detect if the scene is indoor or outdoor based on image characteristics.
        """
        # Convert to HSV for better analysis
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Analyze color distribution
        # Outdoor scenes typically have more blue/green (sky/vegetation)
        blue_green_ratio = np.sum((hsv[:, :, 0] >= 60) & (hsv[:, :, 0] <= 120)) / hsv.shape[0] / hsv.shape[1]
        
        # Analyze brightness distribution
        brightness = np.mean(hsv[:, :, 2])
        
        # Analyze saturation
        saturation = np.mean(hsv[:, :, 1])
        
        # Simple heuristic for scene classification
        if blue_green_ratio > 0.3 and brightness > 100 and saturation > 50:
            return 'outdoor'
        else:
            return 'indoor'
    
    def _estimate_outdoor_lighting(self, image: np.ndarray, shadow_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Estimate lighting for outdoor scenes using shadow analysis.
        """
        # Get shadow information
        hard_shadows = shadow_analysis['hard_shadows']
        soft_shadows = shadow_analysis['soft_shadows']
        
        # Find the most prominent shadow for direction estimation
        shadow_direction = self._calculate_shadow_direction(hard_shadows, soft_shadows)
        
        # Calculate 3D light direction from shadow analysis
        light_direction_3d = self._calculate_3d_light_direction(shadow_direction, shadow_analysis)
        
        # Estimate sun position
        sun_elevation, sun_azimuth = self._estimate_sun_position(light_direction_3d)
        
        # Estimate lighting intensity
        lighting_intensity = self._estimate_lighting_intensity(image, shadow_analysis)
        
        return {
            'lighting_type': 'directional',  # Sun is directional
            'primary_light_direction': light_direction_3d,
            'sun_elevation': sun_elevation,
            'sun_azimuth': sun_azimuth,
            'shadow_direction': shadow_direction,
            'lighting_intensity': lighting_intensity,
            'shadow_sharpness': self._calculate_shadow_sharpness(shadow_analysis),
            'estimated_time_of_day': self._estimate_time_of_day(sun_elevation, lighting_intensity)
        }
    
    def _estimate_indoor_lighting(self, image: np.ndarray, shadow_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Estimate lighting for indoor scenes with multiple light sources.
        """
        # Detect light sources in the image
        light_sources = self._detect_light_sources(image)
        
        # Estimate dominant lighting direction
        if light_sources:
            dominant_direction = self._estimate_dominant_light_direction(image, light_sources)
        else:
            # Fallback to shadow-based estimation
            shadow_direction = self._calculate_shadow_direction(
                shadow_analysis['hard_shadows'], 
                shadow_analysis['soft_shadows']
            )
            dominant_direction = self._shadow_direction_to_light_direction(shadow_direction)
        
        # Estimate diffuse vs directional lighting ratio
        diffuse_ratio = self._estimate_diffuse_lighting_ratio(shadow_analysis)
        
        return {
            'lighting_type': 'mixed',  # Indoor usually has mixed lighting
            'primary_light_direction': dominant_direction,
            'light_sources': light_sources,
            'diffuse_lighting_ratio': diffuse_ratio,
            'directional_lighting_ratio': 1.0 - diffuse_ratio,
            'estimated_light_source_count': len(light_sources) if light_sources else 1,
            'lighting_softness': self._estimate_lighting_softness(shadow_analysis)
        }
    
    def _calculate_shadow_direction(self, hard_shadows: np.ndarray, soft_shadows: np.ndarray) -> Tuple[float, float]:
        """
        Calculate the primary shadow direction from shadow masks.
        """
        # Combine shadow masks
        combined_shadows = np.maximum(hard_shadows, soft_shadows * 0.7)
        
        # Find contours of shadow regions
        shadow_binary = (combined_shadows > 0.3).astype(np.uint8)
        contours, _ = cv2.findContours(shadow_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return (0.0, 0.0)  # No clear shadow direction
        
        # Find the largest shadow region
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Fit an ellipse to get orientation
        if len(largest_contour) >= 5:
            ellipse = cv2.fitEllipse(largest_contour)
            angle = ellipse[2]  # Angle in degrees
            
            # Convert to radians and normalize
            angle_rad = math.radians(angle)
            
            # Calculate direction vector
            direction_x = math.cos(angle_rad)
            direction_y = math.sin(angle_rad)
            
            return (direction_x, direction_y)
        
        # Fallback: use centroid-based direction
        M = cv2.moments(largest_contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Use image center as reference
            height, width = combined_shadows.shape
            center_x, center_y = width // 2, height // 2
            
            # Calculate direction from center to shadow centroid
            dx = cx - center_x
            dy = cy - center_y
            
            # Normalize
            length = math.sqrt(dx*dx + dy*dy)
            if length > 0:
                return (dx / length, dy / length)
        
        return (0.0, 0.0)
    
    def _calculate_3d_light_direction(self, shadow_direction: Tuple[float, float], 
                                    shadow_analysis: Dict[str, Any]) -> Tuple[float, float, float]:
        """
        Calculate 3D light direction from 2D shadow direction.
        """
        # Extract shadow direction components
        shadow_x, shadow_y = shadow_direction
        
        # Estimate shadow length and height ratio
        # This is a simplified approach - in reality, we'd need object height information
        shadow_strength = shadow_analysis['shadow_strength']['average_shadow_strength']
        
        # Estimate elevation angle from shadow strength
        # Stronger shadows typically indicate higher sun angle
        elevation_angle = math.atan(shadow_strength * 2)  # Simplified heuristic
        
        # Calculate 3D direction
        # Light direction is opposite to shadow direction
        light_x = -shadow_x * math.cos(elevation_angle)
        light_y = -shadow_y * math.cos(elevation_angle)
        light_z = math.sin(elevation_angle)
        
        # Normalize the vector
        length = math.sqrt(light_x*light_x + light_y*light_y + light_z*light_z)
        if length > 0:
            light_x /= length
            light_y /= length
            light_z /= length
        
        return (light_x, light_y, light_z)
    
    def _estimate_sun_position(self, light_direction_3d: Tuple[float, float, float]) -> Tuple[float, float]:
        """
        Estimate sun elevation and azimuth from 3D light direction.
        """
        x, y, z = light_direction_3d
        
        # Calculate elevation (angle above horizon)
        elevation = math.asin(z)
        
        # Calculate azimuth (compass direction)
        azimuth = math.atan2(y, x)
        
        # Convert to degrees
        elevation_deg = math.degrees(elevation)
        azimuth_deg = math.degrees(azimuth)
        
        # Normalize azimuth to 0-360 range
        if azimuth_deg < 0:
            azimuth_deg += 360
        
        return (elevation_deg, azimuth_deg)
    
    def _detect_light_sources(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect artificial light sources in indoor scenes.
        """
        # Convert to grayscale for bright spot detection
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        
        # Find bright regions
        threshold = np.percentile(blurred, 95)  # Top 5% brightest pixels
        bright_mask = blurred > threshold
        
        # Find connected components
        contours, _ = cv2.findContours(bright_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        light_sources = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 50:  # Minimum area for a light source
                # Calculate centroid
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    # Estimate intensity
                    mask = np.zeros(gray.shape, dtype=np.uint8)
                    cv2.fillPoly(mask, [contour], 255)
                    intensity = np.mean(gray[mask > 0])
                    
                    light_sources.append({
                        'position': (cx, cy),
                        'area': area,
                        'intensity': float(intensity),
                        'contour': contour
                    })
        
        # Sort by intensity (brightest first)
        light_sources.sort(key=lambda x: x['intensity'], reverse=True)
        
        return light_sources
    
    def _estimate_dominant_light_direction(self, image: np.ndarray, 
                                         light_sources: List[Dict[str, Any]]) -> Tuple[float, float, float]:
        """
        Estimate dominant light direction from detected light sources.
        """
        if not light_sources:
            return (0.0, 0.0, 1.0)  # Default: light from above
        
        # Weight light sources by intensity and area
        total_weight = 0
        weighted_x = 0
        weighted_y = 0
        
        height, width = image.shape[:2]
        center_x, center_y = width // 2, height // 2
        
        for source in light_sources:
            pos_x, pos_y = source['position']
            weight = source['intensity'] * math.sqrt(source['area'])
            
            # Calculate direction from image center to light source
            dx = pos_x - center_x
            dy = pos_y - center_y
            
            weighted_x += dx * weight
            weighted_y += dy * weight
            total_weight += weight
        
        if total_weight > 0:
            avg_x = weighted_x / total_weight
            avg_y = weighted_y / total_weight
            
            # Normalize to unit vector
            length = math.sqrt(avg_x*avg_x + avg_y*avg_y)
            if length > 0:
                return (avg_x / length, avg_y / length, 0.5)  # Assume moderate height
        
        return (0.0, 0.0, 1.0)
    
    def _estimate_ambient_light(self, image: np.ndarray) -> float:
        """
        Estimate ambient light level in the scene.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Calculate average brightness
        avg_brightness = np.mean(gray)
        
        # Normalize to 0-1 range
        return float(avg_brightness / 255.0)
    
    def _estimate_color_temperature(self, image: np.ndarray) -> float:
        """
        Estimate color temperature of the lighting.
        """
        # Calculate average color values
        avg_r = np.mean(image[:, :, 0])
        avg_g = np.mean(image[:, :, 1])
        avg_b = np.mean(image[:, :, 2])
        
        # Simple color temperature estimation
        # Higher ratio of blue to red indicates cooler (higher) color temperature
        if avg_r > 0:
            blue_red_ratio = avg_b / avg_r
            # Map to approximate color temperature range (3000K - 7000K)
            color_temp = 3000 + (blue_red_ratio - 0.8) * 4000
            return max(3000, min(7000, color_temp))
        
        return 5500  # Default daylight temperature
    
    def _estimate_lighting_intensity(self, image: np.ndarray, shadow_analysis: Dict[str, Any]) -> float:
        """
        Estimate overall lighting intensity from image brightness and shadow contrast.
        """
        # Average image brightness
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        avg_brightness = np.mean(gray)
        
        # Shadow contrast indicates lighting strength
        shadow_strength = shadow_analysis['shadow_strength']['average_shadow_strength']
        
        # Combine factors
        intensity = (avg_brightness / 255.0) * (1 + shadow_strength)
        
        return float(intensity)
    
    def _estimate_lighting_uniformity(self, image: np.ndarray) -> float:
        """
        Estimate how uniform the lighting is across the scene.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Calculate standard deviation of brightness
        std_brightness = np.std(gray)
        
        # Normalize - lower standard deviation means more uniform lighting
        uniformity = 1.0 / (1.0 + std_brightness / 100.0)
        
        return float(uniformity)
    
    def _estimate_dominant_light_color(self, image: np.ndarray) -> Tuple[float, float, float]:
        """
        Estimate the dominant color of the lighting.
        """
        # Calculate average color, weighted by brightness
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Create weight mask from brightness
        weights = (gray / 255.0) ** 2  # Square to emphasize brighter areas
        
        # Calculate weighted average color
        total_weight = np.sum(weights)
        if total_weight > 0:
            avg_r = np.sum(image[:, :, 0] * weights) / total_weight
            avg_g = np.sum(image[:, :, 1] * weights) / total_weight
            avg_b = np.sum(image[:, :, 2] * weights) / total_weight
            
            return (float(avg_r), float(avg_g), float(avg_b))
        
        return (255.0, 255.0, 255.0)  # Default white light
    
    def _shadow_direction_to_light_direction(self, shadow_direction: Tuple[float, float]) -> Tuple[float, float, float]:
        """
        Convert 2D shadow direction to 3D light direction.
        """
        shadow_x, shadow_y = shadow_direction
        
        # Light direction is opposite to shadow direction
        light_x = -shadow_x
        light_y = -shadow_y
        light_z = 0.7  # Assume moderate elevation
        
        # Normalize
        length = math.sqrt(light_x*light_x + light_y*light_y + light_z*light_z)
        if length > 0:
            return (light_x / length, light_y / length, light_z / length)
        
        return (0.0, 0.0, 1.0)
    
    def _estimate_diffuse_lighting_ratio(self, shadow_analysis: Dict[str, Any]) -> float:
        """
        Estimate the ratio of diffuse to directional lighting.
        """
        # More soft shadows indicate more diffuse lighting
        soft_shadow_percentage = shadow_analysis['shadow_classification']['soft_shadow_percentage']
        hard_shadow_percentage = shadow_analysis['shadow_classification']['hard_shadow_percentage']
        
        total_shadow = soft_shadow_percentage + hard_shadow_percentage
        if total_shadow > 0:
            diffuse_ratio = soft_shadow_percentage / total_shadow
        else:
            diffuse_ratio = 0.5  # Default balanced lighting
        
        return float(diffuse_ratio)
    
    def _estimate_lighting_softness(self, shadow_analysis: Dict[str, Any]) -> float:
        """
        Estimate how soft the lighting is based on shadow characteristics.
        """
        # Combine soft shadow ratio and shadow strength
        soft_ratio = self._estimate_diffuse_lighting_ratio(shadow_analysis)
        shadow_strength = shadow_analysis['shadow_strength']['average_shadow_strength']
        
        # Soft lighting has high soft ratio and lower shadow strength
        softness = soft_ratio * (1.0 - shadow_strength)
        
        return float(softness)
    
    def _calculate_shadow_sharpness(self, shadow_analysis: Dict[str, Any]) -> float:
        """
        Calculate how sharp the shadows are.
        """
        hard_percentage = shadow_analysis['shadow_classification']['hard_shadow_percentage']
        total_percentage = shadow_analysis['shadow_classification']['total_shadow_percentage']
        
        if total_percentage > 0:
            sharpness = hard_percentage / total_percentage
        else:
            sharpness = 0.0
        
        return float(sharpness)
    
    def _estimate_time_of_day(self, sun_elevation: float, lighting_intensity: float) -> str:
        """
        Estimate time of day from sun elevation and lighting intensity.
        """
        if sun_elevation > 60:
            return "midday"
        elif sun_elevation > 30:
            if lighting_intensity > 0.7:
                return "morning" if sun_elevation < 45 else "afternoon"
            else:
                return "late_afternoon"
        elif sun_elevation > 10:
            return "early_morning" if lighting_intensity < 0.4 else "evening"
        else:
            return "dawn_or_dusk"
