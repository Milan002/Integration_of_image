# Configuration management for the person-scene integration pipeline

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

class Config:
    """
    Configuration manager for all pipeline components.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to custom configuration file
        """
        self.config_path = config_path
        self.config = self._load_default_config()
        
        if config_path:
            self._load_custom_config(config_path)
        
        # Extract component configurations
        self.background_removal = self.config.get('background_removal', {})
        self.shadow_analysis = self.config.get('shadow_analysis', {})
        self.lighting_estimation = self.config.get('lighting_estimation', {})
        self.color_blending = self.config.get('color_blending', {})
        self.final_composition = self.config.get('final_composition', {})
        
        logger.info("Configuration loaded successfully")
    
    def _load_default_config(self) -> Dict[str, Any]:
        """
        Load default configuration values.
        """
        return {
            'background_removal': {
                'method': 'grabcut_improved',
                'edge_refinement': True,
                'morphology_operations': True,
                'refinement_iterations': 2
            },
            'shadow_analysis': {
                'method': 'hybrid',
                'hard_shadow_threshold': 30,
                'soft_shadow_threshold': 15,
                'morphology_kernel_size': 5,
                'enable_shadow_classification': True,
                'minimum_shadow_area': 100
            },
            'lighting_estimation': {
                'method': 'shadow_based',
                'min_shadow_area': 100,
                'shadow_length_threshold': 50,
                'enable_scene_type_detection': True,
                'color_temperature_estimation': True,
                'lighting_uniformity_analysis': True
            },
            'color_blending': {
                'technique': 'advanced_blend',
                'color_matching_method': 'histogram_matching',
                'relighting_strength': 0.8,
                'atmospheric_effect_strength': 0.3,
                'enable_color_temperature_adjustment': True,
                'enable_atmospheric_effects': True,
                'final_color_grading': True
            },
            'final_composition': {
                'blending_method': 'poisson',
                'shadow_generation': True,
                'perspective_correction': True,
                'edge_feathering': True,
                'enable_cast_shadows': True,
                'enable_contact_shadows': True,
                'enable_noise_matching': True,
                'enable_final_sharpening': True
            },
            'processing': {
                'max_image_size': 2048,
                'enable_debug_outputs': False,
                'save_intermediate_steps': False,
                'quality_level': 'high',  # 'low', 'medium', 'high', 'ultra'
                'enable_gpu_acceleration': False
            },
            'quality_settings': {
                'low': {
                    'background_removal': {'method': 'kmeans'},
                    'shadow_analysis': {'method': 'basic'},
                    'color_blending': {'technique': 'simple_blend'},
                    'final_composition': {'blending_method': 'alpha'}
                },
                'medium': {
                    'background_removal': {'method': 'grabcut_improved'},
                    'shadow_analysis': {'method': 'hybrid'},
                    'color_blending': {'technique': 'advanced_blend'},
                    'final_composition': {'blending_method': 'alpha'}
                },
                'high': {
                    'background_removal': {'method': 'grabcut_improved'},
                    'shadow_analysis': {'method': 'hybrid'},
                    'color_blending': {'technique': 'advanced_blend'},
                    'final_composition': {'blending_method': 'poisson'}
                },
                'ultra': {
                    'background_removal': {'method': 'grabcut_improved', 'refinement_iterations': 5},
                    'shadow_analysis': {'method': 'hybrid', 'enable_advanced_classification': True},
                    'color_blending': {'technique': 'advanced_blend', 'enable_subsurface_scattering': True},
                    'final_composition': {'blending_method': 'multiband', 'enable_advanced_post_processing': True}
                }
            },
            'paths': {
                'output_directory': 'output',
                'intermediate_directory': 'intermediate',
                'debug_directory': 'debug',
                'models_directory': 'models'
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'enable_file_logging': True,
                'log_file': 'person_scene_integration.log'
            }
        }
    
    def _load_custom_config(self, config_path: str) -> None:
        """
        Load custom configuration from file and merge with defaults.
        
        Args:
            config_path: Path to configuration file
        """
        config_file = Path(config_path)
        
        if not config_file.exists():
            logger.warning(f"Configuration file not found: {config_path}")
            return
        
        try:
            with open(config_file, 'r') as f:
                custom_config = json.load(f)
            
            # Merge custom config with defaults
            self._merge_configs(self.config, custom_config)
            
            logger.info(f"Custom configuration loaded from: {config_path}")
            
        except Exception as e:
            logger.error(f"Failed to load configuration from {config_path}: {e}")
    
    def _merge_configs(self, default: Dict[str, Any], custom: Dict[str, Any]) -> None:
        """
        Recursively merge custom configuration with default configuration.
        
        Args:
            default: Default configuration dictionary
            custom: Custom configuration dictionary
        """
        for key, value in custom.items():
            if key in default and isinstance(default[key], dict) and isinstance(value, dict):
                self._merge_configs(default[key], value)
            else:
                default[key] = value
    
    def apply_quality_preset(self, quality_level: str) -> None:
        """
        Apply quality preset to configuration.
        
        Args:
            quality_level: Quality level ('low', 'medium', 'high', 'ultra')
        """
        if quality_level not in self.config['quality_settings']:
            logger.warning(f"Unknown quality level: {quality_level}")
            return
        
        quality_config = self.config['quality_settings'][quality_level]
        
        # Apply quality settings to each component
        for component, settings in quality_config.items():
            if component in self.config:
                self.config[component].update(settings)
        
        # Update component configurations
        self.background_removal = self.config.get('background_removal', {})
        self.shadow_analysis = self.config.get('shadow_analysis', {})
        self.lighting_estimation = self.config.get('lighting_estimation', {})
        self.color_blending = self.config.get('color_blending', {})
        self.final_composition = self.config.get('final_composition', {})
        
        logger.info(f"Applied quality preset: {quality_level}")
    
    def save_config(self, output_path: str) -> None:
        """
        Save current configuration to file.
        
        Args:
            output_path: Path to save configuration
        """
        try:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w') as f:
                json.dump(self.config, f, indent=2)
            
            logger.info(f"Configuration saved to: {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to save configuration to {output_path}: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation, e.g., 'background_removal.method')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            value: Value to set
        """
        keys = key.split('.')
        config_ref = self.config
        
        # Navigate to the parent of the target key
        for k in keys[:-1]:
            if k not in config_ref:
                config_ref[k] = {}
            config_ref = config_ref[k]
        
        # Set the value
        config_ref[keys[-1]] = value
        
        # Update component configurations if needed
        if keys[0] in ['background_removal', 'shadow_analysis', 'lighting_estimation', 
                       'color_blending', 'final_composition']:
            setattr(self, keys[0], self.config[keys[0]])
    
    def validate_config(self) -> bool:
        """
        Validate configuration for consistency and completeness.
        
        Returns:
            True if configuration is valid, False otherwise
        """
        required_sections = [
            'background_removal', 'shadow_analysis', 'lighting_estimation',
            'color_blending', 'final_composition'
        ]
        
        for section in required_sections:
            if section not in self.config:
                logger.error(f"Missing required configuration section: {section}")
                return False
        
        # Validate specific settings
        bg_method = self.config['background_removal'].get('method')
        if bg_method not in ['grabcut_improved', 'watershed', 'kmeans']:
            logger.warning(f"Unknown background removal method: {bg_method}")
        
        shadow_method = self.config['shadow_analysis'].get('method')
        if shadow_method not in ['hybrid', 'basic', 'advanced']:
            logger.warning(f"Unknown shadow analysis method: {shadow_method}")
        
        blend_method = self.config['final_composition'].get('blending_method')
        if blend_method not in ['alpha', 'poisson', 'multiband']:
            logger.warning(f"Unknown blending method: {blend_method}")
        
        logger.info("Configuration validation completed")
        return True
    
    def create_output_directories(self) -> None:
        """
        Create necessary output directories based on configuration.
        """
        paths = self.config.get('paths', {})
        
        directories = [
            paths.get('output_directory', 'output'),
            paths.get('intermediate_directory', 'intermediate'),
            paths.get('debug_directory', 'debug'),
            paths.get('models_directory', 'models')
        ]
        
        for directory in directories:
            if directory:
                Path(directory).mkdir(parents=True, exist_ok=True)
                logger.debug(f"Created directory: {directory}")
    
    def get_output_path(self, filename: str, subdirectory: str = None) -> str:
        """
        Get full output path for a file.
        
        Args:
            filename: Name of the file
            subdirectory: Optional subdirectory name
            
        Returns:
            Full path to the output file
        """
        base_dir = Path(self.config['paths']['output_directory'])
        
        if subdirectory:
            output_path = base_dir / subdirectory / filename
        else:
            output_path = base_dir / filename
        
        return str(output_path)
    
    def __str__(self) -> str:
        """
        String representation of the configuration.
        """
        return json.dumps(self.config, indent=2)
    
    def __repr__(self) -> str:
        """
        Detailed representation of the configuration.
        """
        return f"Config(config_path={self.config_path})"


def create_sample_config(output_path: str = "config.json") -> None:
    """
    Create a sample configuration file.
    
    Args:
        output_path: Path to save the sample configuration
    """
    config = Config()
    config.save_config(output_path)
    print(f"Sample configuration created: {output_path}")


if __name__ == "__main__":
    # Create sample configuration when run directly
    create_sample_config()
