"""
Seamless Person-Scene Integration Pipeline
Main entry point for the complete algorithm implementation.

This module orchestrates the entire process of integrating a person into a background scene
with photorealistic results.
"""

import cv2
import numpy as np
import argparse
import os
from pathlib import Path
import logging
from typing import Tuple, Optional, Dict, Any

# Import custom modules
from modules.background_removal import BackgroundRemover
from modules.shadow_analysis import ShadowAnalyzer
from modules.lighting_estimation import LightingEstimator
from modules.color_blending import ColorBlender
from modules.final_compositor import FinalCompositor
from utils.image_utils import load_image, save_image, validate_image
from utils.config import Config

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PersonSceneIntegrator:
    """
    Main class for seamless person-scene integration.
    
    This class coordinates all the individual processing steps to achieve
    photorealistic integration of a person into a background scene.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the integration pipeline.
        
        Args:
            config_path: Path to configuration file. If None, uses default config.
        """
        self.config = Config(config_path) if config_path else Config()
        
        # Initialize processing modules
        self.background_remover = BackgroundRemover(self.config.background_removal)
        self.shadow_analyzer = ShadowAnalyzer(self.config.shadow_analysis)
        self.lighting_estimator = LightingEstimator(self.config.lighting_estimation)
        self.color_blender = ColorBlender(self.config.color_blending)
        self.final_compositor = FinalCompositor(self.config.final_composition)
        
        logger.info("Person-Scene Integrator initialized successfully")
    
    def process_complete_pipeline(
        self,
        person_image_path: str,
        background_image_path: str,
        output_path: str,
        position: Tuple[int, int] = None,
        scale_factor: float = 1.0
    ) -> Dict[str, Any]:
        """
        Execute the complete integration pipeline.
        
        Args:
            person_image_path: Path to the person's image
            background_image_path: Path to the background scene
            output_path: Path to save the final composite
            position: (x, y) position to place the person in the background
            scale_factor: Scale factor for the person relative to the background
            
        Returns:
            Dictionary containing processing results and metadata
        """
        logger.info("Starting complete integration pipeline")
        
        try:
            # Step 1: Load and validate images
            person_image = load_image(person_image_path)
            background_image = load_image(background_image_path)
            
            validate_image(person_image, "person")
            validate_image(background_image, "background")
            
            logger.info("Images loaded and validated successfully")
            
            # Step 2: Remove background from person image
            logger.info("Step 1: Removing background from person image")
            person_foreground, person_mask = self.background_remover.remove_background(person_image)
            
            # Step 3: Analyze shadows and lighting in background
            logger.info("Step 2: Analyzing shadows and lighting in background")
            shadow_analysis = self.shadow_analyzer.analyze_shadows(background_image)
            
            # Step 4: Estimate lighting direction
            logger.info("Step 3: Estimating lighting direction")
            lighting_analysis = self.lighting_estimator.estimate_lighting(
                background_image, 
                shadow_analysis
            )
            
            # Step 5: Color matching and blending
            logger.info("Step 4: Performing color matching and relighting")
            blended_person = self.color_blender.blend_colors_and_lighting(
                person_foreground,
                person_mask,
                background_image,
                lighting_analysis
            )
            
            # Step 6: Final composition
            logger.info("Step 5: Creating final composite")
            final_composite = self.final_compositor.create_composite(
                background_image,
                blended_person,
                person_mask,
                lighting_analysis,
                position=position,
                scale_factor=scale_factor
            )
            
            # Step 7: Save result
            save_image(final_composite, output_path)
            logger.info(f"Final composite saved to: {output_path}")
            
            # Prepare results metadata
            results = {
                'success': True,
                'output_path': output_path,
                'person_image_shape': person_image.shape,
                'background_image_shape': background_image.shape,
                'final_composite_shape': final_composite.shape,
                'shadow_analysis': shadow_analysis,
                'lighting_analysis': lighting_analysis,
                'processing_metadata': {
                    'background_removal_method': self.background_remover.method,
                    'shadow_detection_method': self.shadow_analyzer.method,
                    'lighting_estimation_method': self.lighting_estimator.method,
                    'blending_technique': self.color_blender.technique
                }
            }
            
            logger.info("Integration pipeline completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Error in integration pipeline: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'output_path': None
            }
    
    def process_step_by_step(
        self,
        person_image_path: str,
        background_image_path: str,
        output_dir: str,
        save_intermediates: bool = True
    ) -> Dict[str, Any]:
        """
        Execute the pipeline with intermediate outputs saved for inspection.
        
        Args:
            person_image_path: Path to the person's image
            background_image_path: Path to the background scene
            output_dir: Directory to save all outputs
            save_intermediates: Whether to save intermediate processing steps
            
        Returns:
            Dictionary containing all processing results and intermediate outputs
        """
        logger.info("Starting step-by-step processing with intermediate outputs")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load images
        person_image = load_image(person_image_path)
        background_image = load_image(background_image_path)
        
        results = {}
        
        # Step 1: Background removal
        person_foreground, person_mask = self.background_remover.remove_background(person_image)
        if save_intermediates:
            save_image(person_foreground, os.path.join(output_dir, "01_person_foreground.png"))
            save_image(person_mask * 255, os.path.join(output_dir, "01_person_mask.png"))
        results['step_1'] = {'foreground': person_foreground, 'mask': person_mask}
        
        # Step 2: Shadow analysis
        shadow_analysis = self.shadow_analyzer.analyze_shadows(background_image)
        if save_intermediates:
            save_image(shadow_analysis['hard_shadows'] * 255, 
                      os.path.join(output_dir, "02_hard_shadows.png"))
            save_image(shadow_analysis['soft_shadows'] * 255, 
                      os.path.join(output_dir, "02_soft_shadows.png"))
        results['step_2'] = shadow_analysis
        
        # Step 3: Lighting estimation
        lighting_analysis = self.lighting_estimator.estimate_lighting(background_image, shadow_analysis)
        results['step_3'] = lighting_analysis
        
        # Step 4: Color blending
        blended_person = self.color_blender.blend_colors_and_lighting(
            person_foreground, person_mask, background_image, lighting_analysis
        )
        if save_intermediates:
            save_image(blended_person, os.path.join(output_dir, "04_blended_person.png"))
        results['step_4'] = {'blended_person': blended_person}
        
        # Step 5: Final composition
        final_composite = self.final_compositor.create_composite(
            background_image, blended_person, person_mask, lighting_analysis
        )
        save_image(final_composite, os.path.join(output_dir, "05_final_composite.png"))
        results['step_5'] = {'final_composite': final_composite}
        
        logger.info(f"Step-by-step processing completed. Results saved to: {output_dir}")
        return results


def main():
    """
    Command-line interface for the person-scene integration tool.
    """
    parser = argparse.ArgumentParser(description="Seamless Person-Scene Integration")
    
    parser.add_argument("person_image", help="Path to the person's image")
    parser.add_argument("background_image", help="Path to the background scene")
    parser.add_argument("output_path", help="Path to save the final composite")
    
    parser.add_argument("--config", help="Path to configuration file")
    parser.add_argument("--position", nargs=2, type=int, metavar=('X', 'Y'),
                       help="Position to place the person (x, y coordinates)")
    parser.add_argument("--scale", type=float, default=1.0,
                       help="Scale factor for the person (default: 1.0)")
    parser.add_argument("--step-by-step", action="store_true",
                       help="Save intermediate processing steps")
    parser.add_argument("--output-dir", help="Directory for step-by-step outputs")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Initialize integrator
    integrator = PersonSceneIntegrator(args.config)
    
    # Execute processing
    if args.step_by_step:
        output_dir = args.output_dir or f"output_{Path(args.person_image).stem}"
        results = integrator.process_step_by_step(
            args.person_image,
            args.background_image,
            output_dir
        )
    else:
        position = tuple(args.position) if args.position else None
        results = integrator.process_complete_pipeline(
            args.person_image,
            args.background_image,
            args.output_path,
            position=position,
            scale_factor=args.scale
        )
    
    # Print results summary
    if results['success']:
        print("✅ Integration completed successfully!")
        if 'output_path' in results and results['output_path']:
            print(f"📁 Output saved to: {results['output_path']}")
    else:
        print("❌ Integration failed!")
        print(f"Error: {results.get('error', 'Unknown error')}")


if __name__ == "__main__":
    main()
