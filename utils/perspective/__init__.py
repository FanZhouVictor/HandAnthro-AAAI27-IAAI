"""
Perspective transformation package.

This package provides modular components for perspective transformation:
- Paper detection (SAM-based with multiple strategies)
- Edge and contour detection for A4 corners
- Image preprocessing (rotation, filtering)
- Perspective transformation math
- Complete pipeline orchestration

Usage:
    # Use the complete pipeline (recommended)
    from utils.perspective import auto_perspective_transformation
    
    result = auto_perspective_transformation(
        image_path="input.jpg",
        predictor=sam_predictor,
        lama=lama_model,
        config=lama_config,
        perspective_transformation_output_image_path="output.jpg",
        temp_files_path="intermediates/"
    )
    
    # Or use individual components for customization
    from utils.perspective import (
        create_paper_detector,  # Factory function (recommended)
        AdaptiveMediaPipePaperDetector,  # Advanced method
        NaiveSAMPaperDetector,  # Simple method
        A4ContourDetector,
        PerspectiveTransformPipeline
    )
    
    # Use factory to get detector from config
    paper_detector = create_paper_detector()  # Uses config default
    
    # Or specify method explicitly
    paper_detector = create_paper_detector("adaptive")
    paper_detector = create_paper_detector("naive")
    
    # Or instantiate directly with custom parameters
    paper_detector = AdaptiveMediaPipePaperDetector(
        box_inset_ratio=50,
        edge_inset_ratio=100
    )
    
    # Custom contour detector configuration
    contour_detector = A4ContourDetector(
        canny_low=30,
        canny_high=200,
        min_area_ratio=0.6
    )
    
    # Create pipeline with custom detectors
    pipeline = PerspectiveTransformPipeline(
        paper_detector=paper_detector,
        contour_detector=contour_detector
    )
"""

# Import main pipeline function for backward compatibility
from .pipeline import auto_perspective_transformation, PerspectiveTransformPipeline

# Import detection components
from .paper_detection import (
    PaperDetector,
    NaiveSAMPaperDetector,
    AdaptiveMediaPipePaperDetector,
    create_paper_detector,
    get_A4_by_SAM  # Legacy function
)
from .contour_detection import A4ContourDetector

# Backward compatibility alias
SAMPaperDetector = NaiveSAMPaperDetector  # For backward compatibility

# Import preprocessing utilities
from .image_preprocessing import (
    rotate_image_to_vertical,
    apply_gaussian_blur,
    calculate_adaptive_canny_thresholds,
    match_rotation_for_mask
)

# Import transformation functions
from .transformation import (
    apply_perspective_transform,
    apply_perspective_transform_to_mask,
    perspective_transform,
    calculate_transformation_matrix
)

__all__ = [
    # Main pipeline (most commonly used)
    'auto_perspective_transformation',
    'PerspectiveTransformPipeline',
    
    # Paper detection
    'create_paper_detector',  # Factory function (recommended)
    'PaperDetector',  # Abstract base class
    'AdaptiveMediaPipePaperDetector',  # Advanced method (default)
    'NaiveSAMPaperDetector',  # Simple method (legacy)
    'SAMPaperDetector',  # Backward compatibility alias for NaiveSAMPaperDetector
    'get_A4_by_SAM',  # Legacy function (for backward compatibility)
    
    # Contour detection
    'A4ContourDetector',
    
    # Image preprocessing
    'rotate_image_to_vertical',
    'apply_gaussian_blur',
    'calculate_adaptive_canny_thresholds',
    'match_rotation_for_mask',
    
    # Transformation
    'apply_perspective_transform',
    'apply_perspective_transform_to_mask',
    'perspective_transform',
    'calculate_transformation_matrix',
]

__version__ = '1.0.0'
__author__ = 'HandAnthro authors'
