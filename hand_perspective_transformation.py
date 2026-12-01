"""
Hand Perspective Transformation - Backward Compatibility Wrapper

This module maintains backward compatibility with existing code while
leveraging the new modular architecture in utils.perspective package.

MIGRATION NOTICE:
    New code should import directly from utils.perspective:
    
    # Old (still works):
    from hand_perspective_transformation import auto_perspective_transformation
    
    # New (recommended):
    from utils.perspective import auto_perspective_transformation
    
    The new package provides additional flexibility:
    - SAMPaperDetector: Customizable paper detection
    - A4ContourDetector: Tunable corner detection
    - PerspectiveTransformPipeline: Full pipeline with dependency injection
    - Individual transformation functions for custom workflows

For detailed documentation, see: utils/perspective/

Author: HandAnthro authors
License: PolyForm Noncommercial 1.0.0 (non-commercial use only; see LICENSE)
Paper: https://arxiv.org/abs/2609.37855 (accepted at IAAI-27)
"""

# Import all public API from new modular package
from utils.perspective import (
    # Main pipeline function (backward compatible)
    auto_perspective_transformation,
    PerspectiveTransformPipeline,
    
    # Detection components
    SAMPaperDetector,
    PaperDetector,
    A4ContourDetector,
    
    # Legacy functions
    get_A4_by_SAM,
    
    # Preprocessing
    rotate_image_to_vertical,
    apply_gaussian_blur,
    
    # Transformation
    apply_perspective_transform,
    perspective_transform,
)

# Import model utilities for backward compatibility
from utils.model_utils import init_sam_and_lama, init_lama_model

# Re-export deprecated wrapper functions
def set_hq_sam_and_lama_model(model_path: str):
    """
    DEPRECATED: Use utils.model_utils.init_sam_and_lama() instead.
    
    This function is kept for backward compatibility but simply wraps
    the new implementation from utils.model_utils.
    
    Args:
        model_path: Path to SAM model checkpoint
        
    Returns:
        Tuple of (sam_predictor, lama_model, lama_config)
    """
    import warnings
    warnings.warn(
        "set_hq_sam_and_lama_model() is deprecated. "
        "Use 'from utils import init_sam_and_lama' instead.",
        DeprecationWarning,
        stacklevel=2
    )
    return init_sam_and_lama(model_path)


def set_lama_model():
    """
    DEPRECATED: Use utils.model_utils.init_lama_model() instead.
    
    This function is kept for backward compatibility but simply wraps
    the new implementation from utils.model_utils.
    
    Returns:
        Tuple of (lama_model, lama_config)
    """
    import warnings
    warnings.warn(
        "set_lama_model() is deprecated. "
        "Use 'from utils import init_lama_model' instead.",
        DeprecationWarning,
        stacklevel=2
    )
    return init_lama_model()


# Legacy function for compatibility (redirects to new implementation)
def detect_a4_paper(
    image_path, 
    hand_path, 
    mask_path, 
    output_image_path, 
    contour_save_path,
    original_mask_image=None, 
    perspective_mask_path=None
):
    """
    DEPRECATED: This function is kept for backward compatibility.
    
    New code should use the modular components from utils.perspective:
    - A4ContourDetector for corner detection
    - perspective_transform for transformation
    - PerspectiveTransformPipeline for complete workflow
    
    This legacy function is no longer directly maintained. It's recommended
    to use the new modular approach for better flexibility and maintainability.
    """
    import warnings
    import cv2
    
    warnings.warn(
        "detect_a4_paper() is deprecated. "
        "Use A4ContourDetector and perspective_transform from utils.perspective instead.",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Minimal implementation for backward compatibility
    from utils.perspective import A4ContourDetector
    from utils.perspective.image_preprocessing import rotate_image_to_vertical, match_rotation_for_mask
    
    # Load images
    image = cv2.imread(image_path)
    inpainted_image = cv2.imread(mask_path)
    hand_image = cv2.imread(hand_path)
    
    if image is None:
        return f"Error: Cannot read image from path {image_path}"
    
    # Rotate to vertical
    image, hand_image, inpainted_image = rotate_image_to_vertical(
        image, hand_image, inpainted_image
    )
    
    if original_mask_image is not None:
        original_mask_image = match_rotation_for_mask(original_mask_image, image)
    
    # Detect corners
    detector = A4ContourDetector()
    corners, status = detector.detect_corners(inpainted_image)
    
    if corners is None:
        print(status)
        return status
    
    if corners.shape != (4, 2):
        msg = "Detected contour does not have four points, please remove the possible obstacles from the A4 paper."
        print(msg)
        return msg
    
    # Visualize
    detector.visualize_contour(image.copy(), corners, contour_save_path)
    
    # Transform
    perspective_transform(
        image, corners, output_image_path,
        mask_image=original_mask_image,
        output_mask_path=perspective_mask_path
    )
    
    return "Perpective Transformation Success."


# Define what gets exported when using "from hand_perspective_transformation import *"
__all__ = [
    # Main pipeline
    'auto_perspective_transformation',
    'PerspectiveTransformPipeline',
    
    # Detection
    'SAMPaperDetector',
    'PaperDetector',
    'A4ContourDetector',
    'get_A4_by_SAM',
    
    # Preprocessing
    'rotate_image_to_vertical',
    'apply_gaussian_blur',
    
    # Transformation
    'apply_perspective_transform',
    'perspective_transform',
    
    # Legacy functions (deprecated but kept for compatibility)
    'set_hq_sam_and_lama_model',
    'set_lama_model',
    'detect_a4_paper',
]
