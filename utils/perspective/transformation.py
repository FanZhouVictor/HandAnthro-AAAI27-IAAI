"""
Perspective transformation module.

This module provides pure mathematical functions for applying perspective
transformations to images and masks.
"""

import cv2
import numpy as np
from typing import Tuple, Optional

from ..config import ProcessingConfig
from ..geometry_utils import order_points, calculate_perspective_transform_dimensions


def apply_perspective_transform(
    image: np.ndarray,
    corners: np.ndarray,
    target_aspect_ratio: float = ProcessingConfig.A4_ASPECT_RATIO
) -> np.ndarray:
    """
    Apply perspective transformation to image.
    
    This is a pure function with no side effects (no file I/O).
    
    Args:
        image: Input image to transform
        corners: 4 corner points for perspective transformation
        target_aspect_ratio: Target aspect ratio for output image
                            (default: A4 paper ratio ~1.414)
    
    Returns:
        Transformed image
    """
    if image is None:
        raise ValueError("Input image cannot be None")
    
    # Order corners consistently (top-left, top-right, bottom-right, bottom-left)
    rect = order_points(corners)
    
    # Calculate output dimensions maintaining aspect ratio
    maxWidth, maxHeight, dst = calculate_perspective_transform_dimensions(
        rect,
        target_aspect_ratio=target_aspect_ratio
    )
    
    # Calculate perspective transformation matrix
    M = cv2.getPerspectiveTransform(rect.astype(np.float32), dst)
    
    # Apply transformation
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    
    return warped


def apply_perspective_transform_to_mask(
    mask: np.ndarray,
    corners: np.ndarray,
    target_aspect_ratio: float = ProcessingConfig.A4_ASPECT_RATIO
) -> np.ndarray:
    """
    Apply perspective transformation to mask.
    
    Uses the same transformation logic as apply_perspective_transform()
    to ensure pixel correspondence between image and mask.
    
    Args:
        mask: Input mask to transform
        corners: 4 corner points (same as used for image)
        target_aspect_ratio: Target aspect ratio (should match image)
    
    Returns:
        Transformed mask
    """
    return apply_perspective_transform(mask, corners, target_aspect_ratio)


def perspective_transform(
    image: np.ndarray,
    pts: np.ndarray,
    output_path: str,
    mask_image: Optional[np.ndarray] = None,
    output_mask_path: Optional[str] = None
) -> np.ndarray:
    """
    Apply perspective transformation and save results.
    
    This function combines transformation with file I/O for convenience.
    It can transform both image and mask simultaneously to maintain
    pixel correspondence.
    
    Args:
        image: Input image to transform
        pts: 4 corner points for perspective transformation
        output_path: Path to save transformed image
        mask_image: Optional mask image to transform (must be same size as image)
        output_mask_path: Path to save transformed mask (required if mask_image provided)
    
    Returns:
        Transformed image
    """
    if image is None:
        raise ValueError(f"Cannot read image from path {image}")
    
    # Transform image
    warped = apply_perspective_transform(image, pts)
    
    # Save transformed image
    cv2.imwrite(output_path, warped)
    
    # Transform and save mask if provided
    if mask_image is not None and output_mask_path is not None:
        warped_mask = apply_perspective_transform_to_mask(mask_image, pts)
        cv2.imwrite(output_mask_path, warped_mask)
    
    return warped


def calculate_transformation_matrix(
    corners: np.ndarray,
    target_aspect_ratio: float = ProcessingConfig.A4_ASPECT_RATIO
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Calculate perspective transformation matrix without applying it.
    
    Useful when you need to apply the same transformation to multiple
    images/masks or when you want to analyze the transformation.
    
    Args:
        corners: 4 corner points
        target_aspect_ratio: Target aspect ratio
    
    Returns:
        Tuple of (transformation_matrix, output_dimensions)
        - transformation_matrix: 3x3 perspective transform matrix
        - output_dimensions: (width, height) of output image
    """
    rect = order_points(corners)
    maxWidth, maxHeight, dst = calculate_perspective_transform_dimensions(
        rect,
        target_aspect_ratio=target_aspect_ratio
    )
    
    M = cv2.getPerspectiveTransform(rect.astype(np.float32), dst)
    
    return M, (maxWidth, maxHeight)
