"""
Image preprocessing module for perspective transformation.

This module provides image preprocessing operations like rotation,
resizing, and filtering that prepare images for perspective transformation.
"""

import cv2
import numpy as np
from typing import Tuple


def rotate_image_to_vertical(
    image: np.ndarray,
    hand: np.ndarray,
    hand_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rotate image to vertical orientation based on hand position.
    
    This function detects if the hand is positioned horizontally or upside-down
    and rotates all three images to ensure the hand is upright and vertical.
    
    Args:
        image: Input image
        hand: Hand mask image (used for detecting hand position)
        hand_mask: Hand mask for processing
        
    Returns:
        Tuple of (rotated_image, rotated_hand, rotated_hand_mask)
    """
    height, width = hand.shape[:2]
    edge = 0
    edge_rate = 0.001
    
    # Calculate edge size for boundary checking
    if height < width:
        edge = int(height * edge_rate)
    else:
        edge = int(width * edge_rate)
    
    # Check hand orientation and rotate if needed
    # Check if hand is at left side (need 90° counterclockwise)
    if np.any(hand[:, :3] == 0) and np.all(hand[-3:, :] == 255):
        image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        hand = cv2.rotate(hand, cv2.ROTATE_90_COUNTERCLOCKWISE)
        hand_mask = cv2.rotate(hand_mask, cv2.ROTATE_90_COUNTERCLOCKWISE)
    
    # Check if hand is at right side (need 90° clockwise)
    elif np.any(hand[:, -3:] == 0) and np.all(hand[-3:, :] == 255):
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        hand = cv2.rotate(hand, cv2.ROTATE_90_CLOCKWISE)
        hand_mask = cv2.rotate(hand_mask, cv2.ROTATE_90_CLOCKWISE)
    
    # Check if hand is upside down (need 180°)
    elif np.any(hand[:3, :] == 0) and np.all(hand[-3:, :] == 255):
        image = cv2.rotate(image, cv2.ROTATE_180)
        hand = cv2.rotate(hand, cv2.ROTATE_180)
        hand_mask = cv2.rotate(hand_mask, cv2.ROTATE_180)
    
    # Fill edges with white if they contain any black pixels
    # This prevents black borders from interfering with contour detection
    edge_checks = [
        (hand_mask[:, :1], (slice(None), slice(None, edge))),      # Left edge
        (hand_mask[:, -1:], (slice(None), slice(-1, None))),       # Right edge
        (hand_mask[:1, :], (slice(None, edge), slice(None))),      # Top edge
        (hand_mask[-1:, :], (slice(-edge, None), slice(None)))     # Bottom edge
    ]
    
    for check_region, fill_region in edge_checks:
        if np.any(check_region == 0):
            hand_mask[fill_region] = 255
    
    return image, hand, hand_mask


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_size: Tuple[int, int] = (11, 11),
    sigma: float = 0
) -> np.ndarray:
    """
    Apply Gaussian blur for noise reduction.
    
    Args:
        image: Input image
        kernel_size: Size of the Gaussian kernel (must be odd numbers)
        sigma: Gaussian kernel standard deviation (0 = auto-calculate from kernel size)
        
    Returns:
        Blurred image
    """
    return cv2.GaussianBlur(image, kernel_size, sigma)


def calculate_adaptive_canny_thresholds(
    image: np.ndarray,
    sigma: float = 0.33
) -> Tuple[int, int]:
    """
    Calculate adaptive Canny edge detection thresholds based on image median.
    
    This implements the Canny edge detection threshold selection method
    proposed by John Canny, using the median pixel intensity as a reference.
    
    Args:
        image: Input image (should be blurred first)
        sigma: Percentage variation around median (0.33 = ±33%)
        
    Returns:
        Tuple of (lower_threshold, upper_threshold)
    """
    v = np.median(image)
    lower_thresh = int(max(0, (1.0 - sigma) * v))
    upper_thresh = int(min(255, (1.0 + sigma) * v))
    
    return lower_thresh, upper_thresh


def match_rotation_for_mask(
    original_mask_image: np.ndarray,
    reference_image: np.ndarray
) -> np.ndarray:
    """
    Rotate mask to match reference image orientation.
    
    This is useful when you have a mask that needs to match the rotation
    applied to another image.
    
    Args:
        original_mask_image: Mask image to rotate
        reference_image: Reference image (already rotated)
        
    Returns:
        Rotated mask image
    """
    # Check if rotation is needed by comparing aspect ratios
    ref_height, ref_width = reference_image.shape[:2]
    mask_height, mask_width = original_mask_image.shape[:2]
    
    # If aspect ratios are different, rotation was applied
    if (ref_height < ref_width) != (mask_height < mask_width):
        # Apply same rotation (90° counterclockwise as default)
        original_mask_image = cv2.rotate(original_mask_image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    
    return original_mask_image
