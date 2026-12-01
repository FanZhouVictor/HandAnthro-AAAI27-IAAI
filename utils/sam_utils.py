"""
SAM (Segment Anything Model) utilities.

Provides functions for working with SAM masks and preparing SAM inputs.
"""

import cv2
import numpy as np
from .config import ProcessingConfig
from .geometry_utils import calculate_midpoint, calculate_point_on_line

# DEBUG control for this module
DEBUG = ProcessingConfig.DEBUG_UTILS


def _debug_print(msg: str, **kwargs):
    """Print DEBUG message if DEBUG is enabled for this module."""
    if DEBUG:
        print(msg, **kwargs)


def get_best_score_mask(masks, scores):
    """
    Select the best mask from SAM predictions based on confidence scores.

    Args:
        masks: Array of mask predictions from SAM
        scores: Corresponding confidence scores

    Returns:
        numpy.ndarray: Best mask (2D array)
    """
    _debug_print(f"[DEBUG get_best_score_mask] Input masks.shape: {masks.shape}, scores: {scores}", flush=True)

    temp = 0
    bidx = 0
    for idx in range(0, len(scores)):
        score = scores[idx]
        if score > temp:
            temp = score
            bidx = idx

    _debug_print(f"[DEBUG get_best_score_mask] Best mask index: {bidx}, score: {scores[bidx]}", flush=True)

    # Ensure the returned mask is a 2D array
    best_mask = masks[bidx]
    _debug_print(f"[DEBUG get_best_score_mask] Before squeeze - best_mask.shape: {best_mask.shape}", flush=True)

    best_mask = np.squeeze(best_mask)  # Remove dimensions of size 1
    _debug_print(f"[DEBUG get_best_score_mask] After squeeze - best_mask.shape: {best_mask.shape}", flush=True)

    return best_mask


def expand_mask(mask, expansion_size=None):
    """
    Expand mask using morphological dilation.

    Args:
        mask: Input mask (2D numpy array)
        expansion_size: Expansion size in pixels. If None, uses default from config.

    Returns:
        numpy.ndarray: Expanded mask
    """
    if expansion_size is None:
        expansion_size = ProcessingConfig.MASK_EXPANSION_DEFAULT

    kernel = np.ones((expansion_size*2+1, expansion_size*2+1), np.uint8)
    expanded_mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    return expanded_mask


def create_mask_image_cv2(mask, expand=False, expansion_size=None):
    """
    Create mask image directly using cv2, replacing matplotlib rendering.

    Functionally equivalent to: show_mask_ex + matplotlib save
    Performance improvement: 20-80x faster

    Args:
        mask: Boolean mask array, may be multi-dimensional
        expand: Whether to expand the mask
        expansion_size: Expansion size. If None, uses default value from config.

    Returns:
        mask_image: BGR format image (white background, black mask), pixel-perfect match with matplotlib output
    """
    if expansion_size is None:
        expansion_size = ProcessingConfig.MASK_EXPANSION_DEFAULT

    # 1. Process mask dimensions (same logic as show_mask_ex)
    mask = np.squeeze(mask)
    if mask.ndim > 2:
        mask = mask[0] if mask.shape[0] == 1 else mask

    # 2. Expand mask (if needed)
    if expand:
        mask = expand_mask(mask, expansion_size=expansion_size)

    # 3. Create white background image (simulating matplotlib's white background)
    h, w = mask.shape[:2]
    mask_image = np.ones((h, w, 3), dtype=np.uint8) * 255  # White background

    # 4. Set mask region to black (simulating show_mask_ex's black mask effect)
    mask_image[mask > 0] = [0, 0, 0]  # BGR black

    return mask_image


def show_mask_ex(mask, ax, random_color=False, expand=False, expansion_size=None):
    """
    Display mask using matplotlib (DEPRECATED - kept for backward compatibility).

    Note: This function has been replaced by create_mask_image_cv2, which is 20-80x faster.
          This function is kept for backward compatibility.
          New code should use the create_mask_image_cv2 function.

    Args:
        mask: Boolean mask array
        ax: matplotlib axes object
        random_color: Whether to use random color
        expand: Whether to expand mask
        expansion_size: Expansion size. If None, uses default value from config.

    Returns:
        mask_image: RGBA format mask image
    """
    if expansion_size is None:
        expansion_size = ProcessingConfig.MASK_EXPANSION_DEFAULT

    _debug_print(f"[DEBUG show_mask_ex] Input mask.shape: {mask.shape}, mask.ndim: {mask.ndim}", flush=True)

    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([0, 0, 0, 255])

    # Fix: Ensure mask is a 2D array, remove all dimensions of size 1
    mask = np.squeeze(mask)
    _debug_print(f"[DEBUG show_mask_ex] After squeeze - mask.shape: {mask.shape}, mask.ndim: {mask.ndim}", flush=True)

    # If still not 2D after squeeze, take the first two dimensions
    if mask.ndim > 2:
        _debug_print(f"[DEBUG show_mask_ex] mask.ndim > 2, taking first slice", flush=True)
        mask = mask[0] if mask.shape[0] == 1 else mask
        _debug_print(f"[DEBUG show_mask_ex] After slicing - mask.shape: {mask.shape}", flush=True)

    h, w = mask.shape[:2]
    _debug_print(f"[DEBUG show_mask_ex] h={h}, w={w}", flush=True)

    if expand:
        mask = expand_mask(mask, expansion_size=expansion_size)
        _debug_print(f"[DEBUG show_mask_ex] After expand - mask.shape: {mask.shape}", flush=True)

    _debug_print(f"[DEBUG show_mask_ex] Before reshape - mask.shape: {mask.shape}", flush=True)
    _debug_print(f"[DEBUG show_mask_ex] Reshaping to ({h}, {w}, 1)", flush=True)

    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    _debug_print(f"[DEBUG show_mask_ex] After multiplication - mask_image.shape: {mask_image.shape}", flush=True)

    ax.axis('off')
    ax.imshow(mask_image)
    return mask_image


def prepare_sam_input_points(image_width, image_height, hand_keypoints=None):
    """
    Prepare input points and labels for SAM model.

    Positive prompts are the 21 MediaPipe landmarks (m0..m20); negative
    prompts reuse the four adaptive paper-region locations computed as in the
    paper-mask stage. When landmarks are unavailable, falls back to a single
    center positive point with fixed image-fraction corner negatives.

    Args:
        image_width: Image width
        image_height: Image height
        hand_keypoints: Hand keypoint array from MediaPipe. If None or invalid,
                       uses default center point.

    Returns:
        tuple: (input_points, input_labels)
            - input_points: numpy array containing all input points [[x, y], ...]
            - input_labels: numpy array with labels (1=positive, 0=negative)
    """
    # Import here to avoid circular dependency
    from .mediapipe_utils import compute_adaptive_paper_corner_points

    n_landmarks = ProcessingConfig.MEDIAPIPE_EXPECTED_KEYPOINTS  # 21 (m0..m20)

    if hand_keypoints is not None and len(hand_keypoints) >= n_landmarks:
        # Positive prompts: the 21 MediaPipe landmarks m0..m20 (any extra
        # auxiliary rows, such as the offset wrist point, are not used here).
        positive_points = np.asarray(hand_keypoints)[:n_landmarks]

        # Negative prompts: reuse the four adaptive paper-region locations
        # from the paper-mask stage (same construction as
        # AdaptiveMediaPipePaperDetectorV2).
        negative_points = compute_adaptive_paper_corner_points(
            hand_keypoints, image_width, image_height
        )
    else:
        # Fallback when MediaPipe landmarks are unavailable: single center
        # positive point plus fixed image-fraction corner negatives.
        if hand_keypoints is not None:
            print(f"Warning: Expected at least {n_landmarks} keypoints "
                  f"but got {len(hand_keypoints)}, using center point instead")
        positive_points = np.array([[
            image_width / 2,
            image_height * ProcessingConfig.SAM_CENTER_POINT_Y_OFFSET / 2
        ]])
        negative_points = np.array([
            [image_width * x, image_height * y]
            for x, y in ProcessingConfig.SAM_CORNER_NEGATIVE_SAMPLES
        ])

    # Merge positive and negative sample points
    input_points = np.vstack([positive_points, negative_points])

    # Create labels
    positive_labels = np.ones(len(positive_points), dtype=np.int32)
    negative_labels = np.zeros(len(negative_points), dtype=np.int32)
    input_labels = np.concatenate([positive_labels, negative_labels])

    return input_points, input_labels


def generate_hand_mask(
    image: np.ndarray,
    predictor,
    skip_set_image: bool = False,
    return_expanded: bool = False,
    expansion_size: int = None,
    enable_mediapipe: bool = True,
    verbose: bool = False,
    hand_keypoints: np.ndarray = None
):
    """
    Unified hand mask generation function using SAM with optional MediaPipe integration.

    This function consolidates the logic from multiple get_hand_mask_by_SAM implementations
    across different modules, providing a consistent interface.

    Args:
        image: Input image (BGR format)
        predictor: SAM predictor object
        skip_set_image: If True, skip calling predictor.set_image() (optimization for multiple calls)
        return_expanded: If True, return both original and expanded masks; if False, return only original
        expansion_size: Expansion size for mask dilation. If None, uses MASK_EXPANSION_LAMA from config
        enable_mediapipe: If True, use MediaPipe keypoints for SAM; if False, use center point fallback
        verbose: If True, print detailed debug information
        hand_keypoints: Optional pre-computed MediaPipe hand keypoints (for optimization)
                       If provided, skips MediaPipe computation

    Returns:
        If return_expanded=False:
            mask_image: Original mask image (white background, black mask)
        If return_expanded=True:
            tuple: (original_mask_image, expanded_mask_image)

    Example:
        # Simple usage (background removal)
        mask = generate_hand_mask(image, predictor)

        # Advanced usage (perspective transformation with inpainting)
        original_mask, expanded_mask = generate_hand_mask(
            image, predictor,
            skip_set_image=True,
            return_expanded=True,
            expansion_size=15
        )
    """
    # Import here to avoid circular dependency
    from .mediapipe_utils import get_hand_keypoints_from_mediapipe

    if expansion_size is None:
        expansion_size = ProcessingConfig.MASK_EXPANSION_LAMA

    if verbose:
        print(f"[generate_hand_mask] Starting with MediaPipe={'ON' if enable_mediapipe else 'OFF'}")

    # Set image for SAM if not skipped
    if not skip_set_image:
        if verbose:
            print(f"[generate_hand_mask] Setting image for SAM predictor")
        predictor.set_image(image)

    height, width, _ = image.shape

    # Prepare input points for SAM
    if enable_mediapipe:
        # Use pre-computed keypoints if available (optimization)
        if hand_keypoints is not None:
            if verbose:
                print(f"[generate_hand_mask] Using pre-computed MediaPipe keypoints ({len(hand_keypoints)} pts)")
            input_point, input_label = prepare_sam_input_points(width, height, hand_keypoints)
        else:
            # Compute keypoints if not provided
            if verbose:
                print(f"[generate_hand_mask] Getting MediaPipe keypoints")

            hand_keypoints, success = get_hand_keypoints_from_mediapipe(
                image, width, height,
                enable_preprocessing=True,
                verbose=verbose
            )

            if success and hand_keypoints is not None:
                if verbose:
                    print(f"[generate_hand_mask] MediaPipe successful, got {len(hand_keypoints)} keypoints")
                input_point, input_label = prepare_sam_input_points(width, height, hand_keypoints)
            else:
                if verbose:
                    print(f"[generate_hand_mask] MediaPipe failed, using center point fallback")
                input_point, input_label = prepare_sam_input_points(width, height, None)
    else:
        if verbose:
            print(f"[generate_hand_mask] MediaPipe disabled, using center point")
        input_point, input_label = prepare_sam_input_points(width, height, None)

    # Run SAM prediction
    if verbose:
        print(f"[generate_hand_mask] Running SAM prediction with {len(input_point)} points")

    masks, scores, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=False,
    )

    if verbose:
        print(f"[generate_hand_mask] SAM prediction complete, masks.shape: {masks.shape}, scores: {scores}")

    # Select best mask
    mask = get_best_score_mask(masks, scores)

    # Create original mask image
    original_mask_image = create_mask_image_cv2(mask, expand=False)

    if verbose:
        print(f"[generate_hand_mask] Created original mask image with shape: {original_mask_image.shape}")

    if return_expanded:
        # Create expanded mask image
        expanded_mask_image = create_mask_image_cv2(mask, expand=True, expansion_size=expansion_size)
        if verbose:
            print(f"[generate_hand_mask] Created expanded mask image with expansion_size={expansion_size}")
        return original_mask_image, expanded_mask_image
    else:
        return original_mask_image
