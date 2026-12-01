import cv2
import os
import numpy as np
from PIL import Image
# matplotlib is now optional - only needed for backward compatibility with ax parameter
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available. show_mask_ex will not support ax parameter.")

# Import shared utilities to eliminate code duplication
from utils import (
    ProcessingConfig,
    PathManager,
    get_device,
    fft_to_img,
    invert_colors,
    delete_files,
    get_best_score_mask,
    expand_mask,
    create_mask_image_cv2,
    show_mask_ex,
    prepare_sam_input_points,
    get_hand_keypoints_from_mediapipe,
    calculate_midpoint,
    calculate_point_on_line,
    generate_hand_mask,
    init_sam_model,
    apply_mask_to_image,
)

# from segment_anything import sam_model_registry, SamPredictor
from segment_anything_hq import sam_model_registry, SamPredictor
from lama_cleaner.model_manager import ModelManager
from lama_cleaner.schema import Config
from transformers.utils import move_cache

# DEBUG control for this module
DEBUG = ProcessingConfig.DEBUG_BACKGROUND_REMOVAL


def _debug_print(msg: str, **kwargs):
    """Print DEBUG message if DEBUG is enabled for this module."""
    if DEBUG:
        print(msg, **kwargs)


# ==============================================================================
# DEPRECATED: generate_image_names() - Use PathManager instead
# ==============================================================================
# This function has been replaced by PathManager class from utils.config
# Example migration:
#   Old: paths = generate_image_names(image_path, temp_files_path)
#   New: path_mgr = PathManager(image_path, temp_files_path)
#        paths = path_mgr.get_all_background_removal_paths()
# ==============================================================================


# ==============================================================================
# NOTE: Duplicate functions removed - now imported from utils module
# The following functions are now in utils/:
# - fft_to_img (utils/image_utils.py)
# - get_best_score_mask (utils/sam_utils.py)
# - expand_mask (utils/sam_utils.py)
# - create_mask_image_cv2 (utils/sam_utils.py)
# - show_mask_ex (utils/sam_utils.py)
# - preprocess_image_for_detection (utils/mediapipe_utils.py)
# - get_hand_keypoints_from_mediapipe (utils/mediapipe_utils.py)
# - calculate_midpoint (utils/geometry_utils.py)
# - calculate_point_on_line (utils/geometry_utils.py)
# - calculate_finger_gap_intersection_points (utils/mediapipe_utils.py)
# - prepare_sam_input_points (utils/sam_utils.py)
# ==============================================================================


# ==============================================================================
# DEPRECATED: get_hand_mask_by_SAM() - Use generate_hand_mask() from utils instead
# ==============================================================================
# This function has been replaced by the unified generate_hand_mask() in utils.sam_utils
# The new function consolidates logic from multiple implementations and provides
# a consistent interface across all modules.
#
# Example migration:
#   Old: mask = get_hand_mask_by_SAM(image, predictor, save_path, save_intermediate=True)
#   New: mask = generate_hand_mask(image, predictor, verbose=True)
#        if save_intermediate:
#            cv2.imwrite(save_path, mask)
# ==============================================================================


# ============================================================================
# CUSTOM KERNEL FUNCTION - COMPLETELY COMMENTED OUT (NOT USED)
# ============================================================================
# This function was previously used to remove shadows using a custom kernel
# It has been disabled to improve performance (saves 30-80ms per image)
# The SAM mask is now used directly without kernel processing
# ============================================================================

# def apply_custom_kernel(img_mask_path, kerneled_mask_path, apply_kernel=False):
#     """
#     Apply custom kernel to remove shadows from mask image
#
#     Args:
#         img_mask_path: Input mask image path
#         kerneled_mask_path: Output kerneled mask image path
#         apply_kernel: If False, skip processing and just copy the file
#
#     Returns:
#         output_image: Processed image (or original if apply_kernel=False)
#     """
#     # Optimization: Skip entire function if apply_kernel is False
#     if not apply_kernel:
#         # Just copy the file without processing
#         image = cv2.imread(img_mask_path)
#         cv2.imwrite(kerneled_mask_path, image)
#         print(0)  # No changes made
#         return image
#
#     # Original implementation (only runs if apply_kernel=True)
#     image = cv2.imread(img_mask_path, )
#     height, width = image.shape[:2]
#     output_image = image.copy()
#     change_count = 0
#
#     # Commented out code for removing shadows using custom kernel
#     # for i in range(1, height-1):
#     #     for j in range(1, width-1):
#     #         check_color = np.all(output_image[i, j] == 255) or np.all(output_image[i, j] == 0)
#     #         if not check_color:
#     #             if np.sum(output_image[i, j]) > 255:
#     #                 output_image[i, j] = [255, 255, 255]
#     #             else:
#     #                 output_image[i, j] = [0, 0, 0]
#
#     #         neighborhood = output_image[i-1:i+2, j-1:j+2]
#     #         center_pixel = neighborhood[1, 1]
#
#     #         non_black_count = 0
#     #         for m in range(3):
#     #             for n in range(3):
#     #                 if m == 1 and n == 1:
#     #                     continue
#     #                 pixel = neighborhood[m, n]
#     #                 if pixel[0] == 255:
#     #                     non_black_count += 1
#
#     #         if non_black_count > 6:
#     #             output_image[i, j] = [255, 255, 255]
#     #             change_count += 1
#     #         if non_black_count < 2:
#     #             output_image[i, j] = [0, 0, 0]
#     #             change_count += 1
#
#     print(change_count)
#     cv2.imwrite(kerneled_mask_path, output_image)
#     return output_image


# ============================================================================
# COMMENTED OUT: Original slow implementation with nested loops
# ============================================================================
# def retain_black_areas(img_hand, img_mask_path, output_path):
#     """
#     Original implementation: ~100-300ms for 1280x1026 image
#     Uses nested loops - SLOW!
#     """
#     height, width = img_hand.shape[:2]
#     img_mask = cv2.imread(img_mask_path, )
#
#     if img_hand.shape != img_mask.shape:
#         img_mask = cv2.resize(img_mask, (img_hand.shape[1], img_hand.shape[0]))
#
#     output_img = np.ones_like(img_hand) * 255
#     for i in range(1, height-1):
#         for j in range(1, width-1):
#             if img_mask[i, j][0] < 100 or img_mask[i, j][1] < 100 or img_mask[i, j][2] < 100:
#                 output_img[i, j] = img_hand[i, j]
#
#     cv2.imwrite(output_path, output_img)


# ==============================================================================
# NOTE: retain_black_areas_vectorized() moved to utils/image_utils.py
# Now available as apply_mask_to_image() with enhanced functionality
# - 50-100x faster than loop-based approach (vectorized NumPy operations)
# - Supports configurable background color and mask threshold
# - Better naming and comprehensive documentation
# ==============================================================================
# NOTE: get_file_paths() moved to utils/file_utils.py
# Now available as get_file_paths() from utils module
# ==============================================================================


# ==============================================================================
# DEPRECATED: set_hq_sam_model() - Use init_sam_model() from utils instead
# ==============================================================================
# This function has been replaced by init_sam_model() in utils.model_utils
# The new function provides unified model initialization across all modules.
#
# Example migration:
#   Old: predictor = set_hq_sam_model(model_path)
#   New: predictor = init_sam_model(model_path)
#
# For better performance with model caching:
#   from utils import get_cached_sam_model
#   predictor = get_cached_sam_model(model_path)  # Avoids reloading on subsequent calls
# ==============================================================================

def set_hq_sam_model(model_path):
    """
    DEPRECATED: Use init_sam_model() from utils.model_utils instead.

    This function is kept for backward compatibility but simply wraps the new implementation.
    """
    return init_sam_model(model_path)


def process_background_hand_image(
    image_path: str,
    predictor,
    output_path: str,
    temp_files_path: str = None,
    del_process_files: bool = True,
    save_intermediate: bool = False,
    perspective_mask_path: str = None,
    timing_collector: dict = None
) -> str:
    """
    Process the background of the hand image using the given predictor and generate the resulting image.

    OPTIMIZED: Now automatically checks for transformed mask from perspective transformation step.
               If found, reuses it (skips SAM computation entirely). Falls back to MediaPipe+SAM if not found.

    Args:
        image_path (str): Path to the input image.
        predictor: The predictor object used to generate the hand mask.
        output_path (str): Path to save the output image.
        temp_files_path (str, optional): Path to store temporary intermediate files.
                                         If None, uses ProcessingConfig.DEFAULT_TEMP_PATH.
        del_process_files (bool, optional): Whether to delete the intermediate generated files, default is True.
        save_intermediate (bool, optional): Whether to save intermediate mask files to disk, default is True.
                                           Set to False for better performance when intermediate files are not needed.
        perspective_mask_path (str, optional): Explicit path to the perspective-transformed mask.
                                              If provided, uses this instead of trying to auto-detect.

    Returns:
        str: Path to the generated output image.

    Raises:
        FileNotFoundError: This error is thrown if the input image does not exist.
        Exception: If other errors occur during processing, a general exception is thrown.

    Example:
        >>> predictor = set_hq_sam_model("model_checkpoint.pth")
        >>> # With intermediate files (default behavior)
        >>> process_background_hand_image(image_path="hand.jpg", predictor=predictor, output_path="processed_hand.jpg")
        >>>
        >>> # Without intermediate files (faster, uses less disk I/O)
        >>> process_background_hand_image(image_path="hand.jpg", predictor=predictor, output_path="processed_hand.jpg", save_intermediate=False)
    """
    # Use default temp path from config if not specified
    if temp_files_path is None:
        temp_files_path = ProcessingConfig.DEFAULT_TEMP_PATH

    _debug_print(f"\n{'='*80}", flush=True)
    _debug_print(f"[DEBUG process_background_hand_image] Starting background removal", flush=True)
    _debug_print(f"[DEBUG process_background_hand_image] Input image_path: {image_path}", flush=True)
    _debug_print(f"[DEBUG process_background_hand_image] Output output_path: {output_path}", flush=True)
    _debug_print(f"[DEBUG process_background_hand_image] Temp files path: {temp_files_path}", flush=True)
    _debug_print(f"[DEBUG process_background_hand_image] Save intermediate files: {save_intermediate}", flush=True)
    _debug_print(f"{'='*80}\n", flush=True)

    import time
    _tc = timing_collector

    move_cache()

    # REFACTORED: Use PathManager for unified path generation
    path_mgr = PathManager(image_path, temp_files_path)
    used_file_paths = path_mgr.get_all_background_removal_paths()
    _debug_print(f"[DEBUG process_background_hand_image] Generated file paths: {used_file_paths}")

    # OPTIMIZED: Check if transformed mask exists from perspective transformation step
    if perspective_mask_path is None:
        # Auto-detect: Try to find mask based on image filename
        image_file_name = os.path.basename(image_path).split('.')[0]

        # FIX: Remove "_Perspective_Transformation_Output" suffix if present
        if image_file_name.endswith('_Perspective_Transformation_Output'):
            image_file_name = image_file_name[:-len('_Perspective_Transformation_Output')]

        # FIX: Remove "_pt" suffix if present (added during perspective transformation)
        if image_file_name.endswith('_pt'):
            image_file_name = image_file_name[:-len('_pt')]

        # Use PathManager to get perspective mask path
        temp_path_mgr = PathManager(os.path.join(temp_files_path, image_file_name + ".jpg"), temp_files_path)
        perspective_mask_path = temp_path_mgr.perspective_mask_path()

    print(f"\n[OPTIMIZATION] Checking for transformed mask from perspective transformation step...", flush=True)
    print(f"[OPTIMIZATION] Looking for: {perspective_mask_path}", flush=True)

    # BR1: Check/load cached mask from PT step, then load the input image.
    # Only run FFT preprocessing if we actually need the SAM fallback — when
    # the cached mask is used, apply_mask_to_image consumes the raw image and
    # FFT has no measurable effect on downstream MAE (verified 2026-04-21 in
    # new_exp/bw_fft_ablation/: delta-MAE = -0.004 mm over 732 images).
    _t0 = time.time()
    mask_image = None
    br_used_cached_mask = False
    if os.path.exists(perspective_mask_path):
        # OPTIMIZATION SUCCESS: Reuse mask from perspective transformation
        print(f"[OPTIMIZATION] ✓✓✓ Found transformed mask! Reusing it (SKIPPING SAM computation!)", flush=True)
        print(f"[OPTIMIZATION] Loading mask from: {perspective_mask_path}", flush=True)
        mask_image = cv2.imread(perspective_mask_path)
        if mask_image is not None:
            br_used_cached_mask = True
            print(f"[OPTIMIZATION] Loaded mask shape: {mask_image.shape}", flush=True)
            print(f"[OPTIMIZATION] Time saved: ~0.5-2 seconds (one SAM computation eliminated!)\n", flush=True)
        else:
            print(f"[WARNING] Failed to load mask from {perspective_mask_path}, falling back to MediaPipe+SAM", flush=True)

    if mask_image is not None:
        # Cache hit: load raw image; FFT preprocessing is unnecessary for apply_mask_to_image.
        image = cv2.imread(image_path)
    else:
        # SAM fallback needs the FFT-filtered image for robust point-prompt behavior.
        image = fft_to_img(image_path)
    _debug_print(f"[DEBUG process_background_hand_image] Loaded image.shape: {image.shape}")

    if _tc is not None:
        _tc['BR1_mask_load_s'] = round(time.time() - _t0, 4)
        _tc['br_used_cached_mask'] = br_used_cached_mask

    # BR2: SAM fallback (only if cached mask not available)
    if mask_image is None:
        print(f"[OPTIMIZATION] ✗ Transformed mask not found. Falling back to MediaPipe+SAM computation.", flush=True)
        print(f"[OPTIMIZATION] (This is normal if perspective transformation was not run first)\n", flush=True)

        save_hand_path = path_mgr.sam_hand_path()
        _debug_print(f"[DEBUG process_background_hand_image] Calling generate_hand_mask (FALLBACK)...")

        _t0 = time.time()
        mask_image = generate_hand_mask(
            image,
            predictor,
            skip_set_image=False,
            return_expanded=False,
            expansion_size=ProcessingConfig.MASK_EXPANSION_HAND,
            enable_mediapipe=True,
            verbose=True
        )
        if _tc is not None:
            _tc['BR2_sam_fallback_s'] = round(time.time() - _t0, 4)
        _debug_print(f"[DEBUG process_background_hand_image] SAM mask generated, shape: {mask_image.shape}")

        if save_intermediate:
            cv2.imwrite(save_hand_path, mask_image)
            _debug_print(f"[DEBUG process_background_hand_image] Saved mask to: {save_hand_path}")
    else:
        if _tc is not None:
            _tc['BR2_sam_fallback_s'] = 0.0

    # ========================================================================
    # CUSTOM KERNEL STEP COMPLETELY SKIPPED (COMMENTED OUT)
    # ========================================================================
    # save_kerneled = used_file_paths[2]
    # print(f"[DEBUG process_background_hand_image] Calling apply_custom_kernel...")
    # apply_custom_kernel(save_hand_path, save_kerneled, apply_kernel=False)
    # print(f"[DEBUG process_background_hand_image] Kerneled mask saved to: {save_kerneled}")

    # Instead of using kerneled mask from disk, use the mask image directly from memory
    _debug_print(f"[DEBUG process_background_hand_image] Skipping custom kernel, using mask directly")

    # OPTIMIZED: Use mask image directly from memory instead of reading from disk
    _debug_print(f"[DEBUG process_background_hand_image] Calling apply_mask_to_image (OPTIMIZED)...")
    # BR3: Apply mask to image (vectorized)
    _t0 = time.time()
    apply_mask_to_image(image, mask_image, output_path=output_path, save_output=True)
    if _tc is not None:
        _tc['BR3_apply_mask_s'] = round(time.time() - _t0, 4)
    _debug_print(f"[DEBUG process_background_hand_image] Final output saved to: {output_path}")

    if del_process_files:
        _debug_print(f"[DEBUG process_background_hand_image] Deleting intermediate files...")
        delete_files(used_file_paths)

        # OPTIMIZED: Also delete the perspective mask if it exists (from perspective transformation step)
        if os.path.exists(perspective_mask_path):
            try:
                os.remove(perspective_mask_path)
                print(f"[OPTIMIZATION] ✓ Deleted reused Perspective_Mask: {perspective_mask_path}", flush=True)
            except Exception as e:
                print(f"[WARNING] Could not delete Perspective_Mask {perspective_mask_path}: {e}", flush=True)

    _debug_print(f"\n[DEBUG process_background_hand_image] Background removal completed successfully\n")
    return output_path