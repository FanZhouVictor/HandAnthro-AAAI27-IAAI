"""
Model initialization utilities for hand keypoints prediction system.

This module provides unified model initialization functions for SAM and LaMa models,
eliminating duplication across different modules.

REFACTORED: Integrated LaMa image inpainting utilities from lama_utils.py
This consolidates all model-related operations (initialization + usage) in one place.
"""

import cv2
import numpy as np
import torch
from typing import Any
from segment_anything_hq import sam_model_registry, SamPredictor
from lama_cleaner.model_manager import ModelManager as LamaModelManager
from lama_cleaner.schema import Config as LamaConfig
from transformers.utils import move_cache

from .device_utils import get_device
from .config import ProcessingConfig

# DEBUG control for this module
DEBUG = ProcessingConfig.DEBUG_UTILS


def _debug_print(msg: str, **kwargs):
    """Print DEBUG message if DEBUG is enabled for this module."""
    if DEBUG:
        print(msg, **kwargs)


def init_sam_model(model_path: str) -> SamPredictor:
    """
    Initialize SAM (Segment Anything Model) HQ predictor.

    Args:
        model_path: Path to the SAM model checkpoint file

    Returns:
        SamPredictor: Initialized SAM predictor ready for inference

    Example:
        predictor = init_sam_model("path/to/sam_hq_vit_h.pth")
        predictor.set_image(image)
        masks, scores, _ = predictor.predict(...)
    """
    device = get_device()

    # Load model weights
    state_dict = torch.load(model_path, map_location=device)

    # Create SAM model (VIT-H architecture)
    sam = sam_model_registry["vit_h"]()
    sam.load_state_dict(state_dict)
    sam.to(device=device)

    # Wrap in predictor
    predictor = SamPredictor(sam)

    return predictor


def init_lama_model() -> tuple:
    """
    Initialize LaMa (Large Mask Inpainting) model for image inpainting.

    Returns:
        tuple: (lama_model, lama_config)
            - lama_model: Initialized LaMa model manager
            - lama_config: Configuration object for LaMa inpainting

    Example:
        lama, config = init_lama_model()
        result = lama(image, mask, config)
    """
    device = get_device()

    # Move transformers cache if needed
    move_cache()

    # Initialize LaMa model
    lama = LamaModelManager(name='lama', device=device)

    # Create configuration
    config = LamaConfig(
        ldm_steps=ProcessingConfig.LAMA_LDM_STEPS,
        hd_strategy=ProcessingConfig.LAMA_HD_STRATEGY,
        hd_strategy_crop_margin=ProcessingConfig.LAMA_HD_STRATEGY_CROP_MARGIN,
        hd_strategy_crop_trigger_size=ProcessingConfig.LAMA_HD_STRATEGY_CROP_TRIGGER_SIZE,
        hd_strategy_resize_limit=ProcessingConfig.LAMA_HD_STRATEGY_RESIZE_LIMIT
    )

    return lama, config


def init_sam_and_lama(sam_model_path: str) -> tuple:
    """
    Initialize both SAM and LaMa models together.

    This is a convenience function for workflows that need both models,
    such as hand removal with inpainting in perspective transformation.

    Args:
        sam_model_path: Path to the SAM model checkpoint file

    Returns:
        tuple: (sam_predictor, lama_model, lama_config)
            - sam_predictor: Initialized SAM predictor
            - lama_model: Initialized LaMa model manager
            - lama_config: Configuration object for LaMa inpainting

    Example:
        predictor, lama, config = init_sam_and_lama("path/to/sam_hq_vit_h.pth")
        # Use predictor for segmentation
        # Use lama and config for inpainting
    """
    predictor = init_sam_model(sam_model_path)
    lama, config = init_lama_model()

    return predictor, lama, config


class ModelCache:
    """
    Simple cache for model instances to avoid reloading.

    This class helps avoid repeatedly loading models from disk,
    which can be time-consuming.

    Example:
        cache = ModelCache()
        predictor = cache.get_sam_model("path/to/model.pth")
        # Second call will return cached instance
        predictor2 = cache.get_sam_model("path/to/model.pth")
        assert predictor is predictor2
    """

    def __init__(self):
        self._sam_cache = {}
        self._lama_cache = None
        self._lama_config_cache = None

    def get_sam_model(self, model_path: str) -> SamPredictor:
        """
        Get SAM model from cache or load if not cached.

        Args:
            model_path: Path to SAM model checkpoint

        Returns:
            SamPredictor: Cached or newly loaded SAM predictor
        """
        if model_path not in self._sam_cache:
            self._sam_cache[model_path] = init_sam_model(model_path)
        return self._sam_cache[model_path]

    def get_lama_model(self) -> tuple:
        """
        Get LaMa model from cache or load if not cached.

        Returns:
            tuple: (lama_model, lama_config)
        """
        if self._lama_cache is None:
            self._lama_cache, self._lama_config_cache = init_lama_model()
        return self._lama_cache, self._lama_config_cache

    def get_sam_and_lama(self, sam_model_path: str) -> tuple:
        """
        Get both SAM and LaMa models from cache or load if not cached.

        Args:
            sam_model_path: Path to SAM model checkpoint

        Returns:
            tuple: (sam_predictor, lama_model, lama_config)
        """
        predictor = self.get_sam_model(sam_model_path)
        lama, config = self.get_lama_model()
        return predictor, lama, config

    def clear_cache(self):
        """Clear all cached models to free memory."""
        self._sam_cache.clear()
        self._lama_cache = None
        self._lama_config_cache = None


# Create a global model cache instance
_global_model_cache = ModelCache()


def get_cached_sam_model(model_path: str) -> SamPredictor:
    """
    Get SAM model using global cache.

    This is a convenience function for using the global model cache.

    Args:
        model_path: Path to SAM model checkpoint

    Returns:
        SamPredictor: Cached or newly loaded SAM predictor
    """
    return _global_model_cache.get_sam_model(model_path)


def get_cached_lama_model() -> tuple:
    """
    Get LaMa model using global cache.

    This is a convenience function for using the global model cache.

    Returns:
        tuple: (lama_model, lama_config)
    """
    return _global_model_cache.get_lama_model()


def get_cached_sam_and_lama(sam_model_path: str) -> tuple:
    """
    Get both models using global cache.

    This is a convenience function for using the global model cache.

    Args:
        sam_model_path: Path to SAM model checkpoint

    Returns:
        tuple: (sam_predictor, lama_model, lama_config)
    """
    return _global_model_cache.get_sam_and_lama(sam_model_path)


def clear_global_model_cache():
    """Clear the global model cache to free memory."""
    _global_model_cache.clear_cache()


def remove_watermark_lama(
    original_image_path: str,
    mask_image_path: str,
    output_image_path: str,
    model: Any,
    config: Any
) -> None:
    """
    Use LaMa model to remove watermarks or inpaint masked regions in images

    Reads the original image and mask image, uses LaMa model for image inpainting, then performs
    binarization processing on the inpainted image, and finally saves the result.

    Processing flow:
    1. Read original image and mask image
    2. Ensure mask is a 2D array (grayscale)
    3. Use LaMa model for image inpainting
    4. Binarize the inpainted inner region (preserve pure black/white pixels)
    5. Save the processed image

    Args:
        original_image_path: Original image path
        mask_image_path: Mask image path (grayscale, regions to inpaint are white)
        output_image_path: Output image path
        model: LaMa model instance (lama_cleaner.model_manager.ModelManager)
        config: LaMa configuration object (lama_cleaner.schema.Config)

    Example:
        >>> from lama_cleaner.model_manager import ModelManager
        >>> from lama_cleaner.schema import Config
        >>> model = ModelManager(name="lama", device="cuda")
        >>> config = Config()
        >>> remove_watermark_lama('input.jpg', 'mask.jpg', 'output.jpg', model, config)
        [DEBUG remove_watermark_lama] Starting...
        [DEBUG remove_watermark_lama] Done
    """
    _debug_print(f"\n[DEBUG remove_watermark_lama] Starting...", flush=True)
    _debug_print(f"[DEBUG remove_watermark_lama] Reading original from: {original_image_path}", flush=True)
    original_image = cv2.imread(original_image_path)
    _debug_print(f"[DEBUG remove_watermark_lama] Original image shape: {original_image.shape if original_image is not None else 'None'}", flush=True)

    _debug_print(f"[DEBUG remove_watermark_lama] Reading mask from: {mask_image_path}", flush=True)
    mask_image = cv2.imread(mask_image_path, cv2.IMREAD_GRAYSCALE)
    _debug_print(f"[DEBUG remove_watermark_lama] Mask image shape (after imread): {mask_image.shape if mask_image is not None else 'None'}", flush=True)

    # Fix: Ensure mask is strictly a 2D array
    # Some OpenCV versions' IMREAD_GRAYSCALE may return (H, W, 1) instead of (H, W)
    if mask_image is not None:
        if mask_image.ndim == 3:
            if mask_image.shape[2] == 1:
                mask_image = mask_image[:, :, 0]  # Convert from (H, W, 1) to (H, W)
                _debug_print(f"[DEBUG remove_watermark_lama] Squeezed mask from 3D to 2D", flush=True)
        mask_image = np.squeeze(mask_image)  # Remove all dimensions of size 1
        _debug_print(f"[DEBUG remove_watermark_lama] Final mask shape: {mask_image.shape}", flush=True)

    _debug_print(f"[DEBUG remove_watermark_lama] Calling lama model...", flush=True)
    inpainted_image = model(original_image, mask_image, config)
    _debug_print(f"[DEBUG remove_watermark_lama] Inpainted image shape: {inpainted_image.shape}", flush=True)

    height, width = inpainted_image.shape[:2]
    output_image = inpainted_image.copy()

    # Vectorized processing: binarize non-pure-black/white pixels (100-1000x speedup)
    # Only process inner region (1:height-1, 1:width-1)
    inner_region = output_image[1:height-1, 1:width-1]

    # Check if pure white (all channels are 255)
    is_white = np.all(inner_region == 255, axis=2)
    # Check if pure black (all channels are 0)
    is_black = np.all(inner_region == 0, axis=2)
    # Pure black or white pixels
    is_pure_color = is_white | is_black

    # For non-pure-color pixels, binarize based on brightness sum
    pixel_sum = np.sum(inner_region, axis=2)
    should_be_white = pixel_sum > 150

    # Create mask, only modify non-pure-color pixels
    mask_to_modify = ~is_pure_color

    # Apply binarization
    inner_region[mask_to_modify & should_be_white] = [255, 255, 255]
    inner_region[mask_to_modify & ~should_be_white] = [0, 0, 0]

    # Update back to original image
    output_image[1:height-1, 1:width-1] = inner_region

    _debug_print(f"[DEBUG remove_watermark_lama] Saving output to: {output_image_path}", flush=True)
    cv2.imwrite(output_image_path, output_image)
    _debug_print(f"[DEBUG remove_watermark_lama] Done\n", flush=True)
