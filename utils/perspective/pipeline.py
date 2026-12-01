"""
Pipeline module for perspective transformation.

This module provides the main orchestration pipeline that combines all
components (paper detection, contour detection, transformation) into a
complete workflow.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from transformers.utils import move_cache

from ..config import ProcessingConfig, PathManager
from ..image_utils import fft_to_img, invert_colors, resize_image
from ..model_utils import remove_watermark_lama
from ..sam_utils import generate_hand_mask
from ..file_utils import delete_files

from .paper_detection import PaperDetector, create_paper_detector
from .contour_detection import A4ContourDetector
from .image_preprocessing import rotate_image_to_vertical, match_rotation_for_mask
from .transformation import perspective_transform


class PerspectiveTransformPipeline:
    """
    Main pipeline for automatic perspective transformation.
    
    This class orchestrates the complete workflow:
    1. Image preprocessing (resize, FFT filter)
    2. MediaPipe hand keypoint detection (computed once, reused in steps 3-4)
    3. Paper mask detection (SAM with MediaPipe keypoints)
    4. Hand mask detection (SAM with MediaPipe keypoints)
    5. Hand region inpainting (LaMa)
    6. A4 corner detection
    7. Perspective transformation
    8. File management
    
    OPTIMIZATION: MediaPipe keypoints are computed once in step 2 and reused
    in both paper detection (step 3) and hand detection (step 4), saving 3-8s per image.
    """
    
    def __init__(
        self,
        paper_detector: Optional[PaperDetector] = None,
        contour_detector: Optional[A4ContourDetector] = None,
        save_intermediates: bool = True,
        debug: bool = False
    ):
        """
        Initialize pipeline with configurable components.
        
        Args:
            paper_detector: Paper detection strategy (default: uses factory from config)
            contour_detector: Contour detection strategy (default: A4ContourDetector)
            save_intermediates: Whether to save intermediate files
            debug: Enable debug output
        """
        self.paper_detector = paper_detector or create_paper_detector()
        self.contour_detector = contour_detector or A4ContourDetector()
        self.save_intermediates = save_intermediates
        self.debug = debug
    
    def _debug_print(self, msg: str, **kwargs):
        """Print debug message if debug is enabled."""
        if self.debug or ProcessingConfig.DEBUG_PERSPECTIVE_TRANSFORMATION:
            print(msg, **kwargs)
    
    def process(
        self,
        image_path: str,
        sam_predictor,
        lama_model,
        lama_config,
        output_path: str,
        temp_dir: str,
        del_process_files: bool = True,
        timing_collector: dict = None
    ) -> str:
        """
        Execute full perspective transformation pipeline.
        
        Args:
            image_path: Path to input image
            sam_predictor: SAM predictor object
            lama_model: LaMa inpainting model
            lama_config: LaMa configuration
            output_path: Path to save final perspective-transformed image
            temp_dir: Directory for intermediate files
            del_process_files: Whether to delete intermediate files
        
        Returns:
            Status message string
        """
        import time
        _tc = timing_collector  # shorthand; None means no recording

        # Move cache to avoid issues
        move_cache()

        # Setup path management
        path_mgr = PathManager(image_path, temp_dir)
        file_paths = path_mgr.get_all_perspective_paths()
        
        # Get all paths
        sam_paper_mask_path = path_mgr.sam_a4_path()
        sam_hand_mask_expanded_path = path_mgr.sam_hand_path()
        sam_hand_mask_inverted_path = path_mgr.sam_hand_mask_path()
        sam_hand_mask_original_path = path_mgr.sam_hand_original_path()
        perspective_mask_path = path_mgr.perspective_mask_path()
        inpaint_path = path_mgr.lama_inpaint_path()
        contour_save_path = path_mgr.contour_path()
        image_resize_path = path_mgr.resize_path()
        
        # Step 1: Resize image
        self._debug_print("[Step 1/7] Resizing image...")
        _t0 = time.time()
        scale_factor = resize_image(image_path, image_resize_path)
        if _tc is not None:
            _tc['PT1_resize_s'] = round(time.time() - _t0, 4)
            _tc['pt_scale_factor'] = scale_factor

        # Step 2: Apply FFT filter
        self._debug_print("[Step 2/7] Applying FFT filter...")
        _t0 = time.time()
        image_bgr = fft_to_img(image_resize_path)  # Returns BGR format
        if _tc is not None:
            _tc['PT2_fft_filter_s'] = round(time.time() - _t0, 4)
        
        # Step 3: Get MediaPipe hand keypoints (ONCE for both paper and hand detection)
        self._debug_print("[Step 3/7] Getting MediaPipe hand keypoints...")
        from ..mediapipe_utils import get_hand_keypoints_from_mediapipe

        height, width = image_bgr.shape[:2]
        print(f"\n[OPTIMIZATION] Computing MediaPipe keypoints once for reuse...", flush=True)
        _t0 = time.time()
        hand_keypoints, mediapipe_success = get_hand_keypoints_from_mediapipe(
            image_bgr, width, height,
            enable_preprocessing=True,
            verbose=True
        )
        if _tc is not None:
            _tc['PT3_mediapipe_detection_s'] = round(time.time() - _t0, 4)
            _tc['pt_mediapipe_success'] = bool(mediapipe_success)
            _tc['pt_mediapipe_keypoints_count'] = len(hand_keypoints) if hand_keypoints is not None else 0

        if not mediapipe_success or hand_keypoints is None:
            return "MediaPipe failed to detect hand. Please ensure hand is clearly visible in the image."

        print(f"[OPTIMIZATION] ✓ MediaPipe keypoints computed ({len(hand_keypoints)} pts)", flush=True)
        print(f"[OPTIMIZATION] These keypoints will be reused for both paper mask and hand mask (saves ~3-8s!)\n", flush=True)
        
        # Step 4: Detect paper mask with SAM (using pre-computed keypoints)
        self._debug_print("[Step 4/7] Detecting paper mask with SAM...")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        sam_predictor.set_image(image_rgb)

        _t0 = time.time()
        self.paper_detector.detect(
            image_bgr,
            sam_predictor,
            save_path=sam_paper_mask_path,
            skip_set_image=True,
            hand_keypoints=hand_keypoints
        )
        if _tc is not None:
            _tc['PT4_sam_paper_mask_s'] = round(time.time() - _t0, 4)
        
        # Step 5: Detect hand mask (using pre-computed keypoints)
        self._debug_print("[Step 5/7] Detecting hand mask with SAM...")
        print(f"[OPTIMIZATION] Generating hand masks (reusing MediaPipe keypoints)...", flush=True)

        _t0 = time.time()
        original_mask_image, expanded_mask_image = generate_hand_mask(
            image_bgr,
            sam_predictor,
            skip_set_image=True,
            return_expanded=True,
            expansion_size=ProcessingConfig.MASK_EXPANSION_LAMA,
            enable_mediapipe=True,
            verbose=True,
            hand_keypoints=hand_keypoints
        )
        if _tc is not None:
            _tc['PT5_sam_hand_mask_s'] = round(time.time() - _t0, 4)

        print(f"[OPTIMIZATION] ✓ Generated original mask and expanded mask", flush=True)
        
        # Save masks
        self._debug_print(f"  Saving original mask to: {sam_hand_mask_original_path}", flush=True)
        cv2.imwrite(sam_hand_mask_original_path, original_mask_image)
        
        self._debug_print(f"  Saving expanded mask to: {sam_hand_mask_expanded_path}", flush=True)
        cv2.imwrite(sam_hand_mask_expanded_path, expanded_mask_image)
        
        # Create and save inverted expanded mask for LaMa inpainting
        expanded_mask_gray = cv2.cvtColor(expanded_mask_image, cv2.COLOR_BGR2GRAY)
        expanded_mask_inverted = invert_colors(expanded_mask_gray)
        self._debug_print(f"  Saving inverted expanded mask to: {sam_hand_mask_inverted_path}", flush=True)
        cv2.imwrite(sam_hand_mask_inverted_path, expanded_mask_inverted)
        
        # Step 6: LaMa inpainting
        self._debug_print("[Step 6/8] Inpainting hand region with LaMa...")
        _t0 = time.time()
        remove_watermark_lama(
            sam_paper_mask_path,
            sam_hand_mask_inverted_path,
            inpaint_path,
            lama_model,
            lama_config
        )
        if _tc is not None:
            _tc['PT6_lama_inpainting_s'] = round(time.time() - _t0, 4)
        
        # Step 7: Detect A4 corners and apply transformation
        self._debug_print("[Step 7/8] Detecting A4 paper corners...")
        _t0 = time.time()
        result = self._detect_and_transform(
            image_resize_path,
            sam_hand_mask_expanded_path,
            inpaint_path,
            output_path,
            contour_save_path,
            original_mask_image,
            perspective_mask_path
        )
        if _tc is not None:
            _tc['PT7_corner_detect_and_warp_s'] = round(time.time() - _t0, 4)

        if result != "Perpective Transformation Success.":
            return result
        
        print(f"[OPTIMIZATION] ✓ Transformed mask saved to: {perspective_mask_path}", flush=True)
        print(f"[OPTIMIZATION] This mask will be reused in background removal step (no SAM recomputation!)\n", flush=True)
        
        # Step 8: Cleanup
        if del_process_files:
            self._debug_print("[Step 8/8] Cleaning up intermediate files...")
            _t0 = time.time()
            file_paths_to_delete = file_paths[:5] + file_paths[6:]  # Skip index 5 (perspective mask)
            print(f"[OPTIMIZATION] Preserving hand_mask_after_PT for reuse in background removal step", flush=True)
            delete_files(file_paths_to_delete)
            if _tc is not None:
                _tc['PT8_cleanup_s'] = round(time.time() - _t0, 4)

        return result
    
    def _detect_and_transform(
        self,
        image_path: str,
        hand_mask_path: str,
        inpainted_mask_path: str,
        output_image_path: str,
        contour_save_path: str,
        original_mask_image: Optional[np.ndarray] = None,
        perspective_mask_path: Optional[str] = None
    ) -> str:
        """
        Detect A4 paper and apply perspective transformation.
        
        This is an internal method that combines corner detection with
        perspective transformation.
        
        Args:
            image_path: Path to input image
            hand_mask_path: Path to hand mask image
            inpainted_mask_path: Path to LaMa inpainted image (for contour detection)
            output_image_path: Path to save transformed image
            contour_save_path: Path to save contour visualization
            original_mask_image: Original hand mask to transform (optional)
            perspective_mask_path: Path to save transformed mask (optional)
        
        Returns:
            Status message string
        """
        self._debug_print(f"\n[DEBUG] Starting A4 detection and transformation...", flush=True)
        
        # Load images
        self._debug_print(f"  Reading image from: {image_path}", flush=True)
        image = cv2.imread(image_path)
        
        self._debug_print(f"  Reading inpainted mask from: {inpainted_mask_path}", flush=True)
        inpainted_image = cv2.imread(inpainted_mask_path)
        
        self._debug_print(f"  Reading hand mask from: {hand_mask_path}", flush=True)
        hand_image = cv2.imread(hand_mask_path)
        
        if image is None:
            return f"Error: Cannot read image from path {image_path}"
        
        # Rotate images to vertical orientation
        self._debug_print(f"  Rotating images to vertical...", flush=True)
        image, hand_image, inpainted_image = rotate_image_to_vertical(
            image, hand_image, inpainted_image
        )
        
        # Also rotate original mask if provided
        if original_mask_image is not None:
            original_mask_image = match_rotation_for_mask(original_mask_image, image)
            self._debug_print(f"  Rotated original mask to match image rotation", flush=True)
        
        # Detect A4 corners using contour detection
        self._debug_print(f"  Detecting A4 corners...", flush=True)
        corners, status = self.contour_detector.detect_corners(inpainted_image)
        
        if corners is None:
            print(status)
            return status
        
        # Validate corners
        if corners.shape != (4, 2):
            msg = "Detected contour does not have four points, please remove the possible obstacles from the A4 paper."
            print(msg)
            return msg
        
        # Visualize detected contour
        self._debug_print(f"  Saving contour visualization to: {contour_save_path}", flush=True)
        self.contour_detector.visualize_contour(
            image.copy(),
            corners,
            contour_save_path
        )
        
        # Apply perspective transformation
        self._debug_print(f"  Applying perspective transformation...", flush=True)
        warped = perspective_transform(
            image,
            corners,
            output_image_path,
            mask_image=original_mask_image,
            output_mask_path=perspective_mask_path
        )
        
        self._debug_print(f"  Perspective transformation completed", flush=True)
        
        return "Perpective Transformation Success."


def auto_perspective_transformation(
    image_path: str,
    predictor,
    lama,
    config: dict,
    perspective_transformation_output_image_path: str,
    del_process_files: bool = True,
    use_disk_io: bool = False,
    temp_files_path: str = "./intermediate_files",
    paper_detector: Optional[PaperDetector] = None,
    timing_collector: dict = None
) -> str:
    """
    Backward compatible function for automatic perspective transformation.
    
    This function wraps the PerspectiveTransformPipeline class to maintain
    backward compatibility with existing code.
    
    Args:
        image_path: Path to input image
        predictor: SAM predictor object
        lama: LaMa inpainting model
        config: LaMa configuration
        perspective_transformation_output_image_path: Path to save output
        del_process_files: Whether to delete intermediate files
        use_disk_io: Unused (kept for compatibility)
        temp_files_path: Directory for intermediate files
        paper_detector: Optional custom paper detector (default: from config)
    
    Returns:
        Status message string
    """
    pipeline = PerspectiveTransformPipeline(
        paper_detector=paper_detector,
        save_intermediates=not del_process_files
    )
    
    result = pipeline.process(
        image_path=image_path,
        sam_predictor=predictor,
        lama_model=lama,
        lama_config=config,
        output_path=perspective_transformation_output_image_path,
        temp_dir=temp_files_path,
        del_process_files=del_process_files,
        timing_collector=timing_collector
    )
    
    return result
