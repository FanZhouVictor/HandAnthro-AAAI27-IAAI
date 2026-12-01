"""
Hand Measurement from 2D Images - Main Pipeline

This is the main entry point for the hand measurement demo.
It orchestrates the complete workflow using validated code from the research system.

Usage:
    # Full pipeline (A3 - with post-processing)
    python main.py --input sample_input/
    
    # Without post-processing (A2 case)
    python main.py --input sample_input/ --no-pp

Author: HandAnthro authors
License: PolyForm Noncommercial 1.0.0 (non-commercial use only; see LICENSE)
Paper: https://arxiv.org/abs/2609.37855 (accepted at IAAI-27)
"""

import os
import sys
import argparse
import shutil
from pathlib import Path


# Simple configuration class for demo
class DemoConfig:
    """Simple configuration for hand measurement demo."""
    def __init__(self, args):
        self.input_folder = args.input
        self.output_folder = args.output
        self.enable_post_processing = not args.no_pp
        self.delete_intermediate_files = False  # Keep intermediates for demo
        self.sam_model_path = None
        self.yolo_model_path = None
    
    def get_output_paths(self, image_name: str, base_name: str):
        """Get all output paths for an image."""
        # Add subfolder based on post-processing mode
        if self.enable_post_processing:
            mode_folder = "with_post_processing"
        else:
            mode_folder = "without_post_processing"
        
        output_base = Path(self.output_folder) / mode_folder / base_name
        output_base.mkdir(parents=True, exist_ok=True)
        
        intermediates_dir = output_base / "intermediates"
        intermediates_dir.mkdir(parents=True, exist_ok=True)
        
        return {
            'output_dir': str(output_base),
            'intermediates_dir': str(intermediates_dir),
            'visualization': str(output_base / "visualization.jpg"),  # Main output
            'excel': str(output_base / "results.xlsx"),  # Main output
            'pt_output': str(output_base / "pt.jpg"),  # Main output
            'bw_output': str(output_base / "rmbg.jpg"),  # Main output
            'intermediates_subfolder': 'intermediates',
        }


def process_single_image(
    image_path: Path,
    config,
    sam_predictor,
    lama_model,
    lama_config,
    yolo_model_path: str
) -> tuple:
    """
    Process a single image through the complete pipeline.
    
    Args:
        image_path: Path to input image
        config: Demo configuration
        sam_predictor: SAM predictor object
        lama_model: LAMA model
        lama_config: LAMA configuration
        yolo_model_path: Path to YOLO model
        
    Returns:
        Tuple of (success: bool, error_type: str, error_message: str, output_path: str, stage_timings: dict)
        stage_timings contains: {'perspective_transform': float, 'background_removal': float, 'inference_and_results': float}
    """
    import time
    from hand_perspective_transformation import auto_perspective_transformation
    from remove_hand_background import process_background_hand_image
    from predict_hand_keypoints import predict_and_process_palm_keypoints
    from utils.auto_rotate import detect_and_rotate_image

    image_name = image_path.name
    base_name = image_path.stem

    print(f"\nProcessing: {image_name}")
    print("=" * 70)

    # Get output paths
    paths = config.get_output_paths(image_name, base_name)

    pt_output = paths['pt_output']
    bw_output = paths['bw_output']

    processing_image = str(Path(paths['intermediates_dir']) / f"{base_name}_processing{image_path.suffix}")
    successful_image = str(Path(paths['output_dir']) / "visualization.jpg")

    # Initialize timing collector with all substep dicts
    timing_collector = {
        'pt': {},
        'br': {},
        'ir': {},
        'metadata': {}
    }

    # Capture input image resolution before pipeline starts
    try:
        import cv2 as _cv2
        _img_tmp = _cv2.imread(str(image_path))
        if _img_tmp is not None:
            _h, _w = _img_tmp.shape[:2]
            timing_collector['metadata']['input_resolution_wh'] = [_w, _h]
            del _img_tmp
    except Exception:
        timing_collector['metadata']['input_resolution_wh'] = None

    # Legacy stage_timings kept for backward-compatible console output
    stage_timings = {
        'perspective_transform': 0.0,
        'background_removal': 0.0,
        'inference_and_results': 0.0
    }

    try:
        # Copy original to processing (before any rotation is applied)
        shutil.copy(str(image_path), processing_image)

        # Step 0: Auto-rotate — MediaPipe wrist-finger vector
        print("  Step 0: Auto-rotation check...")
        image_path, _rotation_deg = detect_and_rotate_image(
            image_path=image_path,
            intermediates_dir=Path(paths['intermediates_dir']),
            timing_collector=timing_collector['metadata'],
        )
        if _rotation_deg != 0:
            print(f"    ✓ Image rotated {_rotation_deg:+d}°")
        else:
            print(f"    ✓ No rotation needed")

        # Step 1: Perspective Transformation
        print("  Step 1: Perspective Transformation...")
        stage_start = time.time()
        pt_result = auto_perspective_transformation(
            image_path=str(image_path),
            predictor=sam_predictor,
            lama=lama_model,
            config=lama_config,
            perspective_transformation_output_image_path=pt_output,
            del_process_files=False,
            temp_files_path=paths['intermediates_dir'],
            timing_collector=timing_collector['pt']
        )

        stage_timings['perspective_transform'] = time.time() - stage_start
        timing_collector['pt']['total_s'] = round(stage_timings['perspective_transform'], 4)

        if pt_result != "Perpective Transformation Success.":
            print(f"✗ Failed at Step 1: {pt_result}")
            error_msg = f"Perspective transformation failed: {pt_result}"
            return False, "perspective_transform_failure", error_msg, None, stage_timings, timing_collector

        print(f"    ✓ Completed: pt.jpg ({stage_timings['perspective_transform']:.2f}s)")

        # Step 2: Background Removal
        print("  Step 2: Background Removal...")
        stage_start = time.time()
        from utils import PathManager
        path_mgr = PathManager(str(image_path), paths['intermediates_dir'])
        perspective_mask_path = path_mgr.perspective_mask_path()

        br_result = process_background_hand_image(
            image_path=pt_output,
            predictor=sam_predictor,
            output_path=bw_output,
            temp_files_path=paths['intermediates_dir'],
            del_process_files=False,
            perspective_mask_path=perspective_mask_path,
            timing_collector=timing_collector['br']
        )

        stage_timings['background_removal'] = time.time() - stage_start
        timing_collector['br']['total_s'] = round(stage_timings['background_removal'], 4)

        if br_result != bw_output or not os.path.isfile(bw_output):
            print(f"✗ Failed at Step 2: Output not created")
            error_msg = "Background removal failed: Output file not created"
            return False, "background_removal_failure", error_msg, None, stage_timings, timing_collector

        print(f"    ✓ Completed: rmbg.jpg ({stage_timings['background_removal']:.2f}s)")

        # Steps 3-5: Model Inference + Post-Processing + Results
        stage_start = time.time()
        if config.enable_post_processing:
            print("  Step 3: Model Inference...")
            print("  Step 4: Post-Processing...")
            print("  Step 5: Generating Results...")
            case_label = "A3 (with post-processing)"
        else:
            print("  Step 3: Model Inference...")
            print("  Step 4: Post-Processing... [SKIPPED - A2 case]")
            print("  Step 5: Generating Results...")
            case_label = "A2 (without post-processing)"

        inference_result = predict_and_process_palm_keypoints(
            img=bw_output,
            model_path=yolo_model_path,
            result_file_path=paths['excel'],
            temp_files_path=paths['intermediates_dir'],
            processing_image_path=processing_image,
            successful_image_path=successful_image,
            adjust=config.enable_post_processing,
            use_mediapipe_fusion=config.enable_post_processing,
            adjust_keypoints="part_wo_tips" if config.enable_post_processing else "none",
            del_process_files=False,
            timing_collector=timing_collector['ir']
        )

        stage_timings['inference_and_results'] = time.time() - stage_start
        timing_collector['ir']['total_s'] = round(stage_timings['inference_and_results'], 4)

        if (inference_result != paths['excel']
                or not Path(paths['excel']).is_file()
                or not Path(successful_image).is_file()):
            print(f"✗ Failed at inference/processing")
            error_msg = "Keypoint prediction or processing failed"
            return False, "keypoint_prediction_failure", error_msg, None, stage_timings, timing_collector
        print(f"    ✓ Completed ({case_label}) ({stage_timings['inference_and_results']:.2f}s)")
        
        print("\n" + "=" * 70)
        print("✓ SUCCESS")
        print("=" * 70)
        print(f"Results saved to: {paths['output_dir']}/")
        print(f"\nMain outputs:")
        print(f"  - pt.jpg           (Perspective transformed)")
        print(f"  - rmbg.jpg         (Background removed)")
        print(f"  - visualization.jpg (Final annotated result)")
        print(f"  - results.xlsx     (Measurements)")
        print(f"\nIntermediate files: intermediates/ subfolder")
        print(f"\n⏱️  Stage Timings:")
        print(f"  - Perspective Transform: {stage_timings['perspective_transform']:.2f}s")
        print(f"  - Background Removal:    {stage_timings['background_removal']:.2f}s")
        print(f"  - Inference & Results:   {stage_timings['inference_and_results']:.2f}s")
        total_stage_time = sum(stage_timings.values())
        print(f"  - Total:                 {total_stage_time:.2f}s")
        
        timing_collector['metadata']['post_processing_mode'] = case_label
        return True, None, None, paths['output_dir'], stage_timings, timing_collector

    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        error_msg = f"Unexpected error: {str(e)}"
        return False, "unknown_error", error_msg, None, stage_timings, timing_collector


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Hand Measurement from 2D Images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline (A3 case - with post-processing)
  python main.py --input sample_input/
  
  # Without post-processing (A2 case)
  python main.py --input sample_input/ --no-pp
  
  # Custom output folder
  python main.py --input my_images/ --output my_results/
        """
    )
    
    parser.add_argument(
        '--input',
        default='sample_input',
        help='Input folder containing hand images (default: sample_input)'
    )
    
    parser.add_argument(
        '--output',
        default='sample_output',
        help='Output folder for results (default: sample_output)'
    )
    
    parser.add_argument(
        '--no-pp',
        action='store_true',
        help='Disable post-processing (A2 case from paper)'
    )
    
    parser.add_argument(
        '--model',
        default=None,
        help='Path to a custom YOLO model file (overrides the default downloaded model)'
    )

    parser.add_argument(
        '--device', choices=('auto', 'cpu', 'cuda'), default=None,
        help=('Inference device. With no flag, prompt on CUDA in an interactive '
              'terminal, otherwise use CPU. auto selects CUDA when available.')
    )

    parser.add_argument(
        '--models-dir', default=None,
        help='Model cache directory (overrides HANDANTHRO_MODEL_DIR)'
    )
    
    args = parser.parse_args()
    
    # Print header
    print("\n" + "=" * 70)
    print("HAND MEASUREMENT FROM 2D IMAGES")
    print("=" * 70)
    print("Code accompanying the HandAnthro paper (IAAI-27): https://arxiv.org/abs/2609.37855")
    print("License: PolyForm Noncommercial 1.0.0 (non-commercial use only; see LICENSE)")
    print("=" * 70 + "\n")
    
    # Create configuration
    config = DemoConfig(args)

    # Validate user paths before importing ML libraries or downloading large files.
    input_path = Path(config.input_folder).expanduser()
    if not input_path.is_dir():
        print(f"✗ Input folder does not exist or is not a directory: {input_path}")
        return 1
    images = sorted(f for f in input_path.iterdir()
                    if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not images:
        print(f"✗ No images found in: {input_path}")
        return 1
    # Each image receives a folder named for its stem; reject ambiguous inputs.
    stems = [image.stem for image in images]
    if len(stems) != len(set(stems)):
        print("✗ Input images must have distinct names before the file extension.")
        return 1
    config.input_folder = str(input_path)
    config.output_folder = str(Path(config.output_folder).expanduser())
    if args.model:
        custom_model = Path(args.model).expanduser().resolve()
        if not custom_model.is_file() or custom_model.stat().st_size == 0:
            print(f"✗ Custom model is missing or empty: {custom_model}")
            return 1
        config.yolo_model_path = str(custom_model)
    if args.models_dir:
        os.environ['HANDANTHRO_MODEL_DIR'] = str(Path(args.models_dir).expanduser().resolve())

    try:
        from utils import init_lama_model, init_sam_model
        from utils.model_download import download_models
        from utils.batch_logger import BatchProcessingLogger
        from utils.config import ProcessingConfig
        from utils.device_utils import get_device_info, set_device_preference, get_device
    except Exception as exc:
        print(f"✗ Could not import pipeline dependencies: {type(exc).__name__}: {exc}")
        print("Run python test_installation.py for a dependency report.")
        return 1
    
    case_name = "A2 (without post-processing)" if not config.enable_post_processing else "A3 (with post-processing)"
    print(f"Mode: {case_name}")
    print(f"Input: {config.input_folder}")
    print(f"Output: {config.output_folder}")
    
    # Explicit flags and noninteractive execution never prompt for input.
    device_info = get_device_info()
    if args.device == 'cuda' and not device_info['cuda_available']:
        print("✗ --device cuda was requested, but CUDA is unavailable.")
        return 1
    if args.device is not None:
        set_device_preference(args.device != 'cpu' and device_info['cuda_available'])
        print(f"\nDevice: {get_device()}\n")
    elif device_info["cuda_available"] and sys.stdin.isatty():
        gpu_name = device_info["gpu_name"]
        gpu_mem = device_info["gpu_memory_mb"]
        print(f"\nGPU detected: {gpu_name} ({gpu_mem} MB)")
        choice = input("Use GPU for inference? (yes/no): ").strip().lower()
        use_gpu = choice in ("yes", "y")
        set_device_preference(use_gpu)
        selected = get_device()
        print(f"Device: {selected}\n")
    else:
        set_device_preference(False)
        print("\nDevice: cpu (use --device auto or --device cuda to select CUDA)\n")
    
    # Step 1: Download models
    print("=" * 70)
    print("STEP 0: Model Setup")
    print("=" * 70)
    
    try:
        # A custom pose checkpoint must not trigger a download of the default one.
        model_paths = download_models(include_yolo=not bool(args.model))
        config.sam_model_path = model_paths['sam']
        if not args.model:
            config.yolo_model_path = model_paths['yolo']
    except Exception as e:
        print(f"✗ Failed to download models: {e}")
        return 1
    
    if args.model:
        print(f"Using custom YOLO model: {config.yolo_model_path}")
    
    # Step 2: Initialize models
    print("\n" + "=" * 70)
    print("Initializing Models...")
    print("=" * 70)
    
    try:
        sam_predictor = init_sam_model(config.sam_model_path)
        print("✓ SAM model loaded")
        
        lama_model, lama_config = init_lama_model()
        print("✓ LAMA model loaded")
        
        print("✓ All models initialized\n")
    except Exception as e:
        print(f"✗ Failed to initialize models: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    print("=" * 70)
    print(f"Found {len(images)} image(s) to process")
    print("=" * 70)
    
    # Step 4: Initialize logger
    mode_folder = "with_post_processing" if config.enable_post_processing else "without_post_processing"
    output_base = Path(config.output_folder) / mode_folder
    
    logger = BatchProcessingLogger(
        output_dir=str(output_base),
        input_dir=config.input_folder,
        total_images=len(images),
        paper_detection_method=ProcessingConfig.PAPER_DETECTION_METHOD,
        enable_post_processing=config.enable_post_processing
    )
    
    # Step 5: Process each image
    results = []
    for idx, image_path in enumerate(images, 1):
        print(f"\n{'=' * 70}")
        print(f"IMAGE {idx}/{len(images)}")
        print(f"{'=' * 70}")
        
        # Track execution time
        import time
        start_time = time.time()
        
        success, error_type, error_message, output_path, stage_timings, _tc = process_single_image(
            image_path=image_path,
            config=config,
            sam_predictor=sam_predictor,
            lama_model=lama_model,
            lama_config=lama_config,
            yolo_model_path=config.yolo_model_path
        )
        
        execution_time = time.time() - start_time
        
        # Log result
        if success:
            logger.track_success(image_path.name, execution_time, output_path, stage_timings)
        else:
            logger.track_failure(image_path.name, error_message, error_type, execution_time, stage_timings)
        
        results.append((image_path.name, success))
    
    # Finalize logging (generates summary and final statistics)
    logger.finalize()
    
    # Show output structure
    successful = [r for r in results if r[1]]
    failed = [r for r in results if not r[1]]
    
    print(f"Results saved to: {output_base}/")
    print(f"Mode: {'A3 (with post-processing)' if config.enable_post_processing else 'A2 (without post-processing)'}")
    print(f"\nOutput structure:")
    print(f"  {mode_folder}/")
    print(f"    ├── batch_logs/          📊 Processing logs")
    print(f"    └── [image_name]/")
    print(f"        ├── pt.jpg            (Perspective transformed)")
    print(f"        ├── rmbg.jpg          (Background removed)")
    print(f"        ├── visualization.jpg (Final result)")
    print(f"        ├── results.xlsx      (Measurements)")
    print(f"        └── intermediates/    (SAM masks, etc.)")
    print()
    
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
