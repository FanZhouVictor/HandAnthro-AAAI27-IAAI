"""
Utils package for hand keypoints prediction system.

This package contains shared utilities to eliminate code duplication across modules.
"""

from .config import ProcessingConfig, PathManager
from .device_utils import get_device
from .geometry_utils import (
    calculate_midpoint,
    calculate_point_on_line,
    calculate_distance,
    calculate_direction_vector,
    shift_point_along_direction,
    point_to_line_distance,
    line_from_two_points,
    point_to_line_segment_distance,
    calculate_angle_between_vectors,
    rotate_point,
    calculate_perpendicular_direction,
    calculate_line_intersection,
    calculate_rotation_angle_between_lines,
    rotate_and_scale_point,
    nonuniform_scale_point,
    order_points,
    calculate_perspective_transform_dimensions,
    search_edge_in_3x3_neighborhood,
)
from .image_utils import (
    fft_to_img,
    invert_colors,
    apply_mask_to_image,
    resize_image,
)
from .visualization_utils import (
    draw_edges_on_image,
    draw_edges_on_image_without_saving,
    draw_keypoints_on_image,
    draw_keypoints_and_labels,
    draw_lines_between_keypoints,
    visualize_mediapipe_keypoints,
    visualize_fusion_process,
)
from .file_utils import delete_files, get_file_paths
from .excel_utils import adjust_column_width
from .statistics import calculate_errors, process_keypoints
from .sam_utils import (
    get_best_score_mask,
    expand_mask,
    create_mask_image_cv2,
    show_mask_ex,
    prepare_sam_input_points,
    generate_hand_mask,
)
from .mediapipe_utils import (
    preprocess_image_for_detection,
    get_hand_keypoints_from_mediapipe,
    calculate_finger_gap_intersection_points,
    compute_finger_boundary_lines,
)
from .edge_detection import (
    EdgeDetector,
    create_edge_detector,
)
from .model_utils import (
    init_sam_model,
    init_lama_model,
    init_sam_and_lama,
    ModelCache,
    get_cached_sam_model,
    get_cached_lama_model,
    get_cached_sam_and_lama,
    clear_global_model_cache,
    remove_watermark_lama,
)

__all__ = [
    # Config
    'ProcessingConfig',
    'PathManager',
    # Device
    'get_device',
    # Geometry
    'calculate_midpoint',
    'calculate_point_on_line',
    'calculate_distance',
    'calculate_direction_vector',
    'shift_point_along_direction',
    'point_to_line_distance',
    'line_from_two_points',
    'point_to_line_segment_distance',
    'calculate_angle_between_vectors',
    'rotate_point',
    'calculate_perpendicular_direction',
    'calculate_line_intersection',
    'calculate_rotation_angle_between_lines',
    'rotate_and_scale_point',
    'nonuniform_scale_point',
    'order_points',
    'calculate_perspective_transform_dimensions',
    'search_edge_in_3x3_neighborhood',
    # Image processing
    'fft_to_img',
    'invert_colors',
    'apply_mask_to_image',
    'resize_image',
    # Visualization
    'draw_edges_on_image',
    'draw_edges_on_image_without_saving',
    'draw_keypoints_on_image',
    'draw_keypoints_and_labels',
    'draw_lines_between_keypoints',
    'visualize_mediapipe_keypoints',
    'visualize_fusion_process',
    # File operations
    'delete_files',
    'get_file_paths',
    # Excel utilities
    'adjust_column_width',
    # Statistics utilities
    'calculate_errors',
    'process_keypoints',
    # SAM utilities
    'get_best_score_mask',
    'expand_mask',
    'create_mask_image_cv2',
    'show_mask_ex',
    'prepare_sam_input_points',
    'generate_hand_mask',
    # MediaPipe utilities
    'preprocess_image_for_detection',
    'get_hand_keypoints_from_mediapipe',
    'calculate_finger_gap_intersection_points',
    'compute_finger_boundary_lines',
    # Edge detection
    'EdgeDetector',
    'create_edge_detector',
    # Model management
    'init_sam_model',
    'init_lama_model',
    'init_sam_and_lama',
    'ModelCache',
    'get_cached_sam_model',
    'get_cached_lama_model',
    'get_cached_sam_and_lama',
    'clear_global_model_cache',
    'remove_watermark_lama',
]
