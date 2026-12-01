"""
MediaPipe hand detection utilities.

Provides functions for hand keypoint detection using MediaPipe.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Tuple, List, Optional
from .config import ProcessingConfig
from .geometry_utils import calculate_midpoint, calculate_point_on_line, line_from_two_points


def preprocess_image_for_detection(image):
    """
    Preprocess image to improve MediaPipe hand detection success rate.

    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) and Gaussian blur
    to enhance image quality for better hand detection.

    Args:
        image: BGR format input image

    Returns:
        numpy.ndarray: Preprocessed BGR image
    """
    # 1. Convert to LAB color space for better lighting normalization
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # 2. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
    clahe = cv2.createCLAHE(
        clipLimit=ProcessingConfig.CLAHE_CLIP_LIMIT,
        tileGridSize=ProcessingConfig.CLAHE_TILE_GRID_SIZE
    )
    l = clahe.apply(l)

    # 3. Merge channels back
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # 4. Apply slight Gaussian blur to reduce noise
    denoised = cv2.GaussianBlur(enhanced, ProcessingConfig.CLAHE_GAUSSIAN_BLUR_SIZE, 0)

    return denoised


def get_hand_keypoints_from_mediapipe(image, width, height, enable_preprocessing=True, verbose=False):
    """
    Use MediaPipe to detect hand keypoints with enhanced detection capabilities.

    This function tries multiple strategies to detect hand keypoints:
    1. With/without preprocessing (CLAHE enhancement)
    2. With multiple confidence thresholds

    Args:
        image: BGR format input image
        width: Image width
        height: Image height
        enable_preprocessing: Whether to apply image preprocessing to improve detection
        verbose: Whether to print debug information

    Returns:
        tuple: (points, success)
            - points: numpy array containing all 22 keypoint coordinates [[x1, y1], [x2, y2], ...]
                     (21 standard landmarks + 1 offset wrist point)
            - success: Boolean indicating whether hand keypoints were successfully detected
    """
    # Initialize MediaPipe Hands with optimized parameters
    mp_hands = mp.solutions.hands

    # Try with different confidence thresholds
    if enable_preprocessing:
        confidence_thresholds = ProcessingConfig.MEDIAPIPE_CONFIDENCE_WITH_PREPROCESSING
    else:
        confidence_thresholds = ProcessingConfig.MEDIAPIPE_CONFIDENCE_WITHOUT_PREPROCESSING

    original_image = image.copy()
    images_to_try = []

    if enable_preprocessing:
        # Add preprocessed image
        preprocessed_image = preprocess_image_for_detection(image)
        images_to_try.append(("preprocessed", preprocessed_image))

    # Always try original image
    images_to_try.append(("original", original_image))

    # Try different combinations of images and confidence thresholds
    for img_type, test_image in images_to_try:
        for confidence in confidence_thresholds:
            if verbose:
                print(f"Trying {img_type} image with confidence={confidence}")

            hands = mp_hands.Hands(
                static_image_mode=ProcessingConfig.MEDIAPIPE_STATIC_IMAGE_MODE,
                max_num_hands=ProcessingConfig.MEDIAPIPE_MAX_NUM_HANDS,
                min_detection_confidence=confidence,
                min_tracking_confidence=ProcessingConfig.MEDIAPIPE_MIN_TRACKING_CONFIDENCE,
                model_complexity=ProcessingConfig.MEDIAPIPE_MODEL_COMPLEXITY
            )

            # Convert image to RGB (MediaPipe requires RGB format)
            image_rgb = cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB)

            # Detect hand keypoints
            results = hands.process(image_rgb)

            # Close MediaPipe
            hands.close()

            if results.multi_hand_landmarks:
                if verbose:
                    print(f"✓ Success with {img_type} image, confidence={confidence}")

                # Get the first detected hand
                hand_landmarks = results.multi_hand_landmarks[0]

                # Extract all 21 keypoint coordinates
                landmark_indices = ProcessingConfig.MEDIAPIPE_LANDMARK_INDICES

                # Extract keypoint coordinates
                points = []
                for idx in landmark_indices:
                    landmark = hand_landmarks.landmark[idx]
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    # Ensure coordinates are within image bounds
                    x = max(0, min(x, width - 1))
                    y = max(0, min(y, height - 1))
                    points.append([x, y])

                # Apply custom offset to wrist point
                landmark = hand_landmarks.landmark[0]
                x = int(landmark.x * width)
                y = int(landmark.y * height + height * ProcessingConfig.MEDIAPIPE_WRIST_OFFSET_RATIO)
                x = max(0, min(x, width - 1))
                y = max(0, min(y, height - 1))
                points.append([x, y])

                return np.array(points), True

            elif verbose:
                print(f"✗ Failed with {img_type} image, confidence={confidence}")

    # If all attempts failed
    if verbose:
        print("Warning: No hand landmarks detected after all attempts")

    return None, False


def calculate_finger_gap_intersection_points(hand_keypoints, image_width, image_height):
    """
    Calculate negative sample points for finger gaps.

    These points are used as negative samples in SAM to improve hand segmentation
    by explicitly marking the spaces between fingers as background.

    Args:
        hand_keypoints: Hand keypoint array (21 points) from MediaPipe
        image_width: Image width
        image_height: Image height

    Returns:
        numpy.ndarray: Array of negative sample points [[x, y], ...],
                      or empty array if keypoints are invalid
    """
    # SAFETY CHECK: Ensure we have exactly 21 keypoints
    if hand_keypoints is None or len(hand_keypoints) != ProcessingConfig.MEDIAPIPE_EXPECTED_KEYPOINTS:
        print(f"Warning: Invalid hand keypoints (expected {ProcessingConfig.MEDIAPIPE_EXPECTED_KEYPOINTS}, "
              f"got {len(hand_keypoints) if hand_keypoints is not None else 0}), "
              f"skipping finger gap calculation")
        return np.empty((0, 2))

    negative_points = []

    # Process inside gaps
    finger_gaps_inside = ProcessingConfig.FINGER_GAPS_INSIDE
    ratios_inside = ProcessingConfig.FINGER_GAP_RATIOS_INSIDE

    for gap in finger_gaps_inside:
        seg1_p1 = hand_keypoints[gap['segment1'][0]]
        seg1_p2 = hand_keypoints[gap['segment1'][1]]
        midpoint1 = calculate_midpoint(seg1_p1, seg1_p2)

        seg2_p1 = hand_keypoints[gap['segment2'][0]]
        seg2_p2 = hand_keypoints[gap['segment2'][1]]
        midpoint2 = calculate_midpoint(seg2_p1, seg2_p2)

        for ratio in ratios_inside:
            negative_point = calculate_point_on_line(midpoint1, midpoint2, ratio)
            x = np.clip(negative_point[0], 0, image_width - 1)
            y = np.clip(negative_point[1], 0, image_height - 1)
            negative_points.append([x, y])

    # Process outside gaps
    finger_gaps_out = ProcessingConfig.FINGER_GAPS_OUTSIDE
    ratios_out = ProcessingConfig.FINGER_GAP_RATIOS_OUTSIDE

    for gap in finger_gaps_out:
        seg1_p1 = hand_keypoints[gap['segment1'][0]]
        seg1_p2 = hand_keypoints[gap['segment1'][1]]
        midpoint1 = calculate_midpoint(seg1_p1, seg1_p2)

        seg2_p1 = hand_keypoints[gap['segment2'][0]]
        seg2_p2 = hand_keypoints[gap['segment2'][1]]
        midpoint2 = calculate_midpoint(seg2_p1, seg2_p2)

        for ratio in ratios_out:
            negative_point = calculate_point_on_line(midpoint1, midpoint2, ratio)
            x = np.clip(negative_point[0], 0, image_width - 1)
            y = np.clip(negative_point[1], 0, image_height - 1)
            negative_points.append([x, y])

    return np.array(negative_points) if negative_points else np.empty((0, 2))


def compute_finger_boundary_lines(
    mediapipe_keypoints: Dict[int, Tuple[int, int]],
    verbose: bool = False
) -> Tuple[Dict[str, Tuple[float, float, float]], Dict[str, List[Tuple[float, float]]]]:
    """
    Compute all inter-finger boundary lines

    Calculates inter-finger boundary lines based on MediaPipe keypoints. Each boundary line is
    determined by the midpoints of two keypoint pairs. These boundary lines are used during the
    fusion process to constrain edge point search ranges and prevent cross-finger searching.

    Args:
        mediapipe_keypoints: MediaPipe keypoints dictionary {index: (x, y)}
        verbose: Whether to print detailed information

    Returns:
        tuple: (boundary_lines, boundary_fit_points)
            - boundary_lines: Boundary line dictionary {line_name: (a, b, c)}, where ax + by + c = 0
            - boundary_fit_points: Fit points dictionary {line_name: [(x1, y1), (x2, y2)]}
                                  Midpoints used for fitting, for visualization purposes

    Example:
        >>> mp_keypoints = {5: (100, 200), 6: (110, 210), 9: (150, 200), 10: (160, 210), ...}
        >>> boundary_lines, fit_points = compute_finger_boundary_lines(mp_keypoints)
        >>> print(boundary_lines['index_middle'])
        (0.1234, -0.9876, 15.432)  # Coefficients for ax + by + c = 0
    """
    boundary_lines = {}
    boundary_fit_points = {}

    if verbose:
        print("Computing finger boundary lines...")

    # Iterate through all configured inter-finger boundary lines
    for boundary_name, point_pairs in ProcessingConfig.FINGER_BOUNDARY_POINT_PAIRS.items():
        midpoints = []

        # Calculate midpoint for each keypoint pair
        for idx1, idx2 in point_pairs:
            if idx1 in mediapipe_keypoints and idx2 in mediapipe_keypoints:
                p1 = mediapipe_keypoints[idx1]
                p2 = mediapipe_keypoints[idx2]
                midpoint = calculate_midpoint(p1, p2)
                midpoints.append(midpoint)
                if verbose:
                    print(f"  {boundary_name}: Midpoint of ({idx1}, {idx2}) at {midpoint}")

        # Use two midpoints to determine boundary line
        if len(midpoints) == 2:
            # Form boundary line directly from two midpoints
            boundary_line = line_from_two_points(midpoints[0], midpoints[1])
            if boundary_line:
                boundary_lines[boundary_name] = boundary_line
                boundary_fit_points[boundary_name] = midpoints  # Save midpoints for visualization
                if verbose:
                    a, b, c = boundary_line
                    print(f"  {boundary_name}: ax+by+c=0 where a={a:.4f}, b={b:.4f}, c={c:.4f}")
            else:
                if verbose:
                    print(f"  {boundary_name}: Failed to form boundary line (midpoints coincide)")
        else:
            if verbose:
                print(f"  {boundary_name}: Expected 2 midpoints, got {len(midpoints)}")

    return boundary_lines, boundary_fit_points


def compute_adaptive_paper_corner_points(
    hand_keypoints: np.ndarray,
    image_width: int,
    image_height: int
) -> np.ndarray:
    """
    Compute the four adaptive paper-region points from MediaPipe landmarks.

    Mirrors the paper-mask positive prompts of AdaptiveMediaPipePaperDetectorV2
    (utils/perspective/paper_detection.py): with L the middle-finger
    root-to-tip distance ||m12 - m9||, the upper pair offsets from the middle
    fingertip m12 by (-/+ L/TOP_H, -L/TOP_V) and the lower pair from the wrist
    m0 by (-/+ L/BOTTOM_H, +L/BOTTOM_V), clipped to the image bounds. The hand
    mask reuses these four locations as its negative prompts.

    Args:
        hand_keypoints: MediaPipe landmark array (first 21 rows are m0..m20)
        image_width: Image width
        image_height: Image height

    Returns:
        numpy array of shape (4, 2): [top-left, top-right, bottom-left, bottom-right]
    """
    middle_root = np.asarray(hand_keypoints[9], dtype=float)
    middle_tip = np.asarray(hand_keypoints[12], dtype=float)
    wrist_point = np.asarray(hand_keypoints[0], dtype=float)

    finger_length = float(np.linalg.norm(middle_tip - middle_root))

    top_v = finger_length / ProcessingConfig.ADAPTIVE_V2_TOP_VERTICAL_OFFSET_RATIO
    top_h = finger_length / ProcessingConfig.ADAPTIVE_V2_TOP_HORIZONTAL_OFFSET_RATIO
    bottom_v = finger_length / ProcessingConfig.ADAPTIVE_V2_BOTTOM_VERTICAL_OFFSET_RATIO
    bottom_h = finger_length / ProcessingConfig.ADAPTIVE_V2_BOTTOM_HORIZONTAL_OFFSET_RATIO

    points = np.array([
        [middle_tip[0] - top_h, middle_tip[1] - top_v],       # top-left
        [middle_tip[0] + top_h, middle_tip[1] - top_v],       # top-right
        [wrist_point[0] - bottom_h, wrist_point[1] + bottom_v],  # bottom-left
        [wrist_point[0] + bottom_h, wrist_point[1] + bottom_v],  # bottom-right
    ])
    points[:, 0] = np.clip(points[:, 0], 0, image_width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, image_height - 1)
    return points
