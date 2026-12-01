from ultralytics import YOLO
import math
import cv2
import json
from PIL import Image
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.drawing.image import Image as OpenpyxlImage
from openpyxl import Workbook
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
import os
import shutil
import mediapipe as mp
from typing import Dict, Tuple, List, Optional
from scipy import ndimage

from utils import (
    calculate_midpoint,
    calculate_distance,
    calculate_direction_vector,
    shift_point_along_direction,
    point_to_line_distance,
    calculate_perpendicular_direction,
    calculate_line_intersection,
    calculate_rotation_angle_between_lines,
    rotate_point,
    rotate_and_scale_point,
    nonuniform_scale_point,
    search_edge_in_3x3_neighborhood,
    draw_edges_on_image,
    draw_edges_on_image_without_saving,
    draw_keypoints_on_image,
    draw_keypoints_and_labels,
    draw_lines_between_keypoints,
    visualize_mediapipe_keypoints,
    visualize_fusion_process,
    EdgeDetector,
    create_edge_detector,
    ProcessingConfig,
    PathManager,
    delete_files,
    adjust_column_width,
    calculate_errors,
    process_keypoints,
    compute_finger_boundary_lines,
)
from utils.device_utils import get_device

# Configuration flags
SAVE_INTERMEDIATE_IMAGES = False

# DEBUG control for this module
DEBUG = ProcessingConfig.DEBUG_KEYPOINTS_PREDICTION


def _debug_print(msg: str, **kwargs):
    """Print DEBUG message if DEBUG is enabled for this module."""
    if DEBUG:
        print(msg, **kwargs)


keypoints_name_id_dictionary = {
    "0" : "T1",
    "1" : "T2",
    "2" : "T3",
    "3" : "T4",
    "4" : "T5",
    "5" : "T6",
    "6" : "I1",
    "7" : "I2",
    "8" : "I3",
    "9" : "I4",
    "10" : "I5",
    "11" : "I6",
    "12" : "I7",
    "13" : "M1",
    "14" : "M2",
    "15" : "M3",
    "16" : "M4",
    "17" : "M5",
    "18" : "M6",
    "19" : "M7",
    "20" : "R1",
    "21" : "R2",
    "22" : "R3",
    "23" : "R4",
    "24" : "R5",
    "25" : "R6",
    "26" : "R7",
    "27" : "L1",
    "28" : "L2",
    "29" : "L3",
    "30" : "L4",
    "31" : "L5",
    "32" : "L6",
    "33" : "L7",
    "34" : "P1",
    "35" : "P2",
    "36" : "W1",
    "37" : "W2",
    "38" : "RO1",
    "39" : "RO2",
    "40" : "RO3"
}

# Ordered keypoint names matching ground truth format exactly (41 keypoints)
ORDERED_KEYPOINT_NAMES = [
    "T1", "T2", "T3", "T4", "T5", "T6",
    "W1", "W2",
    "P1", "P2",
    "I1", "I2", "I3", "I4", "I5", "I6", "I7",
    "RO1",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "RO2",
    "R1", "R2", "R3", "R4", "R5", "R6", "R7",
    "RO3",
    "L1", "L2", "L3", "L4", "L5", "L6", "L7"
]


def export_keypoints_to_json(
    keypoints_dict: Dict[str, Tuple[float, float]],
    output_path: str,
    input_file: str,
    image_width: int,
    image_height: int,
    pipeline_mode: str = "A3 (with post-processing)"
) -> str:
    """
    Export predicted keypoints to JSON file in ground truth compatible format.
    
    Args:
        keypoints_dict: Dictionary of keypoint name to (x, y) coordinates
        output_path: Path to save the JSON file
        input_file: Original input image filename
        image_width: Width of the processed image
        image_height: Height of the processed image
        pipeline_mode: Pipeline mode description (A2 or A3)
    
    Returns:
        Path to saved JSON file
    """
    from datetime import datetime
    
    # Build keypoints dictionary with x, y, visibility (matching GT format)
    keypoints_export = {}
    for kp_name in ORDERED_KEYPOINT_NAMES:
        if kp_name in keypoints_dict:
            x, y = keypoints_dict[kp_name]
            keypoints_export[kp_name] = {
                "x": round(float(x), 3),
                "y": round(float(y), 3),
                "visibility": 2  # All predicted keypoints are considered visible
            }
    
    # Build JSON structure matching ground truth format
    json_data = {
        "metadata": {
            "source": "pipeline_prediction",
            "export_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pipeline_mode": pipeline_mode,
            "coordinate_unit": "pixels",
            "num_keypoints": len(keypoints_export),
            "keypoint_names": ORDERED_KEYPOINT_NAMES
        },
        "image_info": {
            "input_file": os.path.basename(input_file),
            "image_width": image_width,
            "image_height": image_height
        },
        "keypoints": keypoints_export
    }
    
    # Save to JSON file
    with open(output_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    print(f"Keypoints JSON saved at: {output_path}")
    return output_path


def yolo_keypoints_generated(keypoints, keypoints_name_id_dictionary):
    keypoints_dict = {}
    for idx, (x, y) in enumerate(keypoints):
        kp_position = (int(x), int(y))
        # cv2.circle(image, kp_position, radius=3, color=(0, 255, 0), thickness=-1)
        kp_name = keypoints_name_id_dictionary.get(str(idx), f"kp_{idx}")
        # cv2.putText(image, kp_name, kp_position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        keypoints_dict[kp_name] = kp_position

    generate_the_midpoints(keypoints_dict)
    return keypoints_dict




class MediaPipeYOLOFusion:
    """Fusion of MediaPipe and YOLO for hand keypoint prediction"""
    def __init__(self, white_threshold: int = 250, max_search_distance: int = 100, max_rotation_angle: float = 45.0):
        """
        Initialize the fusion model

        Args:
            white_threshold: Threshold for determining white color (0-255), pixels with RGB values all greater than this are considered white
            max_search_distance: Maximum search distance along perpendicular line for edge points (in pixels)
            max_rotation_angle: Maximum allowed rotation angle (in degrees), rotation will be skipped if exceeded
        """
        self.mp_hands = mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=ProcessingConfig.MEDIAPIPE_CONFIDENCE_WITHOUT_PREPROCESSING[0]
        )
        self.white_threshold = white_threshold
        self.max_search_distance = max_search_distance
        self.max_rotation_angle = max_rotation_angle

        # EdgeDetector instance (initialized when image is set)
        self.edge_detector = None

        # For storing visualization information
        self.debug_info = {}

        # For storing computed finger boundary lines (calculated in fuse_predictions)
        self.boundary_lines = {}

    def set_edge_detector_for_image(self, image: np.ndarray):
        """
        Initialize EdgeDetector for the given image.

        Args:
            image: Input image for edge detection
        """
        self.edge_detector = create_edge_detector(
            image,
            white_threshold=self.white_threshold,
            min_non_white_neighbors=3,
            min_white_neighbors=1
        )

    def predict_mediapipe_keypoints(self, image: np.ndarray) -> Optional[Dict[int, Tuple[int, int]]]:
        """
        Predict hand keypoints using MediaPipe

        Args:
            image: Input image (BGR format)

        Returns:
            Keypoints dictionary {index: (x, y)} or None
        """
        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Predict
        results = self.mp_hands.process(image_rgb)

        if not results.multi_hand_landmarks:
            return None

        # Get keypoints of the first hand
        hand_landmarks = results.multi_hand_landmarks[0]
        h, w = image.shape[:2]

        keypoints = {}
        for idx, landmark in enumerate(hand_landmarks.landmark):
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            keypoints[idx] = (x, y)

        return keypoints


    def is_point_beyond_boundary(
        self,
        point: Tuple[float, float],
        boundary_line: Tuple[float, float, float],
        reference_point: Tuple[float, float]
    ) -> bool:
        """
        Determine if a point crosses the boundary line (relative to reference point)

        Args:
            point: Point to check
            boundary_line: Boundary line equation (a, b, c) where ax + by + c = 0
            reference_point: Reference point (finger root, should be in valid area)

        Returns:
            True = crossed boundary, False = within boundary
        """
        # Calculate signed distance using line equation
        # Since line_from_two_points returns (a,b) as unit normal, distance = ax + by + c
        a, b, c = boundary_line
        dist_point = a * point[0] + b * point[1] + c
        dist_ref = a * reference_point[0] + b * reference_point[1] + c

        # Opposite signs = on opposite sides of boundary line = crossed boundary
        return dist_point * dist_ref < 0


    def is_white_pixel(self, image: np.ndarray, x: int, y: int) -> bool:
        """
        Determine if a pixel is white (using EdgeDetector)

        Note: This method requires self.edge_detector to be initialized
        by calling set_edge_detector_for_image() first.
        """
        if self.edge_detector is None:
            raise RuntimeError("EdgeDetector not initialized. Call set_edge_detector_for_image() first.")
        return self.edge_detector.is_white_pixel(x, y)

    def is_edge_pixel(self, image: np.ndarray, x: int, y: int) -> bool:
        """
        Determine if a pixel is an edge pixel (using EdgeDetector)

        Edge definition: pixel itself is not white, but at least one of the surrounding 8 pixels is white

        Note: This method requires self.edge_detector to be initialized
        by calling set_edge_detector_for_image() first.
        """
        if self.edge_detector is None:
            raise RuntimeError("EdgeDetector not initialized. Call set_edge_detector_for_image() first.")
        # FIXED: Changed from is_edge_pixel() to is_valid_edge_point() - the correct EdgeDetector method
        return self.edge_detector.is_valid_edge_point(x, y)

    def find_fingertip_edge(
        self,
        image: np.ndarray,
        start_point: Tuple[float, float],
        direction: Tuple[float, float],
        max_distance: int = 200
    ) -> Optional[Tuple[int, int]]:
        """
        Search for fingertip edge point along finger direction

        Args:
            image: Input image
            start_point: Starting point (edge midpoint)
            direction: Search direction (unit vector, from root to fingertip)
            max_distance: Maximum search distance

        Returns:
            Fingertip edge point coordinates, or None if not found
        """
        start_x, start_y = int(start_point[0]), int(start_point[1])
        dx, dy = direction
        height, width = image.shape[:2]

        for step in range(1, max_distance):
            x = int(start_x + dx * step)
            y = int(start_y + dy * step)

            # Bounds checking
            if x < 0 or x >= width or y < 0 or y >= height:
                continue

            if self.is_edge_pixel(image, x, y):
                return (x, y)

        return None

    def find_edge_points_on_perpendicular(
        self,
        image: np.ndarray,
        center: Tuple[float, float],
        perp_direction: Tuple[float, float],
        boundary_lines: Optional[List[Tuple[float, float, float]]] = None,
        finger_root: Optional[Tuple[float, float]] = None
    ) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
        """
        Find two edge points along perpendicular line (with inter-finger boundary constraints)

        Args:
            image: Input image
            center: Center point of perpendicular line (midpoint of middle line)
            perp_direction: Direction vector of perpendicular line (unit vector)
            boundary_lines: List of inter-finger boundary lines to limit search range (new)
            finger_root: Finger root point, used as reference point for boundary checking (new)

        Returns:
            (edge1, edge2): Two edge points, None if not found
        """
        center_x, center_y = int(center[0]), int(center[1])
        dx, dy = perp_direction
        height, width = image.shape[:2]

        center_is_white = self.is_white_pixel(image, center_x, center_y)

        edge1, edge2 = None, None

        if not center_is_white:
            # Case 1: Center point is not white, find one edge point in each direction
            # Search in positive direction (with boundary check)
            for step in range(1, self.max_search_distance):
                x = int(center_x + dx * step)
                y = int(center_y + dy * step)

                # Bounds checking
                if x < 0 or x >= width or y < 0 or y >= height:
                    break

                # Check if crossed inter-finger boundary line
                if boundary_lines and finger_root is not None:
                    crossed_boundary = False
                    for boundary_line in boundary_lines:
                        if self.is_point_beyond_boundary((x, y), boundary_line, finger_root):
                            crossed_boundary = True
                            break
                    if crossed_boundary:
                        break  # Stop search in this direction

                if self.is_edge_pixel(image, x, y):
                    edge1 = (x, y)
                    break

            # Search in negative direction (with boundary check)
            for step in range(1, self.max_search_distance):
                x = int(center_x - dx * step)
                y = int(center_y - dy * step)

                # Bounds checking
                if x < 0 or x >= width or y < 0 or y >= height:
                    break

                # Check if crossed inter-finger boundary line
                if boundary_lines and finger_root is not None:
                    crossed_boundary = False
                    for boundary_line in boundary_lines:
                        if self.is_point_beyond_boundary((x, y), boundary_line, finger_root):
                            crossed_boundary = True
                            break
                    if crossed_boundary:
                        break  # Stop search in this direction

                if self.is_edge_pixel(image, x, y):
                    edge2 = (x, y)
                    break
        else:
            # Case 2: Center point is white, find nearest edge point first, then continue in that direction for second point
            # Try both directions (with boundary check)
            for direction_mult in [1, -1]:
                found_first = False
                for step in range(1, self.max_search_distance):
                    x = int(center_x + direction_mult * dx * step)
                    y = int(center_y + direction_mult * dy * step)

                    # Bounds checking
                    if x < 0 or x >= width or y < 0 or y >= height:
                        break

                    # Check if crossed inter-finger boundary line
                    if boundary_lines and finger_root is not None:
                        crossed_boundary = False
                        for boundary_line in boundary_lines:
                            if self.is_point_beyond_boundary((x, y), boundary_line, finger_root):
                                crossed_boundary = True
                                break
                        if crossed_boundary:
                            break  # Stop search in this direction

                    if self.is_edge_pixel(image, x, y):
                        if not found_first:
                            # Found first edge point
                            edge1 = (x, y)
                            found_first = True
                        else:
                            # Continue searching for second edge point
                            pass
                    elif found_first and not self.is_white_pixel(image, x, y):
                        # Found second edge point (in non-white region)
                        if self.is_edge_pixel(image, x, y):
                            edge2 = (x, y)
                            break

                if edge1 and edge2:
                    break

        return edge1, edge2

    def process_finger(
        self,
        image: np.ndarray,
        finger_name: str,
        mediapipe_keypoints: Dict[int, Tuple[int, int]],
        yolo_keypoints_dict: Dict[str, Tuple[float, float]]
    ) -> Dict[str, Tuple[float, float]]:
        """
        Process keypoint correction for a single finger (using rotation + uniform scaling)

        Transformation logic:
        1. Find finger width edge points
        2. Find new fingertip point along finger direction
        3. Calculate rotation angle and scaling ratio needed from old fingertip to new fingertip
        4. Apply rotation + uniform scaling to all finger keypoints centered at MTKX point

        Args:
            image: Input image
            finger_name: Finger name ('thumb', 'index', 'middle', 'ring', 'little')
            mediapipe_keypoints: MediaPipe predicted keypoints
            yolo_keypoints_dict: YOLO predicted keypoints (will be modified)

        Returns:
            Updated YOLO keypoints dictionary
        """
        # Initialize debug info for this finger
        self.debug_info[finger_name] = {}

        # 1. Get MediaPipe finger width segment endpoints
        width_p1_idx, width_p2_idx = ProcessingConfig.MEDIAPIPE_FINGER_WIDTH_SEGMENTS[finger_name]
        width_p1 = mediapipe_keypoints[width_p1_idx]
        width_p2 = mediapipe_keypoints[width_p2_idx]

        # 2. Calculate midpoint of width segment
        segment_midpoint = calculate_midpoint(width_p1, width_p2)

        # 3. Get finger root point (MCP joint)
        mp_root_idx = ProcessingConfig.MEDIAPIPE_FINGER_ROOTS[finger_name]
        mp_root = mediapipe_keypoints[mp_root_idx]

        # 4. Calculate direction from root point to segment midpoint, then calculate its perpendicular direction
        # This perpendicular line has segment_midpoint as its foot, perpendicular to "root point → segment midpoint" direction
        perp_direction = calculate_perpendicular_direction(mp_root, segment_midpoint)

        # 4.5. Get inter-finger boundary line constraints for this finger
        boundary_constraint_names = ProcessingConfig.FINGER_BOUNDARY_CONSTRAINTS.get(finger_name, [])
        boundary_lines_for_finger = []
        for boundary_name in boundary_constraint_names:
            if boundary_name in self.boundary_lines:
                boundary_lines_for_finger.append(self.boundary_lines[boundary_name])

        if boundary_lines_for_finger:
            # if DEBUG: print(f"  {finger_name}: Using {len(boundary_lines_for_finger)} boundary constraint(s)")
            pass
        else:
            # if DEBUG: print(f"  {finger_name}: No boundary constraints")
            pass

        # 5. Find two edge points along perpendicular line (finger width direction, with boundary constraints)
        edge1, edge2 = self.find_edge_points_on_perpendicular(
            image,
            segment_midpoint,
            perp_direction,
            boundary_lines=boundary_lines_for_finger if boundary_lines_for_finger else None,
            finger_root=mp_root
        )

        # Handle cases where edge points cannot be found
        if edge1 is None and edge2 is None:
            # Neither found, use perpendicular foot as edge midpoint fallback
            # if DEBUG: print(f"Warning: No edge points found for {finger_name}, using perpendicular foot as fallback")
            edge_midpoint = segment_midpoint
            self.debug_info[finger_name]['edge_fallback'] = 'both_missing_use_foot'
            self.debug_info[finger_name]['edge_points'] = (None, None)
        elif edge1 is None or edge2 is None:
            # Only one found, also use perpendicular foot
            # if DEBUG: print(f"Warning: Only one edge point found for {finger_name}, using perpendicular foot as fallback")
            edge_midpoint = segment_midpoint
            self.debug_info[finger_name]['edge_fallback'] = 'one_missing_use_foot'
            self.debug_info[finger_name]['edge_points'] = (edge1, edge2)
        else:
            # Normal case: both found
            edge_midpoint = calculate_midpoint(edge1, edge2)
            self.debug_info[finger_name]['edge_fallback'] = 'none'
            self.debug_info[finger_name]['edge_points'] = (edge1, edge2)

        # Save perpendicular foot and line for visualization
        self.debug_info[finger_name]['perpendicular_foot'] = segment_midpoint
        perp_length = 50
        perp_end1 = (segment_midpoint[0] + perp_direction[0] * perp_length,
                     segment_midpoint[1] + perp_direction[1] * perp_length)
        perp_end2 = (segment_midpoint[0] - perp_direction[0] * perp_length,
                     segment_midpoint[1] - perp_direction[1] * perp_length)
        self.debug_info[finger_name]['perpendicular_line'] = (perp_end1, perp_end2)

        # 7. Calculate finger direction (from root to edge midpoint)
        dx = edge_midpoint[0] - mp_root[0]
        dy = edge_midpoint[1] - mp_root[1]
        finger_direction_length = math.sqrt(dx**2 + dy**2)
        if finger_direction_length < 1e-6:
            # if DEBUG: print(f"Warning: Zero finger direction for {finger_name}")
            self.debug_info[finger_name]['status'] = 'zero_direction'
            return yolo_keypoints_dict

        # Normalize direction vector
        finger_direction = (dx / finger_direction_length, dy / finger_direction_length)

        # 8. Extend upward along finger direction to find fingertip edge point
        new_fingertip = self.find_fingertip_edge(image, edge_midpoint, finger_direction)

        if new_fingertip is None:
            # if DEBUG: print(f"Warning: Could not find fingertip edge for {finger_name}, skipping transformation")
            self.debug_info[finger_name]['status'] = 'fingertip_not_found'
            return yolo_keypoints_dict

        # Save new fingertip point for visualization (named T1S/I1S/M1S/R1S/L1S)
        fingertip_suffix = ProcessingConfig.YOLO_FINGERTIP_POINTS[finger_name]
        new_fingertip_name = f"{fingertip_suffix}S"  # e.g. T1S, I1S
        self.debug_info[finger_name]['new_fingertip'] = new_fingertip
        self.debug_info[finger_name]['new_fingertip_name'] = new_fingertip_name

        # Save MediaPipe line for visualization (from root to new fingertip)
        self.debug_info[finger_name]['mediapipe_line'] = (mp_root, new_fingertip)

        # 9. Get YOLO old fingertip point and transformation center point
        old_fingertip_name = ProcessingConfig.YOLO_FINGERTIP_POINTS[finger_name]
        transform_center_name = ProcessingConfig.YOLO_TRANSFORM_CENTERS[finger_name]

        # Check if YOLO keypoints exist
        if old_fingertip_name not in yolo_keypoints_dict:
            # if DEBUG: print(f"Warning: YOLO fingertip {old_fingertip_name} not found for {finger_name}")
            self.debug_info[finger_name]['status'] = 'yolo_fingertip_missing'
            return yolo_keypoints_dict

        if transform_center_name not in yolo_keypoints_dict:
            # if DEBUG: print(f"Warning: YOLO transform center {transform_center_name} not found for {finger_name}")
            self.debug_info[finger_name]['status'] = 'yolo_center_missing'
            return yolo_keypoints_dict

        old_fingertip = yolo_keypoints_dict[old_fingertip_name]
        transform_center = yolo_keypoints_dict[transform_center_name]

        # Save YOLO original line for visualization
        self.debug_info[finger_name]['yolo_original_fingertip'] = old_fingertip
        self.debug_info[finger_name]['transform_center'] = transform_center

        # 10. Calculate rotation angle and uniform scaling ratio
        # Vector 1: from transformation center to old fingertip
        vec_old_x = old_fingertip[0] - transform_center[0]
        vec_old_y = old_fingertip[1] - transform_center[1]

        # Vector 2: from transformation center to new fingertip
        vec_new_x = new_fingertip[0] - transform_center[0]
        vec_new_y = new_fingertip[1] - transform_center[1]

        # Calculate distances
        dist_old = math.sqrt(vec_old_x**2 + vec_old_y**2)
        dist_new = math.sqrt(vec_new_x**2 + vec_new_y**2)

        # Check if zero vector
        if dist_old < 0.1:
            # if DEBUG: print(f"Warning: Zero distance from transform center to old fingertip for {finger_name}")
            self.debug_info[finger_name]['status'] = 'zero_old_distance'
            return yolo_keypoints_dict

        # Calculate rotation angle
        angle_old = math.atan2(vec_old_y, vec_old_x)
        angle_new = math.atan2(vec_new_y, vec_new_x)
        rotation_angle = angle_new - angle_old

        # Normalize angle to [-π, π]
        while rotation_angle > math.pi:
            rotation_angle -= 2 * math.pi
        while rotation_angle < -math.pi:
            rotation_angle += 2 * math.pi

        angle_degrees = abs(math.degrees(rotation_angle))

        # Calculate uniform scaling ratio (based on distance)
        scale = dist_new / dist_old

        # Save transformation info
        self.debug_info[finger_name]['rotation_angle'] = rotation_angle
        self.debug_info[finger_name]['angle_degrees'] = angle_degrees
        self.debug_info[finger_name]['scale'] = scale

        # 11. No rotation-angle cap: the rotation-scale correction is always
        # applied, regardless of the rotation angle magnitude
        scale_percent_change = abs((scale - 1.0) * 100)

        # if DEBUG: print(f"{finger_name}: Transform center={transform_center}, angle={angle_degrees:.1f}°, scale={scale:.2f}x ✓")
        self.debug_info[finger_name]['status'] = 'transformed'

        # 12. Apply rotation + uniform scaling transformation to all YOLO keypoints of this finger
        finger_keypoints = ProcessingConfig.YOLO_FINGER_GROUPS[finger_name]
        for kp_name in finger_keypoints:
            if kp_name in yolo_keypoints_dict:
                old_point = yolo_keypoints_dict[kp_name]
                # Use rotation + uniform scaling
                new_point = rotate_and_scale_point(old_point, transform_center, rotation_angle, scale)
                yolo_keypoints_dict[kp_name] = new_point

        return yolo_keypoints_dict

    def fuse_predictions(
        self,
        image: np.ndarray,
        yolo_keypoints_dict: Dict[str, Tuple[float, float]]
    ) -> Dict[str, Tuple[float, float]]:
        """
        Fuse MediaPipe and YOLO prediction results

        Args:
            image: Input image (BGR format)
            yolo_keypoints_dict: YOLO predicted keypoints dictionary

        Returns:
            Corrected YOLO keypoints dictionary
        """
        # Clear previous debug info
        self.debug_info = {}

        # Initialize EdgeDetector for this image
        self.set_edge_detector_for_image(image)

        # 1. Use MediaPipe to predict keypoints
        mediapipe_keypoints = self.predict_mediapipe_keypoints(image)

        if mediapipe_keypoints is None:
            print("Warning: MediaPipe failed to detect hand, returning original YOLO keypoints")
            return yolo_keypoints_dict

        # 2. Calculate all inter-finger boundary lines
        # REFACTORED: Now uses compute_finger_boundary_lines from utils.mediapipe_utils
        self.boundary_lines, self.boundary_fit_points = compute_finger_boundary_lines(
            mediapipe_keypoints, verbose=True
        )

        # 3. Process each finger
        for finger_name in ['thumb', 'index', 'middle', 'ring', 'little']:
            yolo_keypoints_dict = self.process_finger(
                image, finger_name, mediapipe_keypoints, yolo_keypoints_dict
            )

        return yolo_keypoints_dict

    def visualize_mediapipe_keypoints(
        self,
        image: np.ndarray,
        mediapipe_keypoints: Dict[int, Tuple[int, int]],
        output_path: str = "mediapipe_keypoints.jpg"
    ):
        """
        Visualize MediaPipe keypoints (intermediate debug image)

        REFACTORED: Now uses visualize_mediapipe_keypoints from utils.visualization_utils
        """
        visualize_mediapipe_keypoints(
            image,
            mediapipe_keypoints,
            output_path,
            save_enabled=SAVE_INTERMEDIATE_IMAGES
        )

    def visualize_fusion_process(
        self,
        image: np.ndarray,
        output_path: str = "fusion_process_visualization.jpg"
    ):
        """
        Visualize fusion process (rotation + uniform scaling transformation) (intermediate debug image)

        REFACTORED: Now uses visualize_fusion_process from utils.visualization_utils
        """
        visualize_fusion_process(
            image,
            self.debug_info,
            boundary_lines=self.boundary_lines if hasattr(self, 'boundary_lines') else None,
            boundary_fit_points=self.boundary_fit_points if hasattr(self, 'boundary_fit_points') else None,
            output_path=output_path,
            save_enabled=SAVE_INTERMEDIATE_IMAGES
        )


def find_nearest_white_pixel(image, start_point, max_points, pair_data, boundary_lines=None, finger_root=None, is_point_beyond_boundary_func=None):
    """
    Find nearest valid edge point if current point is not a valid edge point.

    Uses EdgeDetector for edge detection.

    Args:
        image: Input image
        start_point: Starting point coordinates
        max_points: Maximum number of search points (unused)
        pair_data: Dictionary containing keypoint pairs
        boundary_lines: List of boundary lines (optional)
        finger_root: Finger root point (optional)
        is_point_beyond_boundary_func: Boundary checking function (optional)

    Returns:
        tuple: Found nearest edge point coordinates, returns start_point if not found
    """
    # Convert floating point coordinates to integers to prevent IndexError
    x, y = int(start_point[0]), int(start_point[1])
    # if DEBUG: print(f"Starting from point: ({x}, {y}), color: {image[y, x]}")
    height, width = image.shape[:2]
    distance_threshold = width * ProcessingConfig.EDGE_SEARCH_DISTANCE_RATIO  # Distance threshold: 3% of image width
    # if DEBUG: print(f"Distance threshold: {distance_threshold:.2f} pixels (3% of width)")

    # Use EdgeDetector instead of internal functions
    edge_detector = create_edge_detector(
        image,
        white_threshold=ProcessingConfig.WHITE_THRESHOLD,
        min_non_white_neighbors=3,
        min_white_neighbors=1
    )

    # If start_point itself is not white and is a valid edge point, return directly
    if not edge_detector.is_white_pixel(x, y) and edge_detector.is_valid_edge_point(x, y):
        # if DEBUG: print(f"start_point is a valid edge point (not white + >= 3 non-white neighbors), returning start_point")
        return start_point

    # if DEBUG: print(f"start_point is NOT a valid edge point, searching for nearest valid edge point...")

    # Find pair containing start_point
    target_pair = None
    pair_start = None
    pair_end = None

    for pair_name, (start, end) in pair_data.items():
        # Check if start_point equals a point in the pair (allowing small floating point error)
        if (abs(start_point[0] - start[0]) < 1 and abs(start_point[1] - start[1]) < 1) or \
           (abs(start_point[0] - end[0]) < 1 and abs(start_point[1] - end[1]) < 1):
            target_pair = pair_name
            pair_start = start
            pair_end = end
            # if DEBUG: print(f"Found pair: {pair_name}, line from {pair_start} to {pair_end}")
            break

    # If no corresponding pair found, return start_point
    if target_pair is None:
        # if DEBUG: print(f"Warning: start_point {start_point} not found in any pair")
        return start_point

    # REFACTORED: Use calculate_direction_vector from utils for cleaner code
    line_direction = calculate_direction_vector(pair_start, pair_end, normalize=True)

    if line_direction == (0.0, 0.0):
        # if DEBUG: print("Warning: pair points are the same")
        return start_point

    line_direction_x, line_direction_y = line_direction
    # if DEBUG: print(f"Line direction: ({line_direction_x:.3f}, {line_direction_y:.3f})")

    # Search for first valid edge point in both directions along the line
    # Limit search distance to not exceed distance threshold
    max_search_distance = min(int(distance_threshold) + 5, max(height, width))
    found_points = []

    # Direction 1: positive direction (from pair_start towards pair_end)
    # Direction 2: negative direction (from pair_end towards pair_start)
    directions = [
        (line_direction_x, line_direction_y, "positive"),
        (-line_direction_x, -line_direction_y, "negative")
    ]

    for dir_x, dir_y, dir_name in directions:
        for distance in range(1, max_search_distance):
            # Calculate search point (extending along direction)
            search_x = x + dir_x * distance
            search_y = y + dir_y * distance

            # Boundary check: if boundary lines provided, check if current search point is out of bounds
            # finger_root can be a 2-element numpy array (midpoint keypoints such as
            # MFKL); implicit bool on it raises ValueError, so test presence explicitly
            if boundary_lines and finger_root is not None and is_point_beyond_boundary_func:
                crossed_boundary = False
                for boundary_line in boundary_lines:
                    if is_point_beyond_boundary_func((search_x, search_y), boundary_line, finger_root):
                        crossed_boundary = True
                        # if DEBUG: print(f"  Boundary crossed in {dir_name} direction at distance {distance}, stopping search")
                        break
                if crossed_boundary:
                    break  # Stop search in this direction

            # REFACTORED: Use search_edge_in_3x3_neighborhood from utils
            # Check the point and its 3x3 neighborhood for valid edge points
            edge_point, edge_found = search_edge_in_3x3_neighborhood(search_x, search_y, edge_detector, width, height)

            if edge_found:
                point_distance = np.sqrt((edge_point[0] - x)**2 + (edge_point[1] - y)**2)

                # Check if distance is within threshold
                if point_distance <= distance_threshold:
                    found_points.append((edge_point, point_distance, dir_name, distance))
                    # if DEBUG: print(f"Found valid edge point in {dir_name} direction at {edge_point}, distance: {point_distance:.2f}, color: {image[edge_point[1], edge_point[0]]}")
                    break  # Stop search after finding first valid edge point in this direction
                # else:
                #     # if DEBUG: print(f"Edge point at {edge_point} too far (distance: {point_distance:.2f} > threshold: {distance_threshold:.2f}), skipping")
                #     pass

    # If no valid edge points found (within distance limit), return start_point
    if not found_points:
        # if DEBUG: print(f"No valid edge point found within distance threshold ({distance_threshold:.2f} pixels), returning start_point: {start_point}")
        return start_point

    # Select the edge point closest to start_point from found points
    found_points.sort(key=lambda p: p[1])  # Sort by distance
    nearest_point, min_distance, direction, search_dist = found_points[0]

    # Final confirmation that distance is within threshold
    if min_distance > distance_threshold:
        # if DEBUG: print(f"Nearest edge point distance ({min_distance:.2f}) exceeds threshold ({distance_threshold:.2f}), returning start_point: {start_point}")
        return start_point

    # if DEBUG: print(f"Selected nearest valid edge point: {nearest_point}, distance: {min_distance:.2f}, direction: {direction}")

    return nearest_point


def find_directional_edge_fallback(image, point, other_point):
    """
    Unbounded directional edge search along a keypoint-pair line.

    Used as a fallback (currently for W1/W2 and T4) when the standard bounded
    pair-line search leaves a point off the hand boundary. Searches along the
    point/other_point line without a distance cap and returns the first valid
    edge pixel on this point's own side:
    - point on white background: search inward, from the point toward the
      other point
    - point on the hand (non-white): search outward, from the point along the
      other-point -> point direction (away from the other point)

    Args:
        image: Input image
        point: Keypoint to correct (x, y)
        other_point: The opposite keypoint of the pair (x, y)

    Returns:
        tuple: First valid edge pixel found, or the original point if the
               search reaches the image bounds without finding one
    """
    height, width = image.shape[:2]

    edge_detector = create_edge_detector(
        image,
        white_threshold=ProcessingConfig.WHITE_THRESHOLD,
        min_non_white_neighbors=3,
        min_white_neighbors=1
    )

    x = max(0, min(int(point[0]), width - 1))
    y = max(0, min(int(point[1]), height - 1))

    if edge_detector.is_white_pixel(x, y):
        # On white background: search inward (point -> other_point direction)
        direction = calculate_direction_vector(point, other_point)
    else:
        # On the hand: search outward (other_point -> point direction)
        direction = calculate_direction_vector(other_point, point)

    if direction == (0.0, 0.0):
        return point

    max_steps = int(math.hypot(width, height))
    for step in range(1, max_steps):
        search_x = x + direction[0] * step
        search_y = y + direction[1] * step

        if search_x < 0 or search_x >= width or search_y < 0 or search_y >= height:
            break

        edge_point, found = search_edge_in_3x3_neighborhood(search_x, search_y, edge_detector, width, height)
        if found:
            return edge_point

    return point


def update_keypoints_with_white_pixels(image, keypoints_dict, adjust_keypoints="part_wo_tips", max_points=3, fusion=None):
    # REFACTORED: Use configuration-driven approach instead of hardcoded pairs
    # This replaces ~22 lines of hardcoded keypoint pair definitions
    pair_data = {}
    for p1_name, p2_name, description in ProcessingConfig.get_all_keypoint_pairs():
        if p1_name in keypoints_dict and p2_name in keypoints_dict:
            pair_data[description] = (keypoints_dict[p1_name], keypoints_dict[p2_name])

    # REFACTORED: Use configuration-driven approach for adjustment modes
    # This replaces ~37 lines of hardcoded keypoint lists for different modes
    miss_keypoints = ProcessingConfig.get_skip_keypoints(adjust_keypoints)
    updated_keypoints_dict = {}

    for kp_name, (x, y) in keypoints_dict.items():
        if kp_name in miss_keypoints:
            updated_keypoints_dict[kp_name] = (x, y)
            continue
        # if DEBUG: print(kp_name)

        # Prepare boundary check parameters (if fusion object exists)
        boundary_lines = None
        finger_root = None
        is_point_beyond_boundary_func = None

        if fusion is not None:
            # Check if this keypoint requires boundary constraints
            if kp_name in ProcessingConfig.KEYPOINT_BOUNDARY_MAP:
                boundary_names = ProcessingConfig.KEYPOINT_BOUNDARY_MAP[kp_name]
                boundary_lines = []

                # Get corresponding boundary lines
                for boundary_name in boundary_names:
                    if boundary_name in fusion.boundary_lines:
                        boundary_lines.append(fusion.boundary_lines[boundary_name])

                # Get finger root reference point
                if kp_name in ProcessingConfig.KEYPOINT_TO_FINGER_ROOT:
                    finger_root_name = ProcessingConfig.KEYPOINT_TO_FINGER_ROOT[kp_name]
                    if finger_root_name in keypoints_dict:
                        finger_root = keypoints_dict[finger_root_name]
                        is_point_beyond_boundary_func = fusion.is_point_beyond_boundary

                        # if DEBUG: print(f"  Boundary check enabled for {kp_name}: boundaries={boundary_names}, root={finger_root_name}")

        nearest_white = find_nearest_white_pixel(
            image, (x, y), max_points, pair_data,
            boundary_lines=boundary_lines,
            finger_root=finger_root,
            is_point_beyond_boundary_func=is_point_beyond_boundary_func
        )
        updated_keypoints_dict[kp_name] = nearest_white

    # Directional fallback for the wrist points: when the bounded search above
    # failed, the point is still not a valid edge pixel - search along the
    # W1-W2 line without a distance cap and take the first edge pixel found
    if 'W1' in updated_keypoints_dict and 'W2' in updated_keypoints_dict:
        wrist_edge_detector = create_edge_detector(
            image,
            white_threshold=ProcessingConfig.WHITE_THRESHOLD,
            min_non_white_neighbors=3,
            min_white_neighbors=1
        )
        height, width = image.shape[:2]
        w1_before = updated_keypoints_dict['W1']
        w2_before = updated_keypoints_dict['W2']
        for wrist_name, own_point, other_point in (('W1', w1_before, w2_before),
                                                   ('W2', w2_before, w1_before)):
            if wrist_name in miss_keypoints:
                continue
            wx = max(0, min(int(own_point[0]), width - 1))
            wy = max(0, min(int(own_point[1]), height - 1))
            if wrist_edge_detector.is_valid_edge_point(wx, wy):
                continue  # bounded search succeeded or point was already on the edge
            updated_keypoints_dict[wrist_name] = find_directional_edge_fallback(
                image, own_point, other_point
            )

    return updated_keypoints_dict


def is_point_on_wrist_side(point, boundary_point1, boundary_point2, wrist_point):
    """
    Check if point is on the wrist side of the boundary line
    Returns True if on wrist side, False otherwise
    """
    point_dist = point_to_line_distance(point, boundary_point1, boundary_point2, signed=True)
    wrist_dist = point_to_line_distance(wrist_point, boundary_point1, boundary_point2, signed=True)

    return (point_dist * wrist_dist) > 0


def _search_edge_along_direction_helper(start_point, direction, max_dist, edge_detector, width, height):
    """
    Helper function to search for edge points along a specified direction

    Used for shared edge search logic in adjust_ro_points_with_boundaries() and adjust_t5_point() functions.

    Args:
        start_point: Starting point coordinates (x, y)
        direction: Search direction vector (dx, dy)
        max_dist: Maximum search distance
        edge_detector: EdgeDetector instance
        width: Image width
        height: Image height

    Returns:
        tuple: (edge_point, distance) Found edge point and distance, returns (None, None) if not found
    """
    x, y = start_point
    dir_x, dir_y = direction

    for distance in range(1, max_dist):
        search_x = x + dir_x * distance
        search_y = y + dir_y * distance

        edge_point, found = search_edge_in_3x3_neighborhood(search_x, search_y, edge_detector, width, height)
        if found:
            return edge_point, distance

    return None, None


def adjust_ro_points_with_boundaries(image, keypoints_dict, fusion=None):
    """
    Adjust RO1, RO2, RO3 point positions using boundary lines

    Uses EdgeDetector for edge detection.

    Boundary line definitions:
    - RO1 boundary line: I7 - M6 (index-middle finger root)
    - RO2 boundary line: M7 - R6 (middle-ring finger root)
    - RO3 boundary line: R7 - L6 (ring-little finger root)

    Adjustment logic:
    1. If RO is a valid edge point:
       - On wrist side → skip adjustment
       - Not on wrist side → move to boundary line midpoint + shift 3 pixels towards MOW
    2. If RO is not a valid edge point:
       - Search for nearest edge point along RO-MOW direction
       - Found edge on wrist side → use that edge point
       - Found edge not on wrist side → move to boundary line midpoint + shift 3 pixels towards MOW
    """

    height, width = image.shape[:2]
    distance_threshold = width * ProcessingConfig.EDGE_SEARCH_DISTANCE_RATIO  # 3% of image width
    max_search_distance = min(int(distance_threshold) + 5, max(height, width))

    # Use EdgeDetector instead of internal functions
    edge_detector = create_edge_detector(
        image,
        white_threshold=ProcessingConfig.WHITE_THRESHOLD,
        min_non_white_neighbors=3,
        min_white_neighbors=1
    )

    # Define boundary line configurations
    ro_configs = [
        {
            'name': 'RO1',
            'boundary_p1_key': 'I7',
            'boundary_p2_key': 'M6',
        },
        {
            'name': 'RO2',
            'boundary_p1_key': 'M7',
            'boundary_p2_key': 'R6',
        },
        {
            'name': 'RO3',
            'boundary_p1_key': 'R7',
            'boundary_p2_key': 'L6',
        }
    ]

    updated_keypoints_dict = keypoints_dict.copy()
    mow_point = keypoints_dict.get('MoW')

    if mow_point is None:
        return updated_keypoints_dict

    for config in ro_configs:
        ro_name = config['name']
        bp1_key = config['boundary_p1_key']
        bp2_key = config['boundary_p2_key']

        # Get required points
        ro_point = keypoints_dict.get(ro_name)
        boundary_p1 = keypoints_dict.get(bp1_key)
        boundary_p2 = keypoints_dict.get(bp2_key)

        if ro_point is None or boundary_p1 is None or boundary_p2 is None:
            continue

        # Calculate boundary line midpoint
        boundary_midpoint = calculate_midpoint(boundary_p1, boundary_p2)

        # Check if RO is a valid edge point
        ro_x, ro_y = int(ro_point[0]), int(ro_point[1])
        is_ro_edge = edge_detector.is_valid_edge_point(ro_x, ro_y)

        if is_ro_edge:
            # Check if on wrist side
            on_wrist_side = is_point_on_wrist_side(ro_point, boundary_p1, boundary_p2, mow_point)

            if on_wrist_side:
                continue
            else:
                # REFACTORED: Direct call to utils functions instead of wrapper
                direction = calculate_direction_vector(boundary_midpoint, mow_point, normalize=True)
                adjusted_point = shift_point_along_direction(boundary_midpoint, direction, 3)
                updated_keypoints_dict[ro_name] = adjusted_point
        else:
            # Search in both directions along RO-MOW line
            ro_to_mow_dir = calculate_direction_vector(ro_point, mow_point)
            mow_to_ro_dir = calculate_direction_vector(mow_point, ro_point)

            # Bidirectional search
            edge_toward_mow, dist_toward_mow = _search_edge_along_direction_helper(
                ro_point, ro_to_mow_dir, max_search_distance, edge_detector, width, height
            )
            edge_away_mow, dist_away_mow = _search_edge_along_direction_helper(
                ro_point, mow_to_ro_dir, max_search_distance, edge_detector, width, height
            )

            # Select nearest edge point
            found_edge = None
            if edge_toward_mow and edge_away_mow:
                found_edge = edge_toward_mow if dist_toward_mow < dist_away_mow else edge_away_mow
            elif edge_toward_mow:
                found_edge = edge_toward_mow
            elif edge_away_mow:
                found_edge = edge_away_mow

            if found_edge:
                # Check if found edge is on wrist side
                on_wrist_side = is_point_on_wrist_side(found_edge, boundary_p1, boundary_p2, mow_point)

                if on_wrist_side:
                    updated_keypoints_dict[ro_name] = found_edge
                else:
                    # REFACTORED: Direct call to utils functions instead of wrapper
                    direction = calculate_direction_vector(boundary_midpoint, mow_point, normalize=True)
                    adjusted_point = shift_point_along_direction(boundary_midpoint, direction, 3)
                    updated_keypoints_dict[ro_name] = adjusted_point
            else:
                # REFACTORED: Direct call to utils functions instead of wrapper
                direction = calculate_direction_vector(boundary_midpoint, mow_point, normalize=True)
                adjusted_point = shift_point_along_direction(boundary_midpoint, direction, 3)
                updated_keypoints_dict[ro_name] = adjusted_point

    return updated_keypoints_dict


def adjust_t5_point(image, keypoints_dict, fusion=None):
    """
    Adjust T5 point (thumb joint point) position

    Uses EdgeDetector for edge detection.

    Adjustment logic:
    - If T5 is a white point, search for nearest edge point along T5->MOW direction
    - If edge point found and within search distance, use that edge point
    - If not found or exceeds distance limit, keep original position
    """

    height, width = image.shape[:2]
    distance_threshold = width * ProcessingConfig.EDGE_SEARCH_DISTANCE_RATIO  # 3% of image width
    max_search_distance = min(int(distance_threshold) + 5, max(height, width))

    # Use EdgeDetector instead of internal functions
    edge_detector = create_edge_detector(
        image,
        white_threshold=ProcessingConfig.WHITE_THRESHOLD,
        min_non_white_neighbors=3,
        min_white_neighbors=1
    )

    updated_keypoints_dict = keypoints_dict.copy()
    t5_point = keypoints_dict.get('T5')
    mow_point = keypoints_dict.get('MoW')

    if t5_point is None:
        return updated_keypoints_dict

    if mow_point is None:
        return updated_keypoints_dict

    t5_x, t5_y = int(t5_point[0]), int(t5_point[1])

    # Check if T5 is a white point
    if edge_detector.is_white_pixel(t5_x, t5_y):
        # Calculate direction from T5 to MOW
        t5_to_mow_dir = calculate_direction_vector(t5_point, mow_point)

        # Search for edge point along T5->MOW direction
        found_edge, distance = _search_edge_along_direction_helper(
            t5_point, t5_to_mow_dir, max_search_distance, edge_detector, width, height
        )

        if found_edge:
            updated_keypoints_dict['T5'] = found_edge
            _ = distance  # Suppress unused variable warning

    return updated_keypoints_dict


def adjust_t4_point(image, keypoints_dict):
    """
    Directional fallback for T4, applied after T5 has been finalized.

    If the bounded pair-line snap left T4 off the hand boundary (T4 is not a
    valid edge pixel), search along the T5-T4 line without a distance cap and
    take the first valid edge pixel as the corrected T4:
    - T4 on the hand: search outward from T4, along the T5 -> T4 direction
    - T4 on white background: search inward from T4, toward T5

    Args:
        image: Input image
        keypoints_dict: Dictionary of keypoint coordinates (T5 already adjusted)

    Returns:
        dict: Updated keypoints dictionary
    """
    updated_keypoints_dict = keypoints_dict.copy()
    t4_point = keypoints_dict.get('T4')
    t5_point = keypoints_dict.get('T5')

    if t4_point is None or t5_point is None:
        return updated_keypoints_dict

    height, width = image.shape[:2]
    edge_detector = create_edge_detector(
        image,
        white_threshold=ProcessingConfig.WHITE_THRESHOLD,
        min_non_white_neighbors=3,
        min_white_neighbors=1
    )

    t4_x = max(0, min(int(t4_point[0]), width - 1))
    t4_y = max(0, min(int(t4_point[1]), height - 1))

    if edge_detector.is_valid_edge_point(t4_x, t4_y):
        return updated_keypoints_dict  # bounded snap succeeded or T4 already on the edge

    updated_keypoints_dict['T4'] = find_directional_edge_fallback(
        image, t4_point, t5_point
    )

    return updated_keypoints_dict


def adjust_t2_t3_boundary(image, keypoints_dict):
    """
    Terminal T2/T3 refinement, applied after every other PP rule.

    The thumb-chain similarity transform can displace the IP-breadth
    endpoints T2/T3 beyond the bounded pair-line snap's search range, leaving
    one or both points inside the thumb (hand pixels) or on the white
    background. For each of T2/T3 that is not a valid edge pixel, run the
    unbounded directional pair-line search along the T2-T3 axis:
    - point on the hand: search outward, away from the other endpoint
    - point on white background: search inward, toward the other endpoint
    Both directions are derived from the incoming (pre-refinement) pair so
    the two corrections are independent. A degenerate pair (axis shorter
    than 3 px) is left untouched, as is any point for which no valid edge
    pixel is found before the image bounds.

    Args:
        image: Input image
        keypoints_dict: Dictionary of keypoint coordinates (all other PP
                        rules already applied)

    Returns:
        dict: Updated keypoints dictionary
    """
    updated_keypoints_dict = keypoints_dict.copy()
    t2_point = keypoints_dict.get('T2')
    t3_point = keypoints_dict.get('T3')

    if t2_point is None or t3_point is None:
        return updated_keypoints_dict

    if math.hypot(t2_point[0] - t3_point[0], t2_point[1] - t3_point[1]) < 3.0:
        return updated_keypoints_dict  # degenerate axis; leave untouched

    height, width = image.shape[:2]
    edge_detector = create_edge_detector(
        image,
        white_threshold=ProcessingConfig.WHITE_THRESHOLD,
        min_non_white_neighbors=3,
        min_white_neighbors=1
    )

    for name, own_point, other_point in (('T2', t2_point, t3_point),
                                         ('T3', t3_point, t2_point)):
        x = max(0, min(int(own_point[0]), width - 1))
        y = max(0, min(int(own_point[1]), height - 1))
        if edge_detector.is_valid_edge_point(x, y):
            continue  # already on the hand boundary
        updated_keypoints_dict[name] = find_directional_edge_fallback(
            image, own_point, other_point
        )

    return updated_keypoints_dict


def calculate_distance(edge, ppi):
    """
    Calculate physical distance in mm from pixel coordinates and PPI.

    OPTIMIZED: Uses calculate_distance from utils for pixel distance calculation.

    Args:
        edge: Tuple of (point1, point2) where each point is (x, y)
        ppi: Pixels per inch

    Returns:
        float: Distance in millimeters
    """
    from utils import calculate_distance as calc_pixel_distance
    point1, point2 = edge[0], edge[1]
    pixel_distance = calc_pixel_distance(point1, point2)
    inches_distance = pixel_distance / ppi
    mm_distance = inches_distance * 25.4
    return mm_distance


def get_image_id_by_filename_part(filename_part, coco_data):
    for image in coco_data['images']:
        if filename_part in image['file_name']:
            return image['id']
    return None

def extract_keypoints_from_image(image_id, coco_data):
    keypoints_dict = {}
    image_info = next(img for img in coco_data['images'] if img['id'] == image_id)
    image_width = image_info['width']
    image_height = image_info['height']

    keypoints_names = coco_data['categories'][1]['keypoints']
    for annotation in coco_data['annotations']:
        if annotation['image_id'] == image_id:
            keypoints = annotation['keypoints']
            for i in range(0, len(keypoints), 3):
                kp_name = keypoints_names[i // 3]
                relative_x = keypoints[i] / image_width
                relative_y = keypoints[i + 1] / image_height
                absolute_x = relative_x * image_width
                absolute_y = relative_y * image_height
                kp_coords = (absolute_x, absolute_y)
                # kp_coords = (keypoints[i], keypoints[i + 1])
                keypoints_dict[kp_name] = kp_coords
    return keypoints_dict


def get_coco_json(json_path):
    with open(json_path, 'r') as f:
        coco_json_data = json.load(f)

    return coco_json_data


def generate_the_midpoints(keypoints_dict):
    """
    Generate midpoint keypoints from existing keypoints.

    OPTIMIZED: Configuration-driven approach reduces ~35 lines of repetitive code to ~10 lines.

    Midpoint naming convention:
    - MFK* = Mid First Knuckle (of finger *)
    - MSK* = Mid Second Knuckle (of finger *)
    - MTK* = Mid Third Knuckle (of finger *)
    - MoW = Mid of Wrist

    Finger codes: L=Little, R=Ring, M=Middle, I=Index, T=Thumb
    """
    # Configuration: Map output name to (point1, point2) for midpoint calculation
    midpoint_config = {
        # Little finger (L)
        'MFKL': ('L2', 'L3'),  # First knuckle
        'MSKL': ('L4', 'L5'),  # Second knuckle
        'MTKL': ('L6', 'L7'),  # Third knuckle
        # Ring finger (R)
        'MFKR': ('R2', 'R3'),
        'MSKR': ('R4', 'R5'),
        'MTKR': ('R6', 'R7'),
        # Middle finger (M)
        'MFKM': ('M2', 'M3'),
        'MSKM': ('M4', 'M5'),
        'MTKM': ('M6', 'M7'),
        # Index finger (I)
        'MFKI': ('I2', 'I3'),
        'MSKI': ('I4', 'I5'),
        'MTKI': ('I6', 'I7'),
        # Thumb (T) - only one knuckle
        'MFKT': ('T2', 'T3'),
        # Wrist (W)
        'MoW': ('W1', 'W2'),
    }

    # Generate all midpoints using configuration
    for midpoint_name, (p1_name, p2_name) in midpoint_config.items():
        keypoints_dict[midpoint_name] = calculate_midpoint(
            keypoints_dict[p1_name],
            keypoints_dict[p2_name]
        )

    return keypoints_dict


def generate_the_keypoints_and_distance(keypoints_dict, ppi):
    """
    Generate keypoint measurements and distances using configuration-driven approach.

    REFACTORED: Replaced 336 lines of repetitive measurement code with configuration-driven
    implementation using ProcessingConfig.MEASUREMENT_DEFINITIONS. This eliminates manual
    hardcoding of 39 measurements and improves maintainability.

    Args:
        keypoints_dict: Dictionary of keypoint coordinates
        ppi: Pixels per inch for distance conversion

    Returns:
        Tuple of (keypoints_dict, parts_list, distance_description_list,
                 point_to_point_list, calculated_distance_list, ground_truth_list,
                 black_edges, blue_edges, yellow_edges)
    """
    # Generate midpoints first
    generate_the_midpoints(keypoints_dict)

    # Initialize edge dictionaries for storing keypoint pairs and distances
    black_edges = {}          # Width measurements
    black_edges_distance = {}
    blue_edges = {}           # Length measurements
    blue_edges_distance = {}
    yellow_edges = {}         # Root-to-wrist measurements
    yellow_edges_distance = {}

    # Initialize result lists
    distance_description_list = []
    point_to_point_list = []
    calculated_distance_list = []
    parts_list = []

    # Process all measurements using configuration
    # Each measurement is defined as: (name, key1, key2, point_label, edge_type, finger_part)
    for name, key1, key2, point_label, edge_type, finger_part in ProcessingConfig.MEASUREMENT_DEFINITIONS:
        # Get keypoint pair
        keypoint_pair = (keypoints_dict[key1], keypoints_dict[key2])

        # Calculate distance in physical units (using PPI)
        distance = calculate_distance(keypoint_pair, ppi)

        # Store in appropriate edge dictionaries based on type
        if edge_type == 'black':
            black_edges[name] = keypoint_pair
            black_edges_distance[name] = distance
        elif edge_type == 'blue':
            blue_edges[name] = keypoint_pair
            blue_edges_distance[name] = distance
        elif edge_type == 'yellow':
            yellow_edges[name] = keypoint_pair
            yellow_edges_distance[name] = distance

        # Build result lists
        distance_description_list.append(name)
        point_to_point_list.append(point_label)
        calculated_distance_list.append(distance)
        parts_list.append(finger_part)  # Non-empty for section headers, empty otherwise

    # Initialize ground truth list (populated later with actual measurements)
    ground_truth_list = ['' for _ in range(len(distance_description_list))]

    return keypoints_dict, parts_list, distance_description_list, point_to_point_list, calculated_distance_list, ground_truth_list, black_edges, blue_edges, yellow_edges


def process_data_and_save_to_excel(data, img, output_path, results_file_name, keypoints_dict=None):
    """
    Save measurement data and keypoint coordinates to Excel file.
    
    Args:
        data: Dictionary containing measurement data
        img: Input image path
        output_path: Path to visualization image
        results_file_name: Path to save Excel file
        keypoints_dict: Optional dictionary of keypoint coordinates for extra sheet
    """
    # Create DataFrame and calculate errors
    df = pd.DataFrame(data)
    # df = calculate_errors(df)

    # Set up output folder and file name
    sample_name = img.split(".")[0]
    # output_folder = os.path.join(sample_name.split("/")[0], "xlsx_results")
    # output_file_name = sample_name.split("/")[-1].split(".")[0]
    hand_sizing_results_file = results_file_name
    output_folder = os.path.dirname(hand_sizing_results_file)

    os.makedirs(output_folder, exist_ok=True)

    # Save DataFrame to Excel
    df.to_excel(hand_sizing_results_file, index=False)

    # Adjust Excel workbook formatting
    wb = openpyxl.load_workbook(hand_sizing_results_file)
    adjust_column_width(wb.active)

    # Add image to Excel sheet
    ws2 = wb.create_sheet(title="Prediction Points and Lines")
    predict_img = OpenpyxlImage(output_path)
    ws2.add_image(predict_img, 'A1')

    # Add keypoint coordinates sheet if keypoints_dict is provided
    if keypoints_dict is not None:
        ws3 = wb.create_sheet(title="Keypoint Coordinates")
        
        # Write header row
        ws3['A1'] = "Keypoint"
        ws3['B1'] = "X (pixel)"
        ws3['C1'] = "Y (pixel)"
        
        # Write keypoint data in ordered format (matching ground truth)
        row = 2
        for kp_name in ORDERED_KEYPOINT_NAMES:
            if kp_name in keypoints_dict:
                x, y = keypoints_dict[kp_name]
                ws3[f'A{row}'] = kp_name
                ws3[f'B{row}'] = round(float(x), 3)
                ws3[f'C{row}'] = round(float(y), 3)
                row += 1
        
        # Adjust column widths for the new sheet
        adjust_column_width(ws3)

    wb.save(hand_sizing_results_file)
    print(f"File saved at: {hand_sizing_results_file}")
    print("Finished")


def predict_and_process_palm_keypoints(
    img: str,
    model_path: str,
    result_file_path: str,
    temp_files_path: str,
    keypoints_name_id_dictionary: dict = None,
    actual_length_in_inches: float = 11.0,
    max_point: int = 3,
    adjust: bool = True,
    adjust_keypoints: str = "all",
    del_process_files: bool = True,
    processing_image_path: str = "processing_image_path",
    successful_image_path: str = "successful_image_path",
    use_mediapipe_fusion: bool = True,
    white_threshold: int = 250,
    max_search_distance: int = 80,
    max_rotation_angle: float = 25.0,
    timing_collector: dict = None
    ):
    """
    Use the given YOLO model to detect hand key points and generate results.

    Args:
        img (str): Path to the input image.
        model_path (str): Path to the YOLO model.
        result_file_path (str): Path to save the result file (Excel).
        keypoints_name_id_dictionary (dict, optional): Dictionary mapping keypoint names to IDs, defaults to the system-provided dictionary.
        actual_length_in_inches (float, optional): Actual length in inches, defaults to 11.0 inches.
        max_point (int, optional): Maximum number of possible better points to search for each keypoint, defaults to 5.
        adjust (bool, optional): Whether to adjust the keypoints, defaults to True.
        adjust_keypoints (str, optional): Adjustment mode, optional values ​​are 'all', 'part', 'limit'.

    Returns:
        None

    Raises:
        FileNotFoundError: This error is thrown when the input image or model path does not exist.
        ValueError: This error is thrown when the input parameter exceeds the allowed range.

    Example:
        >>> process_hand_image(
        img="hand.jpg",
        model_path="yolov8.pt",
        result_file_path="results.xlsx"
        )
        """
    try:
        import time
        _tc = timing_collector

        # IR1a: Load YOLO model
        _t0 = time.time()
        model = YOLO(model_path)
        if _tc is not None:
            _tc['IR1_yolo_model_load_s'] = round(time.time() - _t0, 4)

        # IR1b: Inference
        image = cv2.imread(img)
        if image is None:
            raise FileNotFoundError(f"Failed to load image: {img}")
        resized_img = cv2.resize(image, (720, 932))
        cv2.imwrite(img, resized_img)
        _t0 = time.time()
        results = model.predict(img, conf=0, device=str(get_device()))
        result = results[0]
        keypoints = result.keypoints.xy[0].cpu().numpy()
        if _tc is not None:
            _tc['IR1_yolo_inference_s'] = round(time.time() - _t0, 4)
            _tc['ir_yolo_num_detections'] = int(len(result.boxes))
            _tc['ir_yolo_box_confidence'] = round(float(result.boxes.conf[0]), 4) if len(result.boxes) > 0 else None
            _tc['ir_keypoints_nonzero_count'] = int((keypoints != 0).any(axis=1).sum()) if keypoints.ndim == 2 else 0

        # Use resized image in memory instead of reloading
        image = resized_img
        height, width = image.shape[:2]
        ppi = max(width, height) / actual_length_in_inches

        if keypoints_name_id_dictionary is None:
            keypoints_name_id_dictionary = globals().get("keypoints_name_id_dictionary", {})

        # Generate keypoints and distances
        predict_keypoints_dict = yolo_keypoints_generated(keypoints, keypoints_name_id_dictionary)

        # Save raw YOLO keypoint visualization (before any post-processing)
        raw_yolo_keypoints = {
            keypoints_name_id_dictionary.get(str(idx), f"kp_{idx}"): (int(x), int(y))
            for idx, (x, y) in enumerate(keypoints)
        }
        draw_keypoints_on_image(
            image.copy(),
            raw_yolo_keypoints,
            f"{temp_files_path}/yolo_raw_keypoints_before_pp.jpg",
            target="predict"
        )

        fusion = None  # Store fusion object for subsequent adjustments

        _t0_fusion = time.time()
        if use_mediapipe_fusion:
            # if DEBUG: print("=" * 60)
            # if DEBUG: print("Applying MediaPipe + YOLO Fusion...")
            # if DEBUG: print("=" * 60)

            # Step 1: Calculate midpoints first (MTKI, MTKM, MTKR, MTKL, etc.)
            predict_keypoints_dict, _, _, _, _, _, _, _, _ = generate_the_keypoints_and_distance(
                predict_keypoints_dict, ppi
            )

            # Step 2: Initialize fusion model
            fusion = MediaPipeYOLOFusion(
                white_threshold=white_threshold,
                max_search_distance=max_search_distance,
                max_rotation_angle=max_rotation_angle
            )

            # Step 3: Visualize MediaPipe keypoints (for debugging)
            mp_keypoints = fusion.predict_mediapipe_keypoints(image)
            if mp_keypoints:
                fusion.visualize_mediapipe_keypoints(
                    image, mp_keypoints,
                    f"{temp_files_path}/mediapipe_keypoints_debug.jpg"
                )

            # Step 4: Apply fusion correction
            predict_keypoints_dict = fusion.fuse_predictions(image, predict_keypoints_dict)

            # Step 5: Visualize fusion process (newly added)
            fusion.visualize_fusion_process(image, f"{temp_files_path}/fusion_process_visualization.jpg")

            # if DEBUG: print("MediaPipe fusion completed!")
            # if DEBUG: print("=" * 60)

        if _tc is not None:
            _tc['IR2_mediapipe_fusion_s'] = round(time.time() - _t0_fusion, 4) if use_mediapipe_fusion else 0.0
            _tc['ir_mediapipe_fusion_used'] = use_mediapipe_fusion

        # IR3: Keypoint adjustments (post-processing, A3 only). With
        # adjust=False (A2) the raw YOLO keypoints pass through untouched —
        # no snapping and no boundary-anchored corrections of any kind.
        _t0 = time.time()
        if adjust:
            # Apply white pixel adjustment
            predict_keypoints_dict = update_keypoints_with_white_pixels(image, predict_keypoints_dict, adjust_keypoints=adjust_keypoints, max_points=max_point, fusion=fusion)

            # Recompute MoW from the corrected wrist points so the RO and T5
            # adjustments below search toward the updated wrist midpoint
            if 'W1' in predict_keypoints_dict and 'W2' in predict_keypoints_dict:
                predict_keypoints_dict['MoW'] = calculate_midpoint(
                    predict_keypoints_dict['W1'], predict_keypoints_dict['W2']
                )

            # Adjust RO points with boundary lines (using fully adjusted I7, M6, M7, R6, R7, L6)
            predict_keypoints_dict = adjust_ro_points_with_boundaries(image, predict_keypoints_dict, fusion=fusion)

            # Adjust T5 point if it's white (search toward MOW for edge)
            predict_keypoints_dict = adjust_t5_point(image, predict_keypoints_dict, fusion=fusion)

            # Adjust T4 after T5 is finalized: if the bounded snap left T4 off the
            # hand boundary, search along the T5 -> T4 line for the first edge pixel
            predict_keypoints_dict = adjust_t4_point(image, predict_keypoints_dict)

            # Terminal T2/T3 refinement: after every other rule, ensure the
            # thumb IP-breadth endpoints lie on the hand boundary
            predict_keypoints_dict = adjust_t2_t3_boundary(image, predict_keypoints_dict)

        # Recalculate keypoints and distances
        predict_keypoints_dict, parts_list, distance_description_list, point_to_point_list, predict_calculated_distance_list, _, black_edges, blue_edges, yellow_edges = generate_the_keypoints_and_distance(predict_keypoints_dict, ppi)
        if _tc is not None:
            _tc['IR3_keypoint_adjustment_s'] = round(time.time() - _t0, 4)

        # Get ground truth keypoints
        # coco_json_data = get_coco_json(ground_truth_json_path)
        # filename_part = img.split(".")[0]
        # filename_part = filename_part.split("\\")[-1]
        # filename_part = filename_part.split("/")[-1]
        # print(filename_part)
        # image_ground_truth_id = get_image_id_by_filename_part(filename_part, coco_json_data)
        # print(image_ground_truth_id)

        # ground_truth_ppi =  932 / actual_length_in_inches
        # ground_truth_keypoints_dict = extract_keypoints_from_image(image_ground_truth_id, coco_json_data)
        # ground_truth_keypoints_dict, parts_list, distance_description_list, point_to_point_list, ground_truth_calculated_distance_list, _, _, _, _ = generate_the_keypoints_and_distance(ground_truth_keypoints_dict, ground_truth_ppi)

        # IR4: Visualization — draw edges, keypoints, save
        _t0 = time.time()
        draw_edges_on_image_without_saving(image, black_edges, color_set="black")
        draw_edges_on_image_without_saving(image, blue_edges, color_set="blue")
        draw_edges_on_image_without_saving(image, yellow_edges, color_set="yellow")

        for kp_name, (x, y) in predict_keypoints_dict.items():
            kp_position = (int(x), int(y))
            cv2.circle(image, kp_position, radius=3, color=(0, 255, 0), thickness=-1)
            cv2.putText(image, kp_name, kp_position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        shutil.move(processing_image_path, successful_image_path)
        cv2.imwrite(successful_image_path, image)
        if _tc is not None:
            _tc['IR4_visualization_s'] = round(time.time() - _t0, 4)

        # Create data for DataFrame
        data = {
            "Parts": parts_list,
            "Distance Description": distance_description_list,
            "Point to Point": point_to_point_list,
            "Calculated Distance (mm)": predict_calculated_distance_list,
            # "Ground Truth (mm)": ground_truth_calculated_distance_list
        }

        # IR5: File output — JSON + Excel
        _t0 = time.time()
        output_dir = os.path.dirname(result_file_path)
        json_output_path = os.path.join(output_dir, "predicted_keypoints.json")
        pipeline_mode = "A3 (with post-processing)" if use_mediapipe_fusion else "A2 (without post-processing)"
        export_keypoints_to_json(
            keypoints_dict=predict_keypoints_dict,
            output_path=json_output_path,
            input_file=img,
            image_width=width,
            image_height=height,
            pipeline_mode=pipeline_mode
        )

        process_data_and_save_to_excel(data, img, successful_image_path, result_file_path, keypoints_dict=predict_keypoints_dict)
        if _tc is not None:
            _tc['IR5_file_output_s'] = round(time.time() - _t0, 4)

        # Build deletion list for temporary files
        # Note: No longer creating keypoints_output_image.jpg or color-separated files
        # All visualization is saved directly to successful_image_path (visualization.jpg in main output)
        file_paths = []

        # Add img to deletion list only if it wasn't moved (i.e., img is an intermediate file)
        # Note: processing_image_path was already moved to successful_image_path
        if img != processing_image_path and img != successful_image_path:
            # Only delete img if it's a temporary file in intermediates (like resized version)
            # Don't delete if it's the main pt.jpg or rmbg.jpg from output directory
            if os.path.dirname(img) == temp_files_path or '_rmbg.jpg' in img:
                file_paths.append(img)

        if del_process_files and file_paths:
            delete_files(file_paths)

        return result_file_path

    except Exception as e:
        print(f"Error in predict_and_process_palm_keypoints: {e}")
        return "Prediction Failed"


    

    

