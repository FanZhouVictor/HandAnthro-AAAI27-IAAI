"""
Visualization utilities for hand keypoints prediction.

This module contains reusable functions for drawing keypoints, edges, and other
visualizations on images.
"""

import cv2
import numpy as np
from typing import Dict, Tuple
from .config import ProcessingConfig


def draw_edges_on_image_without_saving(
    image: np.ndarray,
    edges_dict: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]],
    color_set: str = "black"
) -> None:
    """
    Draw edges (line segments) on an image WITHOUT saving to disk.
    
    This function draws lines in-place on the provided image for creating
    a combined visualization with multiple edge types.

    Args:
        image: Input image (will be modified in-place)
        edges_dict: Dictionary mapping edge names to (point1, point2) tuples
        color_set: Color choice ("black", "blue", or "yellow")

    Returns:
        None (modifies image in-place)
    """
    # Select color based on color_set
    color_map = {
        "black": ProcessingConfig.VIS_COLORS['black'],
        "blue": ProcessingConfig.VIS_COLORS['blue'],
        "yellow": ProcessingConfig.VIS_COLORS['yellow']
    }
    color = color_map.get(color_set, ProcessingConfig.VIS_COLORS['black'])

    # Draw all edges
    for edge_name, (point1, point2) in edges_dict.items():
        point1 = tuple(map(int, point1))
        point2 = tuple(map(int, point2))
        cv2.line(image, point1, point2, color, 2)


def draw_edges_on_image(
    image: np.ndarray,
    edges_dict: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]],
    color_set: str = "black",
    output_path: str = ".jpg",
    temp_files_path: str = "./intermediate_files"
) -> str:
    """
    Draw edges (line segments) on an image and save to disk.
    
    DEPRECATED: This function creates redundant intermediate files.
    Use draw_edges_on_image_without_saving() instead for better performance.

    Args:
        image: Input image (will be modified in-place)
        edges_dict: Dictionary mapping edge names to (point1, point2) tuples
        color_set: Color choice ("black", "blue", or "yellow")
        output_path: Path or filename for the output image (basename will be extracted automatically)
        temp_files_path: Directory to save the output image

    Returns:
        str: Path to the saved output image
    """
    # Select color based on color_set
    color_map = {
        "black": ProcessingConfig.VIS_COLORS['black'],
        "blue": ProcessingConfig.VIS_COLORS['blue'],
        "yellow": ProcessingConfig.VIS_COLORS['yellow']
    }
    color = color_map.get(color_set, ProcessingConfig.VIS_COLORS['black'])

    # Draw all edges
    for edge_name, (point1, point2) in edges_dict.items():
        point1 = tuple(map(int, point1))
        point2 = tuple(map(int, point2))
        cv2.line(image, point1, point2, color, 2)

    # Save output image - extract basename to handle both full paths and filenames
    import os
    base_filename = os.path.basename(output_path)
    final_output_path = os.path.join(temp_files_path, f"{color_set}_liens_{base_filename}")
    cv2.imwrite(final_output_path, image)
    return final_output_path


def draw_keypoints_on_image(
    image: np.ndarray,
    keypoints_dict: Dict[str, Tuple[float, float]],
    output_path: str,
    target: str = "predict"
) -> str:
    """
    Draw keypoints on an image with optional labels.

    Args:
        image: Input image (will be modified in-place)
        keypoints_dict: Dictionary mapping keypoint names to (x, y) coordinates
        output_path: Path to save the output image
        target: Drawing mode - "predict" (green circles with labels) or "ground_truth" (red circles only)

    Returns:
        str: Path to the saved output image
    """
    for kp_name, (x, y) in keypoints_dict.items():
        kp_position = (int(x), int(y))

        if target == "predict":
            # Green circles with text labels (blue text)
            cv2.circle(image, kp_position, radius=3, color=ProcessingConfig.VIS_COLORS['green'], thickness=-1)
            cv2.putText(image, kp_name, kp_position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, ProcessingConfig.VIS_COLORS['Oblue'], 2)
        else:
            # Red circles only (for ground truth)
            cv2.circle(image, kp_position, radius=3, color=ProcessingConfig.VIS_COLORS['red'], thickness=-1)

    cv2.imwrite(output_path, image)
    return output_path


def draw_keypoints_and_labels(
    image: np.ndarray,
    keypoints: Dict[int, Tuple[int, int]],
    point_color: Tuple[int, int, int] = None,
    label_color: Tuple[int, int, int] = None,
    point_radius: int = 5,
    with_labels: bool = True
) -> np.ndarray:
    """
    Draw keypoints with optional numeric labels on an image.

    This is a more generic version for drawing numbered keypoints (e.g., MediaPipe).

    Args:
        image: Input image (will be modified in-place)
        keypoints: Dictionary mapping keypoint indices to (x, y) coordinates
        point_color: Color for keypoint circles (default: green from config)
        label_color: Color for text labels (default: red from config)
        point_radius: Radius of keypoint circles
        with_labels: Whether to draw text labels

    Returns:
        np.ndarray: Modified image
    """
    if point_color is None:
        point_color = ProcessingConfig.VIS_COLORS['green']
    if label_color is None:
        label_color = ProcessingConfig.VIS_COLORS['red']

    for idx, (x, y) in keypoints.items():
        cv2.circle(image, (x, y), point_radius, point_color, -1)
        if with_labels:
            cv2.putText(image, str(idx), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, label_color, 1)

    return image


def draw_lines_between_keypoints(
    image: np.ndarray,
    keypoints: Dict,
    line_pairs: Dict[str, Tuple],
    line_color: Tuple[int, int, int] = None,
    line_thickness: int = 2
) -> np.ndarray:
    """
    Draw lines connecting pairs of keypoints.

    Args:
        image: Input image (will be modified in-place)
        keypoints: Dictionary of keypoints (can use int or string keys)
        line_pairs: Dictionary mapping names to (start_key, end_key) tuples
        line_color: Color for lines (default: purple from config)
        line_thickness: Thickness of lines

    Returns:
        np.ndarray: Modified image
    """
    if line_color is None:
        line_color = ProcessingConfig.VIS_COLORS['purple']

    for name, (start_key, end_key) in line_pairs.items():
        if start_key in keypoints and end_key in keypoints:
            start = keypoints[start_key]
            end = keypoints[end_key]
            cv2.line(image, start, end, line_color, line_thickness)

    return image


def visualize_mediapipe_keypoints(
    image: np.ndarray,
    mediapipe_keypoints: Dict[int, Tuple[int, int]],
    output_path: str,
    save_enabled: bool = False
) -> None:
    """
    Visualize MediaPipe keypoints (intermediate debug image)

    Args:
        image: Input image (BGR format)
        mediapipe_keypoints: Dictionary mapping keypoint indices to (x, y) coordinates
        output_path: Path to save the output image
        save_enabled: Whether to save the visualization (controlled by SAVE_INTERMEDIATE_IMAGES flag)

    Returns:
        None
    """
    # Only generate and save when intermediate image saving is enabled
    if not save_enabled:
        return

    img_copy = image.copy()

    # Draw all keypoints with numeric labels
    draw_keypoints_and_labels(img_copy, mediapipe_keypoints, point_radius=5)

    # Draw finger midlines
    draw_lines_between_keypoints(img_copy, mediapipe_keypoints, ProcessingConfig.MEDIAPIPE_FINGER_LINES)

    cv2.imwrite(output_path, img_copy)


def visualize_fusion_process(
    image: np.ndarray,
    debug_info: Dict,
    boundary_lines: Dict = None,
    boundary_fit_points: Dict = None,
    output_path: str = "fusion_process_visualization.jpg",
    save_enabled: bool = False
) -> None:
    """
    Visualize fusion process (rotation + uniform scaling transform) (intermediate debug image)

    Displays:
    - MediaPipe finger lines (gray, from root to new fingertip)
    - YOLO old fingertip points (red)
    - New fingertip points (orange)
    - Transform center point (cyan)
    - Perpendicular foot (yellow)
    - Perpendicular line (blue)
    - Edge points (purple)
    - Transform parameter annotations (green text: rotation angle and scale ratio)

    Args:
        image: Input image (BGR format)
        debug_info: Dictionary containing debug information for each finger
        boundary_lines: Dictionary of boundary line coefficients (optional)
        boundary_fit_points: Dictionary of points used for boundary line fitting (optional)
        output_path: Path to save the output image
        save_enabled: Whether to save the visualization (controlled by SAVE_INTERMEDIATE_IMAGES flag)

    Returns:
        None
    """
    # Only generate and save when intermediate image saving is enabled
    if not save_enabled:
        return

    img_copy = image.copy()

    # Define colors (using color constants from config)
    GRAY = ProcessingConfig.VIS_COLORS['gray']              # MediaPipe finger line
    RED = ProcessingConfig.VIS_COLORS['red']                 # YOLO old fingertip point
    ORANGE = ProcessingConfig.VIS_COLORS['orange']           # New fingertip point
    CYAN = ProcessingConfig.VIS_COLORS['cyan']               # Transform center point
    YELLOW = ProcessingConfig.VIS_COLORS['yellow']           # Perpendicular foot
    PERPENDICULAR_BLUE = ProcessingConfig.VIS_COLORS['blue'] # Perpendicular line
    PURPLE = ProcessingConfig.VIS_COLORS['purple']           # Edge points
    GREEN = ProcessingConfig.VIS_COLORS['green']             # Annotation text

    # Draw legend
    BLACK = ProcessingConfig.VIS_COLORS['black']  # Legend text color
    legend_y = 30
    cv2.putText(img_copy, "Legend:", (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLACK, 2)

    cv2.line(img_copy, (100, legend_y - 5), (150, legend_y - 5), GRAY, 2)
    cv2.putText(img_copy, "MediaPipe finger line", (160, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1)

    legend_y += 25
    cv2.circle(img_copy, (125, legend_y - 5), 5, RED, -1)
    cv2.putText(img_copy, "YOLO old fingertip", (160, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1)

    legend_y += 25
    cv2.circle(img_copy, (125, legend_y - 5), 5, ORANGE, -1)
    cv2.putText(img_copy, "New fingertip", (160, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1)

    legend_y += 25
    cv2.circle(img_copy, (125, legend_y - 5), 5, CYAN, -1)
    cv2.putText(img_copy, "Transform center", (160, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1)

    legend_y += 25
    cv2.circle(img_copy, (125, legend_y - 5), 6, YELLOW, -1)
    cv2.putText(img_copy, "Perpendicular foot", (160, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1)

    legend_y += 25
    cv2.line(img_copy, (100, legend_y - 5), (150, legend_y - 5), PERPENDICULAR_BLUE, 2)
    cv2.putText(img_copy, "Perpendicular line", (160, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1)

    legend_y += 25
    cv2.circle(img_copy, (125, legend_y - 5), 5, PURPLE, -1)
    cv2.putText(img_copy, "Edge points", (160, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1)

    # Iterate through debug information for each finger
    for finger_name, info in debug_info.items():
        # 1. Draw edge points (purple circles)
        if 'edge_points' in info:
            edge1, edge2 = info['edge_points']
            if edge1 is not None:
                edge1_int = (int(edge1[0]), int(edge1[1]))
                cv2.circle(img_copy, edge1_int, 5, PURPLE, -1)
            if edge2 is not None:
                edge2_int = (int(edge2[0]), int(edge2[1]))
                cv2.circle(img_copy, edge2_int, 5, PURPLE, -1)

        # 2. Draw perpendicular foot (yellow circle)
        if 'perpendicular_foot' in info:
            foot = info['perpendicular_foot']
            foot_int = (int(foot[0]), int(foot[1]))
            cv2.circle(img_copy, foot_int, 6, YELLOW, -1)

        # 3. Draw perpendicular line (blue line)
        if 'perpendicular_line' in info:
            perp_end1, perp_end2 = info['perpendicular_line']
            end1_int = (int(perp_end1[0]), int(perp_end1[1]))
            end2_int = (int(perp_end2[0]), int(perp_end2[1]))
            cv2.line(img_copy, end1_int, end2_int, PERPENDICULAR_BLUE, 2, cv2.LINE_AA)

        # 4. Draw MediaPipe finger line (gray, from root to new fingertip)
        if 'mediapipe_line' in info:
            mp_start, mp_end = info['mediapipe_line']
            mp_start_int = (int(mp_start[0]), int(mp_start[1]))
            mp_end_int = (int(mp_end[0]), int(mp_end[1]))
            cv2.line(img_copy, mp_start_int, mp_end_int, GRAY, 2, cv2.LINE_AA)

        # 5. Draw YOLO old fingertip point (red circle)
        if 'yolo_original_fingertip' in info:
            old_tip = info['yolo_original_fingertip']
            old_tip_int = (int(old_tip[0]), int(old_tip[1]))
            cv2.circle(img_copy, old_tip_int, 7, RED, -1)

        # 6. Draw new fingertip point (orange circle)
        if 'new_fingertip' in info:
            new_tip = info['new_fingertip']
            new_tip_int = (int(new_tip[0]), int(new_tip[1]))
            cv2.circle(img_copy, new_tip_int, 7, ORANGE, -1)

            # Add label for new fingertip point
            if 'new_fingertip_name' in info:
                name = info['new_fingertip_name']
                cv2.putText(img_copy, name, (new_tip_int[0] + 10, new_tip_int[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, ORANGE, 1, cv2.LINE_AA)

        # 7. Draw transform center point (cyan circle)
        if 'transform_center' in info:
            center = info['transform_center']
            center_int = (int(center[0]), int(center[1]))
            cv2.circle(img_copy, center_int, 8, CYAN, -1)

            # Add transform parameter annotation (green text)
            if 'rotation_angle' in info and 'scale' in info:
                angle_degrees = info['angle_degrees']
                scale = info['scale']
                status = info.get('status', 'unknown')

                # Display different text based on status
                if status == 'transformed':
                    label = f"{finger_name}: {angle_degrees:.1f}deg, {scale:.2f}x"
                else:
                    label = f"{finger_name}: ({status})"

                # Annotation position: next to transform center
                text_pos = (center_int[0] + 15, center_int[1])
                cv2.putText(img_copy, label, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA)

    # 8. Draw inter-finger boundary lines and fit points (each boundary line in different color)
    if boundary_lines:
        h, w = image.shape[:2]

        # Define different colors for each boundary line (using color constants from config)
        boundary_colors = {
            'index_middle': ProcessingConfig.VIS_COLORS['orange'],    # Orange
            'middle_ring': ProcessingConfig.VIS_COLORS['purple'],     # Magenta
            'ring_little': ProcessingConfig.VIS_COLORS['cyan']        # Cyan
        }

        for boundary_name, line_coeffs in boundary_lines.items():
            # Get color for this boundary line
            boundary_color = boundary_colors.get(boundary_name, ProcessingConfig.VIS_COLORS['orange'])  # Default orange
            a, b, c = line_coeffs

            # Calculate intersection points of boundary line with image borders
            # Line equation: ax + by + c = 0
            points = []

            # Intersection with left border (x=0)
            if abs(b) > 1e-6:
                y = int(-c / b)
                if 0 <= y < h:
                    points.append((0, y))

            # Intersection with right border (x=w-1)
            if abs(b) > 1e-6:
                y = int(-(a * (w - 1) + c) / b)
                if 0 <= y < h:
                    points.append((w - 1, y))

            # Intersection with top border (y=0)
            if abs(a) > 1e-6:
                x = int(-c / a)
                if 0 <= x < w:
                    points.append((x, 0))

            # Intersection with bottom border (y=h-1)
            if abs(a) > 1e-6:
                x = int(-(b * (h - 1) + c) / a)
                if 0 <= x < w:
                    points.append((x, h - 1))

            # If at least two intersection points found, draw boundary line
            if len(points) >= 2:
                # Draw using first two points
                cv2.line(img_copy, points[0], points[1], boundary_color, 2, cv2.LINE_AA)

                # Add label at midpoint
                mid_x = (points[0][0] + points[1][0]) // 2
                mid_y = (points[0][1] + points[1][1]) // 2
                label = boundary_name.replace('_', '-')
                cv2.putText(img_copy, label, (mid_x + 5, mid_y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, boundary_color, 1, cv2.LINE_AA)

            # Draw midpoints used for fitting (also using boundary line color)
            if boundary_fit_points and boundary_name in boundary_fit_points:
                fit_points = boundary_fit_points[boundary_name]
                for idx, fit_point in enumerate(fit_points):
                    fit_x, fit_y = int(fit_point[0]), int(fit_point[1])
                    # Draw fit point (filled circle, using boundary line color)
                    cv2.circle(img_copy, (fit_x, fit_y), 6, boundary_color, -1)
                    # Draw white border for increased visibility
                    cv2.circle(img_copy, (fit_x, fit_y), 6, ProcessingConfig.VIS_COLORS['white'], 1)
                    # Add point sequence number annotation
                    cv2.putText(img_copy, str(idx), (fit_x + 8, fit_y - 8),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, boundary_color, 1, cv2.LINE_AA)

    # Save image
    cv2.imwrite(output_path, img_copy)


def visualize_comparison_three_methods(
    image,
    yolo_keypoints_dict,
    adjusted_keypoints_dict,
    ground_truth_keypoints_dict,
    output_path="comparison_visualization.jpg"
):
    """
    Create a comparison visualization showing keypoints from three methods:
    - YOLO original prediction (dark red)
    - MediaPipe and edge search adjusted keypoints (dark blue)
    - Ground Truth (dark yellow)

    Generated and saved only when SAVE_INTERMEDIATE_IMAGES=True

    Args:
    image: Input image
    yolo_keypoints_dict: Keypoint dictionary from YOLO original prediction {name: (x, y)}
    adjusted_keypoints_dict: Adjusted keypoint dictionary {name: (x, y)}
    ground_truth_keypoints_dict: Ground Truth keypoint dictionary {name: (x, y)}
    output_path: Output image path
    """

    img_copy = image.copy()

    # Define three colors (BGR format)
    DARK_RED = (0, 0, 189)        # Deep Red - YOLO Original Prediction
    DARK_BLUE = (189, 0, 0)       # Dark blue - after adjustment
    DARK_YELLOW = (0, 189, 189)   # Dark Yellow - Ground Truth

    # Define keypoint radius and font size
    POINT_RADIUS = 4
    FONT_SCALE = 0.4
    FONT_THICKNESS = 1
    LABEL_OFFSET_X = 10
    LABEL_OFFSET_Y = -10

    # Plot Figure
    legend_y = 30
    legend_x = 10
    cv2.putText(img_copy, "Legend:", (legend_x, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    legend_y += 30
    cv2.circle(img_copy, (legend_x + 50, legend_y - 5), POINT_RADIUS, DARK_RED, -1)
    cv2.putText(img_copy, "YOLO Original", (legend_x + 70, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, DARK_RED, 2)

    legend_y += 30
    cv2.circle(img_copy, (legend_x + 50, legend_y - 5), POINT_RADIUS, DARK_BLUE, -1)
    cv2.putText(img_copy, "MediaPipe+Edge Adjusted", (legend_x + 70, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, DARK_BLUE, 2)

    legend_y += 30
    cv2.circle(img_copy, (legend_x + 50, legend_y - 5), POINT_RADIUS, DARK_YELLOW, -1)
    cv2.putText(img_copy, "Ground Truth", (legend_x + 70, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, DARK_YELLOW, 2)

    # Draw the Ground Truth key points (dark yellow)
    for kp_name, (x, y) in ground_truth_keypoints_dict.items():
        kp_position = (int(x), int(y))
        cv2.circle(img_copy, kp_position, POINT_RADIUS, DARK_YELLOW, -1)
        cv2.putText(img_copy, kp_name, (kp_position[0] + LABEL_OFFSET_X, kp_position[1] + LABEL_OFFSET_Y),
                   cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, DARK_YELLOW, FONT_THICKNESS, cv2.LINE_AA)

    # Plot the original YOLO prediction keypoints (dark red)
    for kp_name, (x, y) in yolo_keypoints_dict.items():
        kp_position = (int(x), int(y))
        cv2.circle(img_copy, kp_position, POINT_RADIUS, DARK_RED, -1)
        # cv2.putText(img_copy, kp_name, (kp_position[0] + LABEL_OFFSET_X, kp_position[1] + LABEL_OFFSET_Y),
        #            cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, DARK_RED, FONT_THICKNESS, cv2.LINE_AA)

    # Draw the adjusted key points (dark blue)
    for kp_name, (x, y) in adjusted_keypoints_dict.items():
        kp_position = (int(x), int(y))
        cv2.circle(img_copy, kp_position, POINT_RADIUS, DARK_BLUE, -1)
        cv2.putText(img_copy, kp_name, (kp_position[0] + LABEL_OFFSET_X, kp_position[1] + LABEL_OFFSET_Y),
                   cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, DARK_BLUE, FONT_THICKNESS, cv2.LINE_AA)

    # Save Image
    cv2.imwrite(output_path, img_copy)