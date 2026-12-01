"""
Geometry calculation utilities.

Provides common geometric calculations used across the hand keypoints system.
"""

import numpy as np


def calculate_midpoint(p1, p2):
    """
    Calculate the midpoint of two points.

    Args:
        p1: First point [x, y]
        p2: Second point [x, y]

    Returns:
        numpy.ndarray: Midpoint [x, y]
    """
    return np.array([(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2])


def calculate_point_on_line(p1, p2, ratio):
    """
    Calculate a point at a certain position on a line segment.

    Args:
        p1: Start point [x, y]
        p2: End point [x, y]
        ratio: Position ratio (0.0 at p1, 1.0 at p2)

    Returns:
        numpy.ndarray: Point on line [x, y]
    """
    x = p1[0] + ratio * (p2[0] - p1[0])
    y = p1[1] + ratio * (p2[1] - p1[1])
    return np.array([x, y])


def calculate_distance(p1, p2):
    """
    Calculate Euclidean distance between two points.

    Args:
        p1: First point [x, y] or (x, y)
        p2: Second point [x, y] or (x, y)

    Returns:
        float: Euclidean distance between the two points
    """
    return np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)


def calculate_direction_vector(p1, p2, normalize=True):
    """
    Calculate direction vector from p1 to p2.

    Args:
        p1: Start point [x, y] or (x, y)
        p2: End point [x, y] or (x, y)
        normalize: If True, return unit vector; if False, return raw vector

    Returns:
        tuple: Direction vector (dx, dy)
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    if normalize:
        length = np.sqrt(dx**2 + dy**2)
        if length == 0:
            return (0.0, 0.0)
        return (dx / length, dy / length)

    return (dx, dy)


def shift_point_along_direction(point, direction, distance):
    """
    Shift a point along a direction vector by a specified distance.

    Args:
        point: Starting point [x, y] or (x, y)
        direction: Direction vector (dx, dy), should be normalized for accurate distance
        distance: Distance to shift (in pixels)

    Returns:
        tuple: New point coordinates (x, y)
    """
    return (
        point[0] + direction[0] * distance,
        point[1] + direction[1] * distance
    )


def point_to_line_distance(point, line_p1, line_p2, signed=False):
    """
    Calculate distance from a point to a line defined by two points.

    Args:
        point: The point [x, y] or (x, y)
        line_p1: First point on the line [x, y] or (x, y)
        line_p2: Second point on the line [x, y] or (x, y)
        signed: If True, return signed distance (positive/negative based on side);
                if False, return absolute distance

    Returns:
        float: Distance from point to line
    """
    px, py = point
    x1, y1 = line_p1
    x2, y2 = line_p2

    # Line equation: Ax + By + C = 0
    # where A = (y2 - y1), B = -(x2 - x1), C = (x2-x1)*y1 - (y2-y1)*x1
    A = y2 - y1
    B = -(x2 - x1)
    C = (x2 - x1) * y1 - (y2 - y1) * x1

    denominator = np.sqrt(A**2 + B**2)
    if denominator == 0:
        # Line is degenerate (p1 == p2)
        return calculate_distance(point, line_p1)

    distance = (A * px + B * py + C) / denominator

    return distance if signed else abs(distance)


def line_from_two_points(p1, p2):
    """
    Calculate line equation coefficients from two points.

    The line is represented in the form: ax + by + c = 0
    where (a, b) is a unit normal vector.

    Args:
        p1: First point [x, y] or (x, y)
        p2: Second point [x, y] or (x, y)

    Returns:
        tuple: Line coefficients (a, b, c), or None if points are identical
    """
    x1, y1 = p1
    x2, y2 = p2

    dx = x2 - x1
    dy = y2 - y1

    # Check for degenerate case
    if abs(dx) < 1e-10 and abs(dy) < 1e-10:
        return None

    # Normal vector to the line is (-dy, dx)
    a = -dy
    b = dx

    # Normalize
    norm = np.sqrt(a**2 + b**2)
    a /= norm
    b /= norm

    # Calculate c such that ax1 + by1 + c = 0
    c = -(a * x1 + b * y1)

    return (a, b, c)


def point_to_line_segment_distance(point, seg_p1, seg_p2):
    """
    Calculate distance from a point to a line segment (not infinite line).

    Args:
        point: The point [x, y] or (x, y)
        seg_p1: Segment start point [x, y] or (x, y)
        seg_p2: Segment end point [x, y] or (x, y)

    Returns:
        float: Minimum distance from point to line segment
    """
    px, py = point
    x1, y1 = seg_p1
    x2, y2 = seg_p2

    # Vector from p1 to p2
    dx = x2 - x1
    dy = y2 - y1

    # If segment is a point
    if dx == 0 and dy == 0:
        return calculate_distance(point, seg_p1)

    # Parameter t of the projection of point onto the line
    # t = 0 at p1, t = 1 at p2
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)

    # Clamp t to [0, 1] to stay on segment
    t = max(0, min(1, t))

    # Closest point on segment
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy

    return calculate_distance(point, (closest_x, closest_y))


def calculate_angle_between_vectors(v1, v2, in_degrees=True):
    """
    Calculate angle between two vectors.

    Args:
        v1: First vector (dx1, dy1)
        v2: Second vector (dx2, dy2)
        in_degrees: If True, return angle in degrees; if False, return in radians

    Returns:
        float: Angle between vectors
    """
    # Normalize vectors
    v1_norm = np.sqrt(v1[0]**2 + v1[1]**2)
    v2_norm = np.sqrt(v2[0]**2 + v2[1]**2)

    if v1_norm == 0 or v2_norm == 0:
        return 0.0

    # Calculate dot product
    dot_product = v1[0] * v2[0] + v1[1] * v2[1]

    # Calculate angle
    cos_angle = np.clip(dot_product / (v1_norm * v2_norm), -1.0, 1.0)
    angle = np.arccos(cos_angle)

    return np.degrees(angle) if in_degrees else angle


def rotate_point(point, center, angle_degrees=None, angle_radians=None):
    """
    Rotate a point around a center by a given angle.

    Args:
        point: Point to rotate [x, y] or (x, y)
        center: Center of rotation [x, y] or (x, y)
        angle_degrees: Rotation angle in degrees (positive = counter-clockwise)
        angle_radians: Rotation angle in radians (positive = counter-clockwise)
                      Note: Provide either angle_degrees OR angle_radians, not both

    Returns:
        tuple: Rotated point coordinates (x, y)
    """
    if angle_degrees is not None and angle_radians is not None:
        raise ValueError("Provide either angle_degrees OR angle_radians, not both")

    if angle_degrees is not None:
        angle_rad = np.deg2rad(angle_degrees)
    elif angle_radians is not None:
        angle_rad = angle_radians
    else:
        raise ValueError("Must provide either angle_degrees or angle_radians")

    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)

    # Translate to origin
    px = point[0] - center[0]
    py = point[1] - center[1]

    # Rotate
    rotated_x = px * cos_angle - py * sin_angle
    rotated_y = px * sin_angle + py * cos_angle

    # Translate back
    return (
        rotated_x + center[0],
        rotated_y + center[1]
    )


def calculate_perpendicular_direction(p1, p2):
    """
    Calculate perpendicular direction vector (unit vector).

    Args:
        p1: Start point [x, y] or (x, y)
        p2: End point [x, y] or (x, y)

    Returns:
        tuple: Normalized perpendicular direction vector (dx, dy)
               Returns (0, 0) if points are identical
    """
    # Original direction vector
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    # Perpendicular direction (rotate 90 degrees)
    perp_dx = -dy
    perp_dy = dx

    # Normalize
    length = np.sqrt(perp_dx**2 + perp_dy**2)
    if length == 0:
        return (0.0, 0.0)

    return (perp_dx / length, perp_dy / length)


def calculate_line_intersection(line1_p1, line1_p2, line2_p1, line2_p2):
    """
    Calculate intersection point of two lines.

    Args:
        line1_p1: First point of line 1 [x, y] or (x, y)
        line1_p2: Second point of line 1 [x, y] or (x, y)
        line2_p1: First point of line 2 [x, y] or (x, y)
        line2_p2: Second point of line 2 [x, y] or (x, y)

    Returns:
        tuple: Intersection point (x, y), or None if lines are parallel
    """
    x1, y1 = line1_p1
    x2, y2 = line1_p2
    x3, y3 = line2_p1
    x4, y4 = line2_p2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

    # Parallel or coincident lines
    if abs(denom) < 1e-10:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom

    # Calculate intersection point
    intersect_x = x1 + t * (x2 - x1)
    intersect_y = y1 + t * (y2 - y1)

    return (intersect_x, intersect_y)


def calculate_rotation_angle_between_lines(line1_p1, line1_p2, line2_p1, line2_p2, in_degrees=False):
    """
    Calculate rotation angle from line1 to line2.

    Args:
        line1_p1: First point of line 1 [x, y] or (x, y)
        line1_p2: Second point of line 1 [x, y] or (x, y)
        line2_p1: First point of line 2 [x, y] or (x, y)
        line2_p2: Second point of line 2 [x, y] or (x, y)
        in_degrees: If True, return angle in degrees; if False, return in radians

    Returns:
        float: Rotation angle (counter-clockwise is positive)
               Range: [-π, π] radians or [-180, 180] degrees
    """
    # Calculate direction vectors
    dx1 = line1_p2[0] - line1_p1[0]
    dy1 = line1_p2[1] - line1_p1[1]

    dx2 = line2_p2[0] - line2_p1[0]
    dy2 = line2_p2[1] - line2_p1[1]

    # Calculate angles
    angle1 = np.arctan2(dy1, dx1)
    angle2 = np.arctan2(dy2, dx2)

    # Angle difference
    angle_diff = angle2 - angle1

    # Normalize to [-π, π]
    while angle_diff > np.pi:
        angle_diff -= 2 * np.pi
    while angle_diff < -np.pi:
        angle_diff += 2 * np.pi

    return np.degrees(angle_diff) if in_degrees else angle_diff


def rotate_and_scale_point(point, center, angle_radians, scale):
    """
    Apply rotation and uniform scaling transformation to a point.

    Args:
        point: Point to transform [x, y] or (x, y)
        center: Transformation center [x, y] or (x, y)
        angle_radians: Rotation angle in radians (counter-clockwise is positive)
        scale: Uniform scale factor

    Returns:
        tuple: Transformed point coordinates (x, y)
    """
    px, py = point
    cx, cy = center

    # Translate to origin
    px -= cx
    py -= cy

    # Scale first
    px *= scale
    py *= scale

    # Then rotate
    cos_a = np.cos(angle_radians)
    sin_a = np.sin(angle_radians)

    new_px = px * cos_a - py * sin_a
    new_py = px * sin_a + py * cos_a

    # Translate back
    new_px += cx
    new_py += cy

    return (new_px, new_py)


def nonuniform_scale_point(point, center, scale_x, scale_y):
    """
    Apply non-uniform scaling transformation to a point.

    Args:
        point: Point to transform [x, y] or (x, y)
        center: Transformation center [x, y] or (x, y)
        scale_x: Scale factor in x direction
        scale_y: Scale factor in y direction

    Returns:
        tuple: Transformed point coordinates (x, y)
    """
    px, py = point
    cx, cy = center

    # Translate to origin
    px -= cx
    py -= cy

    # Non-uniform scaling
    new_px = px * scale_x
    new_py = py * scale_y

    # Translate back
    new_px += cx
    new_py += cy

    return (new_px, new_py)


def order_points(pts):
    """
    Sort four corner points in consistent order.

    Orders points as: [top-left, top-right, bottom-right, bottom-left]

    Args:
        pts: Array-like of 4 points, each with [x, y] coordinates
            Shape can be (4, 2) or list of 4 coordinate pairs

    Returns:
        numpy.ndarray: Ordered points array with shape (4, 2)
            [0]: Top-left (minimum sum of x+y)
            [1]: Top-right (minimum difference of y-x)
            [2]: Bottom-right (maximum sum of x+y)
            [3]: Bottom-left (maximum difference of y-x)

    Example:
        >>> corners = np.array([[100, 200], [400, 150], [380, 450], [120, 480]])
        >>> ordered = order_points(corners)
        >>> # Returns corners in TL, TR, BR, BL order
    """
    pts = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")

    # Top-left has smallest sum (x+y), bottom-right has largest sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-left
    rect[2] = pts[np.argmax(s)]  # Bottom-right

    # Top-right has smallest diff (y-x), bottom-left has largest diff
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right
    rect[3] = pts[np.argmax(diff)]  # Bottom-left

    return rect


def calculate_perspective_transform_dimensions(rect_points, target_aspect_ratio=None):
    """
    Calculate optimal dimensions for perspective transformation.

    This function computes the maximum width and height from a quadrilateral's
    four corner points, then adjusts them to match a target aspect ratio (e.g., A4 paper).

    Args:
        rect_points: Ordered rectangle points [TL, TR, BR, BL] as numpy array (4, 2)
                    or list of 4 coordinate pairs
        target_aspect_ratio: Target aspect ratio (height/width).
                           If None, returns unadjusted dimensions.
                           Common values:
                           - 1.294117 for A4 paper (11/8.5 inches)
                           - 1.414 for ISO A-series (√2)

    Returns:
        tuple: (maxWidth, maxHeight, dst_points)
            - maxWidth: Maximum width adjusted to aspect ratio
            - maxHeight: Maximum height adjusted to aspect ratio
            - dst_points: Destination points for cv2.getPerspectiveTransform()
                         Array shape (4, 2) with corners: [[0,0], [W-1,0], [W-1,H-1], [0,H-1]]

    Example:
        >>> # A4 paper corners
        >>> corners = np.array([[10, 20], [800, 30], [790, 1050], [20, 1040]])
        >>> width, height, dst = calculate_perspective_transform_dimensions(
        ...     corners, target_aspect_ratio=1.294117
        ... )
        >>> # Use with OpenCV
        >>> M = cv2.getPerspectiveTransform(corners.astype('float32'), dst)
        >>> warped = cv2.warpPerspective(image, M, (width, height))

    Algorithm:
        1. Calculate widths from top and bottom edges
        2. Calculate heights from left and right edges
        3. Take maximum of each dimension
        4. If target_aspect_ratio provided:
           - Calculate adjustment differences for both dimensions
           - Choose the adjustment that minimizes distortion
           - Apply adjustment to maintain target aspect ratio
    """
    rect = np.array(rect_points, dtype="float32")

    # Calculate widths: bottom line and top line
    widthA = calculate_distance(rect[2], rect[3])  # Bottom: BR to BL
    widthB = calculate_distance(rect[1], rect[0])  # Top: TR to TL

    # Calculate heights: right line and left line
    heightA = calculate_distance(rect[1], rect[2])  # Right: TR to BR
    heightB = calculate_distance(rect[0], rect[3])  # Left: TL to BL

    # Take maximum dimensions
    maxWidth = max(int(widthA), int(widthB))
    maxHeight = max(int(heightA), int(heightB))

    # Adjust to target aspect ratio if provided
    if target_aspect_ratio is not None:
        # Calculate how much we'd need to adjust each dimension
        diffWidth = abs(maxWidth - (maxHeight / target_aspect_ratio))
        diffHeight = abs(maxHeight - (maxWidth * target_aspect_ratio)) / target_aspect_ratio

        # Choose the adjustment that minimizes distortion
        if diffWidth > diffHeight:
            # Adjust height to match width
            maxHeight = int(maxWidth * target_aspect_ratio)
        else:
            # Adjust width to match height
            maxWidth = int(maxHeight / target_aspect_ratio)

    # Create destination points for perspective transform
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    return maxWidth, maxHeight, dst


def search_edge_in_3x3_neighborhood(search_x, search_y, edge_detector, width, height):
    """
    Search for a valid edge point in a 3x3 neighborhood around a given point.

    This function searches all 9 positions in a 3x3 grid centered at (search_x, search_y)
    and returns the first valid edge point found.

    Args:
        search_x: X coordinate of the center point
        search_y: Y coordinate of the center point
        edge_detector: EdgeDetector instance with is_valid_edge_point() method
        width: Image width (for boundary checking)
        height: Image height (for boundary checking)

    Returns:
        tuple: (edge_point, found) where:
            - edge_point: (x, y) coordinates of the found edge point, or None
            - found: Boolean indicating if an edge point was found
    """
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            check_x = int(search_x + dx)
            check_y = int(search_y + dy)

            # Ensure coordinates are within image bounds
            if 0 <= check_x < width and 0 <= check_y < height:
                # Check if it's a valid edge point
                if edge_detector.is_valid_edge_point(check_x, check_y):
                    return (check_x, check_y), True

    return None, False
