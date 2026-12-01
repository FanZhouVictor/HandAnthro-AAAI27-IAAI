"""
Edge Detection Utilities Module

This module provides unified edge detection functionality to eliminate code duplication.
Primarily used for detecting hand edges in background-removed images.
"""

import numpy as np
from typing import Tuple, Optional, List


class EdgeDetector:
    """Unified edge detection utility class

    Used for detecting edge points in images, primarily for adjusting hand keypoints to edges.

    Attributes:
        image: Input image (BGR format)
        height: Image height
        width: Image width
        white_threshold: White pixel threshold (default 230)
        min_non_white_neighbors: Minimum non-white neighbors for valid edge point (default 3)
        min_white_neighbors: Minimum white neighbors for valid edge point (default 1)
    """

    # 8-directional neighbor offsets
    DIRECTIONS_8 = [(0, 1), (1, 1), (1, 0), (1, -1),
                     (0, -1), (-1, -1), (-1, 0), (-1, 1)]

    def __init__(self,
                 image: np.ndarray,
                 white_threshold: int = 230,
                 min_non_white_neighbors: int = 3,
                 min_white_neighbors: int = 1):
        """Initialize edge detector

        Args:
            image: Input image (BGR or RGB format)
            white_threshold: White pixel threshold, pixels with all channels above this value are considered white
            min_non_white_neighbors: Minimum non-white neighbors required for valid edge point
            min_white_neighbors: Minimum white neighbors required for valid edge point
        """
        self.image = image
        self.height, self.width = image.shape[:2]
        self.white_threshold = white_threshold
        self.min_non_white_neighbors = min_non_white_neighbors
        self.min_white_neighbors = min_white_neighbors

    def is_white_pixel(self, x: int, y: int) -> bool:
        """Check if the pixel at the specified coordinates is white

        Args:
            x: Pixel x coordinate
            y: Pixel y coordinate

        Returns:
            True if pixel is within image bounds and all channel values are above threshold, False otherwise
        """
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False

        pixel = self.image[y, x]

        # Support both grayscale and color images
        if len(pixel.shape) == 0 or pixel.ndim == 0:  # Single channel
            return pixel > self.white_threshold
        else:  # Multi-channel
            return np.all(pixel > self.white_threshold)

    def is_valid_edge_point(self, x: int, y: int) -> bool:
        """Check if the point is a valid edge point

        Definition of valid edge point:
        1. The point itself is not white
        2. At least min_non_white_neighbors of the 8 neighbors are non-white
        3. At least min_white_neighbors of the 8 neighbors are white

        Args:
            x: Pixel x coordinate
            y: Pixel y coordinate

        Returns:
            True if it's a valid edge point, False otherwise
        """
        # Check if coordinates are within range
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False

        # The point itself must not be white
        if self.is_white_pixel(x, y):
            return False

        # Count the colors of 8 neighbors
        non_white_count = 0
        white_count = 0

        for dx, dy in self.DIRECTIONS_8:
            nx, ny = x + dx, y + dy
            if self.is_white_pixel(nx, ny):
                white_count += 1
            else:
                non_white_count += 1

        # Determine if edge point conditions are met
        return (non_white_count >= self.min_non_white_neighbors and
                white_count >= self.min_white_neighbors)

    def search_edge_along_direction(self,
                                      start_point: Tuple[float, float],
                                      direction: Tuple[float, float],
                                      max_distance: int,
                                      check_area_size: int = 1) -> Tuple[Optional[Tuple[int, int]], Optional[int]]:
        """Search for the nearest edge point along a specified direction

        Starting from the start point, search outward along the specified direction until finding
        the first valid edge point or reaching the maximum distance.
        Checks a small area (default 3x3) at each search position to improve robustness.

        Args:
            start_point: Starting point coordinates (x, y)
            direction: Search direction vector (dx, dy), should be normalized
            max_distance: Maximum search distance (pixels)
            check_area_size: Radius of area to check at each position (default 1, meaning 3x3 area)

        Returns:
            Tuple (edge_point, distance):
            - edge_point: Coordinates of found edge point (x, y), None if not found
            - distance: Distance from start point to edge point, None if not found
        """
        x, y = int(start_point[0]), int(start_point[1])
        dir_x, dir_y = direction

        for distance in range(1, max_distance + 1):
            # Calculate current search position
            search_x = x + dir_x * distance
            search_y = y + dir_y * distance

            # Check the area around the search position
            for dx in range(-check_area_size, check_area_size + 1):
                for dy in range(-check_area_size, check_area_size + 1):
                    check_x = int(search_x + dx)
                    check_y = int(search_y + dy)

                    if self.is_valid_edge_point(check_x, check_y):
                        return (check_x, check_y), distance

        # Edge point not found
        return None, None

    def find_nearest_edge_in_multiple_directions(self,
                                                   start_point: Tuple[float, float],
                                                   primary_direction: Tuple[float, float],
                                                   max_distance: int,
                                                   angle_range: float = 45.0,
                                                   num_directions: int = 9) -> Tuple[Optional[Tuple[int, int]], Optional[float]]:
        """Search for the nearest edge point in multiple directions

        Starting from the primary direction, try multiple directions within a specified angle range
        and return the nearest edge point. This method is more robust than single-direction search.

        Args:
            start_point: Starting point coordinates (x, y)
            primary_direction: Primary search direction (dx, dy)
            max_distance: Maximum search distance
            angle_range: Angle search range (degrees), search within ±angle_range from primary direction
            num_directions: Number of directions to try

        Returns:
            Tuple (edge_point, distance):
            - edge_point: Coordinates of nearest edge point found (x, y), None if not found
            - distance: Actual Euclidean distance from start point to edge point, None if not found
        """
        # Calculate the angle of the primary direction
        primary_angle = np.arctan2(primary_direction[1], primary_direction[0])

        # Generate search angles
        angle_range_rad = np.deg2rad(angle_range)
        angles = np.linspace(primary_angle - angle_range_rad,
                            primary_angle + angle_range_rad,
                            num_directions)

        best_edge_point = None
        best_distance = float('inf')

        # Search in each angle direction
        for angle in angles:
            direction = (np.cos(angle), np.sin(angle))
            edge_point, _ = self.search_edge_along_direction(
                start_point, direction, max_distance
            )

            if edge_point is not None:
                # Calculate actual Euclidean distance
                distance = np.sqrt((edge_point[0] - start_point[0])**2 +
                                 (edge_point[1] - start_point[1])**2)

                if distance < best_distance:
                    best_distance = distance
                    best_edge_point = edge_point

        if best_edge_point is not None:
            return best_edge_point, best_distance
        else:
            return None, None

    def find_edge_points_in_region(self,
                                     region_center: Tuple[int, int],
                                     region_radius: int) -> List[Tuple[int, int]]:
        """Find all edge points within a specified region

        Args:
            region_center: Center point coordinates of the region (x, y)
            region_radius: Region radius (pixels)

        Returns:
            List of coordinates of all edge points within the region
        """
        cx, cy = region_center
        edge_points = []

        # Determine search range
        x_start = max(0, cx - region_radius)
        x_end = min(self.width, cx + region_radius + 1)
        y_start = max(0, cy - region_radius)
        y_end = min(self.height, cy + region_radius + 1)

        # Iterate through all pixels in the region
        for x in range(x_start, x_end):
            for y in range(y_start, y_end):
                # Check if within circular region
                distance = np.sqrt((x - cx)**2 + (y - cy)**2)
                if distance <= region_radius and self.is_valid_edge_point(x, y):
                    edge_points.append((x, y))

        return edge_points


def create_edge_detector(image: np.ndarray,
                        white_threshold: int = 230,
                        **kwargs) -> EdgeDetector:
    """Factory function to create an EdgeDetector instance

    This is a convenience function for quickly creating an EdgeDetector instance.

    Args:
        image: Input image
        white_threshold: White threshold
        **kwargs: Other parameters to pass to EdgeDetector

    Returns:
        EdgeDetector instance
    """
    return EdgeDetector(image, white_threshold, **kwargs)
