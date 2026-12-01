"""
Contour detection module for A4 paper corner detection.

This module provides configurable edge and contour detection for finding
A4 paper corners in images, which is essential for perspective transformation.
"""

import cv2
import numpy as np
from typing import Optional, Tuple

from .image_preprocessing import apply_gaussian_blur


class A4ContourDetector:
    """
    Detects A4 paper corners using edge detection and contour finding.
    
    This class provides a configurable pipeline for detecting rectangular
    contours (like A4 paper) in images using Canny edge detection and
    contour approximation.
    
    All parameters can be tuned to adapt to different lighting conditions
    and image qualities.
    """
    
    def __init__(
        self,
        canny_low: int = 50,
        canny_high: int = 150,
        blur_kernel: Tuple[int, int] = (11, 11),
        morph_kernel_size: int = 3,
        morph_iterations: int = 3,
        min_area_ratio: float = 0.3,
        contour_approximation_factor: float = 0.08,
        top_n_contours: int = 5
    ):
        """
        Initialize A4 contour detector with configurable parameters.
        
        Args:
            canny_low: Lower threshold for Canny edge detection
            canny_high: Upper threshold for Canny edge detection
            blur_kernel: Kernel size for Gaussian blur (must be odd numbers)
            morph_kernel_size: Size of morphological operations kernel
            morph_iterations: Number of dilation/erosion iterations
            min_area_ratio: Minimum contour area as ratio of image area (0.0-1.0)
            contour_approximation_factor: Contour approximation accuracy (0.01-0.15)
                                         Lower = more accurate, Higher = simpler shape
                                         Default 0.08 balances accuracy with robustness to edge irregularities
            top_n_contours: Number of largest contours to consider
        """
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.blur_kernel = blur_kernel
        self.morph_kernel_size = morph_kernel_size
        self.morph_iterations = morph_iterations
        self.min_area_ratio = min_area_ratio
        self.contour_approximation_factor = contour_approximation_factor
        self.top_n_contours = top_n_contours
    
    def detect_edges(self, image: np.ndarray) -> np.ndarray:
        """
        Apply edge detection pipeline.
        
        Pipeline:
        1. Gaussian blur (noise reduction)
        2. Canny edge detection
        3. Morphological operations (close gaps, remove noise)
        
        Args:
            image: Input image (can be grayscale or color)
            
        Returns:
            Binary edge image
        """
        # Step 1: Apply Gaussian blur for noise reduction
        blurred = apply_gaussian_blur(image, self.blur_kernel)
        
        # Step 2: Apply Canny edge detection
        edged = cv2.Canny(blurred, self.canny_low, self.canny_high)
        
        # Step 3: Morphological operations to close gaps and remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.morph_kernel_size, self.morph_kernel_size))
        
        # Dilate to close gaps in edges
        edged = cv2.dilate(edged, kernel, iterations=self.morph_iterations)
        
        # Erode to remove noise
        edged = cv2.erode(edged, kernel, iterations=self.morph_iterations)
        
        return edged
    
    def find_paper_contour(self, edged_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Find the largest rectangular contour (A4 paper).
        
        Args:
            edged_image: Binary edge image from detect_edges()
            
        Returns:
            Contour with 4 corners, or None if not found
        """
        # Find all contours
        contours, _ = cv2.findContours(edged_image.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Sort by area (largest first) and keep top N
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:self.top_n_contours]
        
        # Calculate minimum area threshold
        height, width = edged_image.shape[:2]
        min_area = height * width * self.min_area_ratio
        
        # Find first rectangular contour that meets criteria
        for contour in contours:
            # Approximate contour to polygon
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, self.contour_approximation_factor * peri, True)
            
            # Check if it's a quadrilateral and meets area threshold
            if len(approx) == 4:
                area = cv2.contourArea(approx)
                if area > min_area:
                    return approx
        
        return None
    
    def detect_corners(
        self,
        image: np.ndarray
    ) -> Tuple[Optional[np.ndarray], str]:
        """
        Detect A4 paper corners in image.
        
        This is the main method that combines edge detection and contour finding.
        
        Args:
            image: Input image (should be the LaMa inpainted version for best results)
            
        Returns:
            Tuple of (corners, status_message)
            - corners: numpy array of shape (4, 2) with corner coordinates, or None
            - status_message: Success or error message
        """
        # Step 1: Detect edges
        edged = self.detect_edges(image)
        
        # Step 2: Find paper contour
        contour = self.find_paper_contour(edged)
        
        # Step 3: Validate and return
        if contour is None:
            return None, "Could not find A4 paper in the image, please follow the instructions to retake the image, such as put hand in the center, close to the camera frame."
        
        if contour.shape != (4, 1, 2):
            return None, "Detected contour does not have four points, please remove the possible obstacles from the A4 paper."
        
        # Reshape to (4, 2) format
        corners = contour.reshape(4, 2)
        
        return corners, "Success"
    
    def visualize_contour(
        self,
        image: np.ndarray,
        contour: np.ndarray,
        output_path: str,
        color: Tuple[int, int, int] = (0, 255, 0),
        line_thickness: Optional[int] = None,
        corner_radius: Optional[int] = None
    ) -> None:
        """
        Draw detected contour on image and save.
        
        Args:
            image: Input image
            contour: Contour to draw (4 corners)
            output_path: Path to save visualization
            color: Line color in BGR format
            line_thickness: Line thickness for drawing contour edges (auto-calculated if None)
            corner_radius: Radius of corner circles (auto-calculated if None)
        """
        # Create copy to avoid modifying original
        vis_image = image.copy()
        
        # Get image dimensions for proportional sizing
        h, w = vis_image.shape[:2]
        
        # Calculate proportional line thickness and corner radius based on image resolution
        # Uses shorter edge to ensure consistent appearance across different aspect ratios
        if line_thickness is None:
            line_thickness = max(3, int(0.005 * min(w, h)))  # 0.5% of shorter edge
        if corner_radius is None:
            corner_radius = max(5, int(0.008 * min(w, h)))   # 0.8% of shorter edge
        
        # Reshape contour to expected format: (4, 2) for corners
        if contour.shape == (4, 1, 2):
            corners = contour.reshape(4, 2)
        else:
            corners = contour
        
        # Draw quadrilateral edges using polylines
        pts = corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis_image, [pts], isClosed=True, color=color, thickness=line_thickness)
        
        # Draw corner circles
        for corner in corners:
            cx, cy = int(corner[0]), int(corner[1])
            cv2.circle(vis_image, (cx, cy), corner_radius, color, -1)
            cv2.circle(vis_image, (cx, cy), corner_radius + 2, (255, 255, 255), 2)
        
        # Save
        cv2.imwrite(output_path, vis_image)
