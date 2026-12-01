"""
Paper detection module for perspective transformation.

This module provides different strategies for detecting paper/background
in hand images, primarily using SAM (Segment Anything Model).

Available detectors:
- NaiveSAMPaperDetector: Simple SAM-based detection with fixed points
- AdaptiveMediaPipePaperDetector: Advanced detection using MediaPipe hand keypoints
"""

import os
import numpy as np
import cv2
from abc import ABC, abstractmethod
from typing import Optional, Tuple

from ..config import ProcessingConfig
from ..sam_utils import get_best_score_mask, create_mask_image_cv2
from ..mediapipe_utils import (
    get_hand_keypoints_from_mediapipe,
    calculate_finger_gap_intersection_points
)


class PaperDetector(ABC):
    """Abstract base class for paper detection strategies."""
    
    @abstractmethod
    def detect(self, image: np.ndarray, predictor, save_path: Optional[str] = None) -> np.ndarray:
        """
        Detect paper region in the image.
        
        Args:
            image: Input image (BGR format)
            predictor: SAM predictor object
            save_path: Optional path to save mask visualization
            
        Returns:
            Paper mask as numpy array
        """
        pass


class NaiveSAMPaperDetector(PaperDetector):
    """
    Naive SAM-based paper detection using simple fixed-point strategy.
    
    This is the legacy/baseline detector that uses SAM with simple fixed points:
    - 1 negative point at image center (to exclude hand)
    - 4 positive points at image corners (to include paper)
    
    Note: This method is simpler but less robust than AdaptiveMediaPipePaperDetector.
    """
    
    def __init__(
        self,
        input_points_strategy: str = "five_point",
        expansion_size: int = 3
    ):
        """
        Initialize SAM paper detector.
        
        Args:
            input_points_strategy: Strategy for selecting input points
                - "five_point": Center (negative) + 4 corners (positive)
                - "center_only": Only center point (negative)
            expansion_size: Pixels to expand the mask (for cleaner edges)
        """
        self.input_points_strategy = input_points_strategy
        self.expansion_size = expansion_size
    
    def _get_input_points_five_point(self, height: int, width: int):
        """
        Generate five-point strategy for SAM input.
        
        Returns:
            (input_points, input_labels)
        """
        input_point = np.array([
            [width/2, height/2],      # Center (negative - this is the hand)
            [width/5, height/5],      # Top-left corner (positive - paper)
            [width/5, 4*height/5],    # Bottom-left corner (positive - paper)
            [4*width/5, height/5],    # Top-right corner (positive - paper)
            [4*width/5, 4*height/5]   # Bottom-right corner (positive - paper)
        ])
        input_label = np.array([0, 1, 1, 1, 1])  # 0=negative (hand), 1=positive (paper)
        
        return input_point, input_label
    
    def _get_input_points_center_only(self, height: int, width: int):
        """
        Generate center-only strategy for SAM input.
        
        Returns:
            (input_points, input_labels)
        """
        input_point = np.array([[width/2, height/2]])
        input_label = np.array([0])  # Negative point (hand)
        
        return input_point, input_label
    
    def _visualize_prompts(
        self,
        image: np.ndarray,
        input_points: np.ndarray,
        input_labels: np.ndarray,
        input_box: np.ndarray,
        output_path: str
    ):
        """
        Visualize point prompts for naive SAM paper detection.
        
        Args:
            image: Original image (BGR format)
            input_points: Point coordinates array
            input_labels: Point labels (0=negative, 1=positive)
            input_box: Bounding box [x_min, y_min, x_max, y_max]
            output_path: Save path for visualization
        """
        vis_image = image.copy()
        height, width = image.shape[:2]
        
        # Separate positive and negative points
        positive_points = input_points[input_labels == 1]
        negative_points = input_points[input_labels == 0]
        
        # Draw bounding box (cyan, thin)
        box_x1, box_y1, box_x2, box_y2 = input_box.astype(int)
        cv2.rectangle(vis_image, (box_x1, box_y1), (box_x2, box_y2), 
                      (255, 255, 0), 2)  # Cyan
        
        # Draw negative points (red circles with white outline)
        for point in negative_points:
            x, y = int(point[0]), int(point[1])
            cv2.circle(vis_image, (x, y), 10, (0, 0, 255), -1)  # Red filled
            cv2.circle(vis_image, (x, y), 12, (255, 255, 255), 2)  # White outline
        
        # Draw positive points (green circles with white outline)
        for point in positive_points:
            x, y = int(point[0]), int(point[1])
            cv2.circle(vis_image, (x, y), 10, (0, 255, 0), -1)  # Green filled
            cv2.circle(vis_image, (x, y), 12, (255, 255, 255), 2)  # White outline
        
        # Add legend
        legend_y = 30
        legend_x = 20
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        font_thickness = 2
        
        # Background for legend
        legend_height = 150
        cv2.rectangle(vis_image, (10, 10), (500, legend_height), (0, 0, 0), -1)
        cv2.rectangle(vis_image, (10, 10), (500, legend_height), (255, 255, 255), 2)
        
        # Legend entries
        cv2.circle(vis_image, (legend_x + 10, legend_y), 8, (0, 255, 0), -1)
        cv2.putText(vis_image, f"Positive: Paper corners ({len(positive_points)} pts)", 
                    (legend_x + 30, legend_y + 5), font, font_scale, (255, 255, 255), font_thickness)
        
        legend_y += 30
        cv2.circle(vis_image, (legend_x + 10, legend_y), 8, (0, 0, 255), -1)
        cv2.putText(vis_image, f"Negative: Hand center ({len(negative_points)} pt)", 
                    (legend_x + 30, legend_y + 5), font, font_scale, (255, 255, 255), font_thickness)
        
        legend_y += 30
        cv2.rectangle(vis_image, (legend_x + 5, legend_y - 8), (legend_x + 20, legend_y + 8), (255, 255, 0), 2)
        cv2.putText(vis_image, f"Box: Full image boundary", 
                    (legend_x + 30, legend_y + 5), font, font_scale, (255, 255, 255), font_thickness)
        
        legend_y += 30
        cv2.putText(vis_image, f"Strategy: {self.input_points_strategy}", 
                    (legend_x + 10, legend_y + 5), font, font_scale, (255, 165, 0), font_thickness)
        
        legend_y += 30
        total_points = len(positive_points) + len(negative_points)
        cv2.putText(vis_image, f"Total: {len(positive_points)} pos + {len(negative_points)} neg", 
                    (legend_x + 10, legend_y + 5), font, font_scale, (0, 255, 255), font_thickness)
        
        # Save
        cv2.imwrite(str(output_path), vis_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    def detect(
        self,
        image: np.ndarray,
        predictor,
        save_path: Optional[str] = None,
        skip_set_image: bool = False
    ) -> np.ndarray:
        """
        Detect paper region using SAM.
        
        Args:
            image: Input image (BGR format)
            predictor: SAM predictor object
            save_path: Optional path to save mask visualization
            skip_set_image: Whether to skip set_image (optimization when calling
                          multiple times on same image)
        
        Returns:
            Paper mask image (BGR format, 3-channel)
        """
        # Set image for SAM if needed
        if not skip_set_image:
            # SAM expects RGB format
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            predictor.set_image(image_rgb)
        
        # Get image dimensions
        height, width, _ = image.shape
        
        # Get input points based on strategy
        if self.input_points_strategy == "five_point":
            input_point, input_label = self._get_input_points_five_point(height, width)
        elif self.input_points_strategy == "center_only":
            input_point, input_label = self._get_input_points_center_only(height, width)
        else:
            raise ValueError(f"Unknown input points strategy: {self.input_points_strategy}")
        
        # Optional: Define bounding box (can improve results)
        input_box = np.array([1, 1, width-2, height-2])
        
        # Run SAM prediction
        masks, scores, logits = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=False,
        )
        
        # Get best mask
        mask = get_best_score_mask(masks, scores)
        
        # Create mask image (with optional expansion for cleaner edges)
        mask_image = create_mask_image_cv2(
            mask,
            expand=True,
            expansion_size=self.expansion_size
        )
        
        # Save if path provided
        if save_path:
            cv2.imwrite(save_path, mask_image)
            
            # Create and save visualization of point prompts
            # Generate visualization path: change "_SAM_Paper_Mask.jpg" to "_point_prompts_paper_mask.jpg"
            vis_dir = os.path.dirname(save_path)
            base_name = os.path.basename(save_path)
            # Remove extension and SAM_Paper_Mask suffix
            name_without_ext = os.path.splitext(base_name)[0]
            if name_without_ext.endswith("_SAM_Paper_Mask"):
                image_name = name_without_ext[:-len("_SAM_Paper_Mask")]
            else:
                image_name = name_without_ext
            
            vis_path = os.path.join(vis_dir, f"{image_name}_point_prompts_paper_mask.jpg")
            
            # Create visualization
            self._visualize_prompts(
                image, input_point, input_label, 
                input_box, vis_path
            )
        
        return mask_image


class AdaptiveMediaPipePaperDetector(PaperDetector):
    """
    Advanced paper detection using MediaPipe hand keypoints + intelligent SAM prompting.
    
    This detector significantly improves paper detection accuracy by:
    1. Using MediaPipe to detect hand keypoints (21 landmarks)
    2. Calculating finger gap points where paper is visible (positive prompts)
    3. Generating edge negative points to exclude background
    4. Optionally creating proportional bounding box (resolution-independent)
    5. Guiding SAM with 65+ intelligent points (box prompt disabled by default)
    
    Key advantages over NaiveSAMPaperDetector:
    - Adaptive to hand position and orientation
    - Better handling of hand occlusion
    - Resolution-independent (uses proportional calculations)
    - More robust to lighting and color variations
    - Faster processing time
    - Configurable box prompt (disabled by default to avoid edge artifacts)
    """
    
    def __init__(
        self,
        box_inset_ratio: Optional[int] = None,
        edge_inset_ratio: Optional[int] = None,
        points_per_edge: Optional[int] = None,
        expansion_size: int = 3,
        use_box_prompt: bool = False
    ):
        """
        Initialize adaptive MediaPipe paper detector.
        
        Args:
            box_inset_ratio: Box inset as 1/ratio of image dimension
                           (default: from ProcessingConfig.ADAPTIVE_BOX_INSET_RATIO)
            edge_inset_ratio: Edge points inset as 1/ratio of image dimension
                            (default: from ProcessingConfig.ADAPTIVE_EDGE_INSET_RATIO)
            points_per_edge: Number of negative points per edge
                           (default: from ProcessingConfig.ADAPTIVE_POINTS_PER_EDGE)
            expansion_size: Pixels to expand the mask (for cleaner edges)
            use_box_prompt: Whether to use box prompt for SAM (default: False)
                          If True, box prompt constrains SAM segmentation
        """
        self.box_inset_ratio = box_inset_ratio or ProcessingConfig.ADAPTIVE_BOX_INSET_RATIO
        self.edge_inset_ratio = edge_inset_ratio or ProcessingConfig.ADAPTIVE_EDGE_INSET_RATIO
        self.points_per_edge = points_per_edge or ProcessingConfig.ADAPTIVE_POINTS_PER_EDGE
        self.expansion_size = expansion_size
        self.use_box_prompt = use_box_prompt
    
    def _generate_edge_negative_points(
        self,
        box: np.ndarray,
        edge_inset_x: int,
        edge_inset_y: int
    ) -> np.ndarray:
        """
        Generate negative points near the edges (inward from box).
        
        Args:
            box: [x_min, y_min, x_max, y_max] - the bounding box
            edge_inset_x: pixels inward from box in x direction
            edge_inset_y: pixels inward from box in y direction
        
        Returns:
            numpy array of edge points
        """
        x_min, y_min, x_max, y_max = box
        edge_points = []
        
        # Top edge: y = y_min + edge_inset_y
        y_top = y_min + edge_inset_y
        for i in range(self.points_per_edge):
            x = x_min + (x_max - x_min) * (i + 1) / (self.points_per_edge + 1)
            edge_points.append([x, y_top])
        
        # Bottom edge: y = y_max - edge_inset_y
        y_bottom = y_max - edge_inset_y
        for i in range(self.points_per_edge):
            x = x_min + (x_max - x_min) * (i + 1) / (self.points_per_edge + 1)
            edge_points.append([x, y_bottom])
        
        # Left edge: x = x_min + edge_inset_x
        x_left = x_min + edge_inset_x
        for i in range(self.points_per_edge):
            y = y_min + (y_max - y_min) * (i + 1) / (self.points_per_edge + 1)
            edge_points.append([x_left, y])
        
        # Right edge: x = x_max - edge_inset_x
        x_right = x_max - edge_inset_x
        for i in range(self.points_per_edge):
            y = y_min + (y_max - y_min) * (i + 1) / (self.points_per_edge + 1)
            edge_points.append([x_right, y])
        
        return np.array(edge_points)
    
    def _prepare_prompts(
        self,
        image_width: int,
        image_height: int,
        hand_keypoints: np.ndarray,
        return_visualization_data: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Prepare point and box prompts for SAM using MediaPipe keypoints.
        
        Args:
            image_width: Image width
            image_height: Image height
            hand_keypoints: Hand keypoints from MediaPipe (21 points)
            return_visualization_data: If True, returns finger_gap_points and edge_points for visualization
        
        Returns:
            Tuple of (input_points, input_labels, input_box, finger_gap_points, edge_points)
            If return_visualization_data is False, last two elements are None
        """
        # Calculate proportional insets
        box_inset_x = int(image_width / self.box_inset_ratio)
        box_inset_y = int(image_height / self.box_inset_ratio)
        edge_inset_x = int(image_width / self.edge_inset_ratio)
        edge_inset_y = int(image_height / self.edge_inset_ratio)
        
        # NEGATIVE POINTS: Hand keypoints + edge points
        negative_points_list = []
        
        # 1. Hand keypoints (exclude hand)
        negative_points_list.append(hand_keypoints)
        
        # 2. Define reduced box (proportional)
        reduced_box = np.array([
            box_inset_x,
            box_inset_y,
            image_width - box_inset_x,
            image_height - box_inset_y
        ])
        
        # 3. Generate edge negative points (proportional)
        edge_points = self._generate_edge_negative_points(
            reduced_box,
            edge_inset_x=edge_inset_x,
            edge_inset_y=edge_inset_y
        )
        negative_points_list.append(edge_points)
        
        # Merge all negative points
        negative_points = np.vstack(negative_points_list)
        
        # POSITIVE POINTS: Finger gap points (on paper surface)
        # NOTE: calculate_finger_gap_intersection_points expects exactly 21 keypoints
        # but get_hand_keypoints_from_mediapipe may return 22 (21 standard + 1 offset wrist)
        # Use only the first 21 keypoints for finger gap calculation
        keypoints_for_finger_gaps = hand_keypoints[:21] if len(hand_keypoints) > 21 else hand_keypoints
        finger_gap_points = calculate_finger_gap_intersection_points(
            keypoints_for_finger_gaps, image_width, image_height
        )
        
        if finger_gap_points.size == 0:
            raise ValueError("No finger gap points calculated")
        
        positive_points = finger_gap_points
        
        # Merge all points
        input_points = np.vstack([positive_points, negative_points])
        
        # Create labels
        positive_labels = np.ones(len(positive_points), dtype=np.int32)
        negative_labels = np.zeros(len(negative_points), dtype=np.int32)
        input_labels = np.concatenate([positive_labels, negative_labels])
        
        # BOX PROMPT: Reduced box (proportional)
        input_box = reduced_box
        
        # Return with optional visualization data
        if return_visualization_data:
            return input_points, input_labels, input_box, finger_gap_points, edge_points
        else:
            return input_points, input_labels, input_box, None, None
    
    def _visualize_prompts(
        self,
        image: np.ndarray,
        hand_keypoints: np.ndarray,
        finger_gap_points: np.ndarray,
        edge_points: np.ndarray,
        reduced_box: np.ndarray,
        output_path: str
    ):
        """
        Visualize all point prompts on the image.
        
        Args:
            image: Original image (BGR format)
            hand_keypoints: Hand keypoints (21 or 22 points)
            finger_gap_points: Finger gap points (positive prompts)
            edge_points: Edge negative points
            reduced_box: Bounding box [x_min, y_min, x_max, y_max]
            output_path: Save path for visualization
        """
        vis_image = image.copy()
        height, width = image.shape[:2]
        
        # Use only first 21 keypoints for visualization (in case we have 22)
        display_keypoints = hand_keypoints[:21] if len(hand_keypoints) > 21 else hand_keypoints
        
        # Draw reduced box (yellow, thick) - only if box prompt is enabled
        if self.use_box_prompt:
            box_x1, box_y1, box_x2, box_y2 = reduced_box.astype(int)
            cv2.rectangle(vis_image, (box_x1, box_y1), (box_x2, box_y2), 
                          (0, 255, 255), 3)  # Yellow
        
        # Draw edge negative points (blue circles)
        for point in edge_points:
            x, y = int(point[0]), int(point[1])
            cv2.circle(vis_image, (x, y), 8, (255, 0, 0), -1)  # Blue filled
            cv2.circle(vis_image, (x, y), 10, (255, 255, 255), 2)  # White outline
        
        # Draw hand keypoints (red circles)
        for point in display_keypoints:
            x, y = int(point[0]), int(point[1])
            cv2.circle(vis_image, (x, y), 8, (0, 0, 255), -1)  # Red filled
            cv2.circle(vis_image, (x, y), 10, (255, 255, 255), 2)  # White outline
        
        # Draw finger gap points (green circles)
        for point in finger_gap_points:
            x, y = int(point[0]), int(point[1])
            cv2.circle(vis_image, (x, y), 8, (0, 255, 0), -1)  # Green filled
            cv2.circle(vis_image, (x, y), 10, (255, 255, 255), 2)  # White outline
        
        # Add legend with proportional information
        legend_y = 30
        legend_x = 20
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        font_thickness = 2
        
        # Calculate box insets for display
        box_inset_x = int(width / self.box_inset_ratio)
        box_inset_y = int(height / self.box_inset_ratio)
        edge_inset_x = int(width / self.edge_inset_ratio)
        edge_inset_y = int(height / self.edge_inset_ratio)
        
        # Background for legend (height depends on whether box is used)
        legend_height = 210 if self.use_box_prompt else 150
        cv2.rectangle(vis_image, (10, 10), (550, legend_height), (0, 0, 0), -1)
        cv2.rectangle(vis_image, (10, 10), (550, legend_height), (255, 255, 255), 2)
        
        # Legend entries
        cv2.circle(vis_image, (legend_x + 10, legend_y), 8, (0, 255, 0), -1)
        cv2.putText(vis_image, f"Positive: Finger gaps ({len(finger_gap_points)} pts)", 
                    (legend_x + 30, legend_y + 5), font, font_scale, (255, 255, 255), font_thickness)
        
        legend_y += 30
        cv2.circle(vis_image, (legend_x + 10, legend_y), 8, (0, 0, 255), -1)
        cv2.putText(vis_image, f"Negative: Hand keypoints (21 pts)", 
                    (legend_x + 30, legend_y + 5), font, font_scale, (255, 255, 255), font_thickness)
        
        legend_y += 30
        cv2.circle(vis_image, (legend_x + 10, legend_y), 8, (255, 0, 0), -1)
        cv2.putText(vis_image, f"Negative: Edge points ({len(edge_points)} pts)", 
                    (legend_x + 30, legend_y + 5), font, font_scale, (255, 255, 255), font_thickness)
        
        # Show box information only if box prompt is enabled
        if self.use_box_prompt:
            legend_y += 30
            cv2.rectangle(vis_image, (legend_x + 5, legend_y - 8), (legend_x + 20, legend_y + 8), (0, 255, 255), 3)
            cv2.putText(vis_image, f"Box: 1/{self.box_inset_ratio} inward ({box_inset_x}x{box_inset_y}px)", 
                        (legend_x + 30, legend_y + 5), font, font_scale, (255, 255, 255), font_thickness)
            
            legend_y += 30
            cv2.putText(vis_image, f"Edge inset: 1/{self.edge_inset_ratio} ({edge_inset_x}x{edge_inset_y}px)", 
                        (legend_x + 10, legend_y + 5), font, font_scale, (0, 255, 255), font_thickness)
        else:
            legend_y += 30
            cv2.putText(vis_image, f"Box prompt: DISABLED (points only)", 
                        (legend_x + 10, legend_y + 5), font, font_scale, (255, 165, 0), font_thickness)
        
        legend_y += 30
        total_neg = len(display_keypoints) + len(edge_points)
        cv2.putText(vis_image, f"Total: {len(finger_gap_points)} pos + {total_neg} neg", 
                    (legend_x + 10, legend_y + 5), font, font_scale, (0, 255, 255), font_thickness)
        
        # Save
        cv2.imwrite(str(output_path), vis_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    def detect(
        self,
        image: np.ndarray,
        predictor,
        save_path: Optional[str] = None,
        skip_set_image: bool = False,
        hand_keypoints: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Detect paper region using adaptive MediaPipe+SAM method.
        
        Args:
            image: Input image (BGR format)
            predictor: SAM predictor object
            save_path: Optional path to save mask visualization
            skip_set_image: Whether to skip set_image (optimization when calling
                          multiple times on same image)
            hand_keypoints: Optional pre-computed MediaPipe hand keypoints (for optimization)
                          If provided, skips MediaPipe computation
        
        Returns:
            Paper mask image (BGR format, 3-channel)
        
        Raises:
            RuntimeError: If MediaPipe fails to detect hand
        """
        # Set image for SAM if needed
        if not skip_set_image:
            # SAM expects RGB format
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            predictor.set_image(image_rgb)
        
        # Get image dimensions
        height, width = image.shape[:2]
        
        # Get hand keypoints from MediaPipe (if not already provided)
        if hand_keypoints is None:
            hand_keypoints, mediapipe_success = get_hand_keypoints_from_mediapipe(
                image, width, height,
                enable_preprocessing=True,
                verbose=False
            )
            
            if not mediapipe_success or hand_keypoints is None:
                raise RuntimeError(
                    "AdaptiveMediaPipePaperDetector requires MediaPipe hand detection. "
                    "MediaPipe failed to detect hand. Consider using NaiveSAMPaperDetector "
                    "as fallback or ensure hand is clearly visible in the image."
                )
        
        # Prepare prompts using MediaPipe keypoints
        # Request visualization data if we need to save visualization
        try:
            input_points, input_labels, input_box, finger_gap_points, edge_points = self._prepare_prompts(
                width, height, hand_keypoints,
                return_visualization_data=(save_path is not None)
            )
        except Exception as e:
            raise RuntimeError(f"Failed to prepare SAM prompts: {str(e)}")
        
        # Run SAM prediction with point prompts (and optionally box prompt)
        try:
            # Conditionally include box prompt based on configuration
            predict_kwargs = {
                'point_coords': input_points,
                'point_labels': input_labels,
                'multimask_output': False,
            }
            
            if self.use_box_prompt:
                predict_kwargs['box'] = input_box
            
            masks, scores, _ = predictor.predict(**predict_kwargs)
            
            # Select best mask
            mask = get_best_score_mask(masks, scores)
            
            # Create mask image (with optional expansion for cleaner edges)
            mask_image = create_mask_image_cv2(
                mask,
                expand=True,
                expansion_size=self.expansion_size
            )
            
            # Save if path provided
            if save_path:
                cv2.imwrite(save_path, mask_image)
                
                # Create and save visualization of point prompts
                # Generate visualization path: change "_SAM_Paper_Mask.jpg" to "_point_prompts_paper_mask.jpg"
                vis_dir = os.path.dirname(save_path)
                base_name = os.path.basename(save_path)
                # Remove extension and SAM_Paper_Mask suffix
                name_without_ext = os.path.splitext(base_name)[0]
                if name_without_ext.endswith("_SAM_Paper_Mask"):
                    image_name = name_without_ext[:-len("_SAM_Paper_Mask")]
                else:
                    image_name = name_without_ext
                
                vis_path = os.path.join(vis_dir, f"{image_name}_point_prompts_paper_mask.jpg")
                
                # Create visualization (only if we have the data)
                if finger_gap_points is not None and edge_points is not None:
                    self._visualize_prompts(
                        image, hand_keypoints, finger_gap_points, 
                        edge_points, input_box, vis_path
                    )
            
            return mask_image
            
        except Exception as e:
            raise RuntimeError(f"SAM prediction failed: {str(e)}")


class AdaptiveMediaPipePaperDetectorV2(PaperDetector):
    """
    Simplified paper detection using 4-corner point prompts based on hand landmarks.
    
    This detector uses a minimalist strategy with only 5 carefully chosen points:
    - 1 negative point: middle finger root (to exclude hand)
    - 4 positive points: paper corners estimated from hand position
    
    Four-corner strategy (all offsets based on middle finger length):
    - Top-Left: Middle finger tip + offset left + offset up
    - Top-Right: Middle finger tip + offset right + offset up
    - Bottom-Left: Wrist + offset left + offset down
    - Bottom-Right: Wrist + offset right + offset down
    
    Key features:
    - Hand-size adaptive: All offsets calculated from middle finger length
    - Resolution independent: Same hand gets same relative offsets regardless of image size
    - Much fewer points: 5 total vs 65+ in V1
    - No edge negative points
    - No finger gap calculations
    - Corner-based strategy for better paper coverage
    - Simpler and faster computation
    - Box prompt disabled by default (reduces edge artifacts)
    
    This approach assumes:
    - Hand is placed on paper with fingers pointing roughly upward
    - Paper extends beyond the hand in all directions
    """
    
    def __init__(
        self,
        top_vertical_offset_ratio: Optional[float] = None,
        top_horizontal_offset_ratio: Optional[float] = None,
        bottom_vertical_offset_ratio: Optional[float] = None,
        bottom_horizontal_offset_ratio: Optional[float] = None,
        box_inset_ratio: Optional[int] = None,
        expansion_size: int = 3,
        use_box_prompt: bool = False
    ):
        """
        Initialize adaptive V2 MediaPipe paper detector.
        
        Args:
            top_vertical_offset_ratio: Upward offset from middle finger tip as 1/ratio of middle finger length
                                      (default: from ProcessingConfig.ADAPTIVE_V2_TOP_VERTICAL_OFFSET_RATIO)
            top_horizontal_offset_ratio: Horizontal offset from middle finger tip as 1/ratio of middle finger length
                                        (default: from ProcessingConfig.ADAPTIVE_V2_TOP_HORIZONTAL_OFFSET_RATIO)
            bottom_vertical_offset_ratio: Downward offset from wrist as 1/ratio of middle finger length
                                         (default: from ProcessingConfig.ADAPTIVE_V2_BOTTOM_VERTICAL_OFFSET_RATIO)
            bottom_horizontal_offset_ratio: Horizontal offset from wrist as 1/ratio of middle finger length
                                           (default: from ProcessingConfig.ADAPTIVE_V2_BOTTOM_HORIZONTAL_OFFSET_RATIO)
            box_inset_ratio: Box inset as 1/ratio of image dimension
                           (default: from ProcessingConfig.ADAPTIVE_BOX_INSET_RATIO)
            expansion_size: Pixels to expand the mask (for cleaner edges)
            use_box_prompt: Whether to use box prompt for SAM (default: False)
        """
        self.top_vertical_offset_ratio = top_vertical_offset_ratio or ProcessingConfig.ADAPTIVE_V2_TOP_VERTICAL_OFFSET_RATIO
        self.top_horizontal_offset_ratio = top_horizontal_offset_ratio or ProcessingConfig.ADAPTIVE_V2_TOP_HORIZONTAL_OFFSET_RATIO
        self.bottom_vertical_offset_ratio = bottom_vertical_offset_ratio or ProcessingConfig.ADAPTIVE_V2_BOTTOM_VERTICAL_OFFSET_RATIO
        self.bottom_horizontal_offset_ratio = bottom_horizontal_offset_ratio or ProcessingConfig.ADAPTIVE_V2_BOTTOM_HORIZONTAL_OFFSET_RATIO
        self.box_inset_ratio = box_inset_ratio or ProcessingConfig.ADAPTIVE_BOX_INSET_RATIO
        self.expansion_size = expansion_size
        self.use_box_prompt = use_box_prompt
    
    def _prepare_prompts(
        self,
        image_width: int,
        image_height: int,
        hand_keypoints: np.ndarray,
        return_visualization_data: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Prepare 4-corner point prompts and box prompt for SAM using MediaPipe keypoints.
        
        Args:
            image_width: Image width
            image_height: Image height
            hand_keypoints: Hand keypoints from MediaPipe (21 points)
            return_visualization_data: If True, returns positive_points and negative_points separately
        
        Returns:
            Tuple of (input_points, input_labels, input_box, positive_points, negative_points, finger_length)
            If return_visualization_data is False, points are None and finger_length is still returned
        """
        # MediaPipe landmark indices:
        # 0: Wrist
        # 5: Index finger MCP (base)
        # 9: Middle finger root (MCP joint)
        # 12: Middle finger tip
        # 17: Pinky finger MCP (base)
        
        # NEGATIVE POINTS (1 point): Middle finger root to exclude hand
        middle_root_point = hand_keypoints[9]  # Landmark 9
        negative_points = np.array([middle_root_point])
        
        # Get key reference points
        middle_root = hand_keypoints[9]  # Landmark 9
        middle_tip = hand_keypoints[12]  # Landmark 12
        wrist_point = hand_keypoints[0]  # Landmark 0
        
        # Calculate middle finger length (base reference for all offsets)
        middle_finger_length = np.linalg.norm(middle_tip - middle_root)
        
        # POSITIVE POINTS (4 corners): Paper regions to include
        positive_points_list = []
        
        # Calculate offsets based on middle finger length (hand-size adaptive)
        top_vertical_offset = middle_finger_length / self.top_vertical_offset_ratio
        top_horizontal_offset = middle_finger_length / self.top_horizontal_offset_ratio
        bottom_vertical_offset = middle_finger_length / self.bottom_vertical_offset_ratio
        bottom_horizontal_offset = middle_finger_length / self.bottom_horizontal_offset_ratio
        
        # 1. TOP-LEFT corner: Middle finger tip + offset left + offset up
        top_left = middle_tip.copy().astype(float)
        top_left[0] -= top_horizontal_offset  # Move left
        top_left[1] -= top_vertical_offset     # Move up (decrease Y)
        top_left[0] = np.clip(top_left[0], 0, image_width - 1)
        top_left[1] = np.clip(top_left[1], 0, image_height - 1)
        positive_points_list.append(top_left)
        
        # 2. TOP-RIGHT corner: Middle finger tip + offset right + offset up
        top_right = middle_tip.copy().astype(float)
        top_right[0] += top_horizontal_offset  # Move right
        top_right[1] -= top_vertical_offset     # Move up (decrease Y)
        top_right[0] = np.clip(top_right[0], 0, image_width - 1)
        top_right[1] = np.clip(top_right[1], 0, image_height - 1)
        positive_points_list.append(top_right)
        
        # 3. BOTTOM-LEFT corner: Wrist + offset left + offset down
        bottom_left = wrist_point.copy().astype(float)
        bottom_left[0] -= bottom_horizontal_offset  # Move left
        bottom_left[1] += bottom_vertical_offset     # Move down (increase Y)
        bottom_left[0] = np.clip(bottom_left[0], 0, image_width - 1)
        bottom_left[1] = np.clip(bottom_left[1], 0, image_height - 1)
        positive_points_list.append(bottom_left)
        
        # 4. BOTTOM-RIGHT corner: Wrist + offset right + offset down
        bottom_right = wrist_point.copy().astype(float)
        bottom_right[0] += bottom_horizontal_offset  # Move right
        bottom_right[1] += bottom_vertical_offset     # Move down (increase Y)
        bottom_right[0] = np.clip(bottom_right[0], 0, image_width - 1)
        bottom_right[1] = np.clip(bottom_right[1], 0, image_height - 1)
        positive_points_list.append(bottom_right)
        
        positive_points = np.array(positive_points_list)
        
        # Merge all points
        input_points = np.vstack([positive_points, negative_points])
        
        # Create labels
        positive_labels = np.ones(len(positive_points), dtype=np.int32)
        negative_labels = np.zeros(len(negative_points), dtype=np.int32)
        input_labels = np.concatenate([positive_labels, negative_labels])
        
        # BOX PROMPT: Reduced box (proportional)
        box_inset_x = int(image_width / self.box_inset_ratio)
        box_inset_y = int(image_height / self.box_inset_ratio)
        
        input_box = np.array([
            box_inset_x,
            box_inset_y,
            image_width - box_inset_x,
            image_height - box_inset_y
        ])
        
        # Return with optional visualization data
        if return_visualization_data:
            return input_points, input_labels, input_box, positive_points, negative_points, middle_finger_length
        else:
            return input_points, input_labels, input_box, None, None, middle_finger_length
    
    def _visualize_prompts(
        self,
        image: np.ndarray,
        positive_points: np.ndarray,
        negative_points: np.ndarray,
        reduced_box: np.ndarray,
        output_path: str,
        middle_finger_length: Optional[float] = None
    ):
        """
        Visualize all point prompts on the image.
        
        Args:
            image: Original image (BGR format)
            positive_points: Positive prompt points (4 corner points)
            negative_points: Negative prompt points (1 hand keypoint)
            reduced_box: Bounding box [x_min, y_min, x_max, y_max]
            output_path: Save path for visualization
        """
        vis_image = image.copy()
        height, width = image.shape[:2]
        
        # Draw reduced box (yellow, thick) - only if box prompt is enabled
        if self.use_box_prompt:
            box_x1, box_y1, box_x2, box_y2 = reduced_box.astype(int)
            cv2.rectangle(vis_image, (box_x1, box_y1), (box_x2, box_y2), 
                          (0, 255, 255), 3)  # Yellow
        
        # Draw lines connecting the 4 corner points (cyan, thin)
        if len(positive_points) == 4:
            pts = positive_points.astype(np.int32)
            # Draw quadrilateral connecting the 4 corners
            cv2.line(vis_image, tuple(pts[0]), tuple(pts[1]), (255, 255, 0), 2)  # Top-left to top-right
            cv2.line(vis_image, tuple(pts[1]), tuple(pts[3]), (255, 255, 0), 2)  # Top-right to bottom-right
            cv2.line(vis_image, tuple(pts[3]), tuple(pts[2]), (255, 255, 0), 2)  # Bottom-right to bottom-left
            cv2.line(vis_image, tuple(pts[2]), tuple(pts[0]), (255, 255, 0), 2)  # Bottom-left to top-left
        
        # Draw negative points (red circles) - hand keypoints
        for point in negative_points:
            x, y = int(point[0]), int(point[1])
            cv2.circle(vis_image, (x, y), 10, (0, 0, 255), -1)  # Red filled
            cv2.circle(vis_image, (x, y), 12, (255, 255, 255), 2)  # White outline
        
        # Draw positive points (green circles) - paper corners
        corner_labels = ["TL", "TR", "BL", "BR"]  # Top-Left, Top-Right, Bottom-Left, Bottom-Right
        for idx, point in enumerate(positive_points):
            x, y = int(point[0]), int(point[1])
            cv2.circle(vis_image, (x, y), 10, (0, 255, 0), -1)  # Green filled
            cv2.circle(vis_image, (x, y), 12, (255, 255, 255), 2)  # White outline
            
            # Add corner label
            if idx < len(corner_labels):
                label_offset_x = -25 if idx in [0, 2] else 15  # Left for TL/BL, right for TR/BR
                label_offset_y = -15 if idx in [0, 1] else 25  # Up for TL/TR, down for BL/BR
                cv2.putText(vis_image, corner_labels[idx], 
                           (x + label_offset_x, y + label_offset_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add legend
        legend_y = 30
        legend_x = 20
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        font_thickness = 2
        
        # Calculate parameters for display
        box_inset_x = int(width / self.box_inset_ratio)
        box_inset_y = int(height / self.box_inset_ratio)
        
        # Background for legend
        legend_height = 240 if self.use_box_prompt else 180
        cv2.rectangle(vis_image, (10, 10), (650, legend_height), (0, 0, 0), -1)
        cv2.rectangle(vis_image, (10, 10), (650, legend_height), (255, 255, 255), 2)
        
        # Legend entries
        cv2.circle(vis_image, (legend_x + 10, legend_y), 8, (0, 255, 0), -1)
        cv2.putText(vis_image, f"Positive: 4 Paper corners ({len(positive_points)} pts)", 
                    (legend_x + 30, legend_y + 5), font, font_scale, (255, 255, 255), font_thickness)
        
        legend_y += 30
        if middle_finger_length:
            cv2.putText(vis_image, f"  - Finger length: {middle_finger_length:.1f}px (reference)", 
                        (legend_x + 30, legend_y + 5), font, 0.6, (0, 255, 255), 1)
        
        legend_y += 30
        cv2.putText(vis_image, f"  - Top: ±1/{int(self.top_horizontal_offset_ratio)} finger, 1/{int(self.top_vertical_offset_ratio)} up", 
                    (legend_x + 30, legend_y + 5), font, 0.6, (200, 200, 200), 1)
        
        legend_y += 30
        cv2.putText(vis_image, f"  - Bottom: ±1/{int(self.bottom_horizontal_offset_ratio)} finger, 1/{int(self.bottom_vertical_offset_ratio)} down", 
                    (legend_x + 30, legend_y + 5), font, 0.6, (200, 200, 200), 1)
        
        legend_y += 30
        cv2.circle(vis_image, (legend_x + 10, legend_y), 8, (0, 0, 255), -1)
        cv2.putText(vis_image, f"Negative: Middle finger root ({len(negative_points)} pt)", 
                    (legend_x + 30, legend_y + 5), font, font_scale, (255, 255, 255), font_thickness)
        
        # Show box information only if box prompt is enabled
        if self.use_box_prompt:
            legend_y += 30
            cv2.rectangle(vis_image, (legend_x + 5, legend_y - 8), (legend_x + 20, legend_y + 8), (0, 255, 255), 3)
            cv2.putText(vis_image, f"Box: 1/{self.box_inset_ratio} inward ({box_inset_x}x{box_inset_y}px)", 
                        (legend_x + 30, legend_y + 5), font, font_scale, (255, 255, 255), font_thickness)
        else:
            legend_y += 30
            cv2.putText(vis_image, f"Box prompt: DISABLED (points only)", 
                        (legend_x + 10, legend_y + 5), font, font_scale, (255, 165, 0), font_thickness)
        
        legend_y += 30
        cv2.line(vis_image, (legend_x + 5, legend_y - 5), (legend_x + 20, legend_y - 5), (255, 255, 0), 2)
        cv2.putText(vis_image, f"Cyan lines: Paper corner quadrilateral", 
                    (legend_x + 30, legend_y + 5), font, 0.6, (200, 200, 200), 1)
        
        legend_y += 30
        total_points = len(positive_points) + len(negative_points)
        cv2.putText(vis_image, f"Total: {len(positive_points)} pos + {len(negative_points)} neg = {total_points}", 
                    (legend_x + 10, legend_y + 5), font, font_scale, (0, 255, 255), font_thickness)
        
        legend_y += 30
        cv2.putText(vis_image, f"Method: AdaptiveV2 (4-corner strategy)", 
                    (legend_x + 10, legend_y + 5), font, font_scale, (255, 165, 0), font_thickness)
        
        # Save
        cv2.imwrite(str(output_path), vis_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    def detect(
        self,
        image: np.ndarray,
        predictor,
        save_path: Optional[str] = None,
        skip_set_image: bool = False,
        hand_keypoints: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Detect paper region using adaptive V2 MediaPipe+SAM method.
        
        Args:
            image: Input image (BGR format)
            predictor: SAM predictor object
            save_path: Optional path to save mask visualization
            skip_set_image: Whether to skip set_image (optimization when calling
                          multiple times on same image)
            hand_keypoints: Optional pre-computed MediaPipe hand keypoints (for optimization)
                          If provided, skips MediaPipe computation
        
        Returns:
            Paper mask image (BGR format, 3-channel)
        
        Raises:
            RuntimeError: If MediaPipe fails to detect hand
        """
        # Set image for SAM if needed
        if not skip_set_image:
            # SAM expects RGB format
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            predictor.set_image(image_rgb)
        
        # Get image dimensions
        height, width = image.shape[:2]
        
        # Get hand keypoints from MediaPipe (if not already provided)
        if hand_keypoints is None:
            hand_keypoints, mediapipe_success = get_hand_keypoints_from_mediapipe(
                image, width, height,
                enable_preprocessing=True,
                verbose=False
            )
            
            if not mediapipe_success or hand_keypoints is None:
                raise RuntimeError(
                    "AdaptiveMediaPipePaperDetectorV2 requires MediaPipe hand detection. "
                    "MediaPipe failed to detect hand. Consider using NaiveSAMPaperDetector "
                    "as fallback or ensure hand is clearly visible in the image."
                )
        
        # Prepare prompts using MediaPipe keypoints
        try:
            input_points, input_labels, input_box, positive_points, negative_points, finger_length = self._prepare_prompts(
                width, height, hand_keypoints,
                return_visualization_data=(save_path is not None)
            )
        except Exception as e:
            raise RuntimeError(f"Failed to prepare SAM prompts: {str(e)}")
        
        # Run SAM prediction with point prompts (and optionally box prompt)
        try:
            # Conditionally include box prompt based on configuration
            predict_kwargs = {
                'point_coords': input_points,
                'point_labels': input_labels,
                'multimask_output': False,
            }
            
            if self.use_box_prompt:
                predict_kwargs['box'] = input_box
            
            masks, scores, _ = predictor.predict(**predict_kwargs)
            
            # Select best mask
            mask = get_best_score_mask(masks, scores)
            
            # Create mask image (with optional expansion for cleaner edges)
            mask_image = create_mask_image_cv2(
                mask,
                expand=True,
                expansion_size=self.expansion_size
            )
            
            # Save if path provided
            if save_path:
                cv2.imwrite(save_path, mask_image)
                
                # Create and save visualization of point prompts
                vis_dir = os.path.dirname(save_path)
                base_name = os.path.basename(save_path)
                name_without_ext = os.path.splitext(base_name)[0]
                if name_without_ext.endswith("_SAM_Paper_Mask"):
                    image_name = name_without_ext[:-len("_SAM_Paper_Mask")]
                else:
                    image_name = name_without_ext
                
                vis_path = os.path.join(vis_dir, f"{image_name}_point_prompts_paper_mask.jpg")
                
                # Create visualization (only if we have the data)
                if positive_points is not None and negative_points is not None:
                    self._visualize_prompts(
                        image, positive_points, negative_points,
                        input_box, vis_path, finger_length
                    )
            
            return mask_image
            
        except Exception as e:
            raise RuntimeError(f"SAM prediction failed: {str(e)}")


# Factory function for creating paper detectors
def create_paper_detector(method: Optional[str] = None) -> PaperDetector:
    """
    Factory function to create paper detector based on configuration.
    
    Args:
        method: Detection method name. Options:
               - "adaptive_v2": AdaptiveMediaPipePaperDetectorV2 (minimal prompts, recommended)
               - "adaptive": AdaptiveMediaPipePaperDetector (many prompts, legacy)
               - "naive": NaiveSAMPaperDetector (5-point strategy, legacy)
               - None: Use ProcessingConfig.PAPER_DETECTION_METHOD
    
    Returns:
        Configured PaperDetector instance
    
    Raises:
        ValueError: If method name is not recognized
    
    Example:
        >>> detector = create_paper_detector()  # Uses config default
        >>> detector = create_paper_detector("adaptive_v2")  # Explicit method
    """
    if method is None:
        method = ProcessingConfig.PAPER_DETECTION_METHOD
    
    method = method.lower()
    
    if method == "adaptive_v2":
        return AdaptiveMediaPipePaperDetectorV2()
    elif method == "adaptive":
        return AdaptiveMediaPipePaperDetector()
    elif method == "naive":
        return NaiveSAMPaperDetector()
    else:
        raise ValueError(
            f"Unknown paper detection method: '{method}'. "
            f"Valid options: 'adaptive_v2', 'adaptive', 'naive'"
        )


# Convenience function for backward compatibility
def get_A4_by_SAM(
    image: np.ndarray,
    predictor,
    save_path: str = "SAM_A4.jpg",
    skip_set_image: bool = False
) -> None:
    """
    Legacy function for detecting A4 paper using SAM.
    
    DEPRECATED: Use create_paper_detector() factory function instead for better flexibility.
    
    This function is kept for backward compatibility and uses the configured
    paper detection method from ProcessingConfig.PAPER_DETECTION_METHOD.
    
    Args:
        image: Input image (BGR format)
        predictor: SAM predictor object
        save_path: Path to save mask
        skip_set_image: Whether to skip set_image (optimization)
    """
    detector = create_paper_detector()
    detector.detect(image, predictor, save_path=save_path, skip_set_image=skip_set_image)
