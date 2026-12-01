"""
Configuration management for hand keypoints prediction system.

This module centralizes all configuration constants, magic numbers, and default paths
that were previously scattered across multiple files.
"""

import os
from typing import List


class ProcessingConfig:
    """Central configuration class for all processing parameters."""

    # ===================================================================
    # PATH CONFIGURATIONS
    # ===================================================================
    DEFAULT_TEMP_PATH = "./intermediate_files"

    # ===================================================================
    # DEBUG CONTROL FLAGS
    # ===================================================================
    # Enable/disable DEBUG print statements for each module
    # Set to True to see detailed processing information, False for cleaner logs
    DEBUG_PERSPECTIVE_TRANSFORMATION = False  # Controls hand_perspective_transformation.py
    DEBUG_KEYPOINTS_PREDICTION = False        # Controls predict_hand_keypoints.py
    DEBUG_BACKGROUND_REMOVAL = False          # Controls remove_hand_background.py
    DEBUG_UTILS = False                       # Controls utils module (sam_utils.py, model_utils.py)

    # ===================================================================
    # IMAGE PROCESSING PARAMETERS
    # ===================================================================

    # FFT filtering
    FFT_CUTOFF_RADIUS = 300

    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    CLAHE_CLIP_LIMIT = 2.0
    CLAHE_TILE_GRID_SIZE = (8, 8)
    CLAHE_GAUSSIAN_BLUR_SIZE = (3, 3)

    # ===================================================================
    # MASK EXPANSION PARAMETERS
    # ===================================================================

    # Default expansion for general use
    MASK_EXPANSION_DEFAULT = 2

    # Expansion for A4 paper detection
    MASK_EXPANSION_A4 = 3

    # Expansion for LaMa inpainting
    MASK_EXPANSION_LAMA = 15

    # ===================================================================
    # MEDIAPIPE PARAMETERS
    # ===================================================================

    # Confidence thresholds for MediaPipe detection
    MEDIAPIPE_CONFIDENCE_WITH_PREPROCESSING = [0.3, 0.2, 0.1]
    MEDIAPIPE_CONFIDENCE_WITHOUT_PREPROCESSING = [0.5, 0.3]

    # MediaPipe hand detection settings
    MEDIAPIPE_STATIC_IMAGE_MODE = True
    MEDIAPIPE_MAX_NUM_HANDS = 1
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE = 0.5
    MEDIAPIPE_MODEL_COMPLEXITY = 1

    # Custom wrist offset for better hand segmentation
    MEDIAPIPE_WRIST_OFFSET_RATIO = 0.0725

    # ===================================================================
    # PAPER DETECTION METHOD CONFIGURATION
    # ===================================================================
    
    # Paper detection method selection
    # Options:
    #   - "adaptive": AdaptiveMediaPipePaperDetector (default, recommended)
    #                 Uses MediaPipe hand detection + intelligent SAM prompting
    #                 with finger gap analysis and edge point generation
    #   - "naive":    NaiveSAMPaperDetector (legacy method)
    #                 Simple SAM-based detection with fixed 5-point strategy
    PAPER_DETECTION_METHOD = "adaptive_v2"
    
    # ===================================================================
    # ADAPTIVE MEDIAPIPE PAPER DETECTION PARAMETERS
    # ===================================================================
    
    # Box inset ratio: box moves inward by (width/ratio, height/ratio)
    # Smaller ratio = more conservative (smaller box)
    ADAPTIVE_BOX_INSET_RATIO = 50  # 1/50 of image dimension
    
    # Edge points inset ratio: edge points are (dimension/ratio) inward from box
    # Smaller ratio = more conservative (points closer to box edge)
    ADAPTIVE_EDGE_INSET_RATIO = 100  # 1/100 of image dimension
    
    # Number of negative points per edge (top, bottom, left, right)
    ADAPTIVE_POINTS_PER_EDGE = 5
    
    # ===================================================================
    # ADAPTIVE V2 MEDIAPIPE PAPER DETECTION PARAMETERS
    # ===================================================================
    
    # Four-corner strategy: Generate 4 positive prompts at paper corners
    # based on middle finger tip and wrist positions
    # 
    # NEW: All offsets are calculated relative to MIDDLE FINGER LENGTH
    # (distance between middle finger root [9] and tip [12]) for true hand-size adaptation
    
    # TOP CORNERS: Offset from middle finger tip
    # Vertical offset: upward from middle finger tip by (finger_length/ratio)
    ADAPTIVE_V2_TOP_VERTICAL_OFFSET_RATIO = 7  # 1/6 of middle finger length
    
    # Horizontal offset: left/right from middle finger tip by (finger_length/ratio)
    ADAPTIVE_V2_TOP_HORIZONTAL_OFFSET_RATIO = 1.5  # 1/3 of middle finger length
    
    # BOTTOM CORNERS: Offset from wrist
    # Vertical offset: downward from wrist by (finger_length/ratio)
    ADAPTIVE_V2_BOTTOM_VERTICAL_OFFSET_RATIO = 10  # 1/10 of middle finger length
    
    # Horizontal offset: left/right from wrist by (finger_length/ratio)
    ADAPTIVE_V2_BOTTOM_HORIZONTAL_OFFSET_RATIO = 1.5  # 1/3 of middle finger length
    
    # ===================================================================
    # SAM (Segment Anything Model) PARAMETERS
    # ===================================================================

    # Corner points for negative samples (as fraction of image dimensions)
    SAM_CORNER_NEGATIVE_SAMPLES = [
        (1/5, 1/5),      # Top-left
        (1/5, 4/5),      # Bottom-left
        (4/5, 1/5),      # Top-right
        (4/5, 4/5),      # Bottom-right
    ]

    # Center point offset for fallback when MediaPipe fails
    SAM_CENTER_POINT_Y_OFFSET = 1.01

    # ===================================================================
    # FINGER GAP CALCULATION PARAMETERS
    # ===================================================================

    # Finger gap segments for inside gaps
    FINGER_GAPS_INSIDE = [
        {'name': 'Index-Middle', 'segment1': (6, 10), 'segment2': (5, 9)},
        {'name': 'Middle-Ring', 'segment1': (10, 14), 'segment2': (9, 13)},
        {'name': 'Ring-Pinky', 'segment1': (14, 18), 'segment2': (13, 17)},
        {'name': 'Thumb-Index', 'segment1': (3, 6), 'segment2': (5, 2)}
    ]

    # Ratios for inside gap negative samples
    FINGER_GAP_RATIOS_INSIDE = [0.0, 0.3, 0.4, 0.5, 0.55]

    # Finger gap segments for outside gaps
    FINGER_GAPS_OUTSIDE = [
        {'name': 'Index-Middle', 'segment1': (6, 10), 'segment2': (8, 12)},
        {'name': 'Middle-Ring', 'segment1': (10, 14), 'segment2': (12, 16)},
        {'name': 'Ring-Pinky', 'segment1': (14, 18), 'segment2': (16, 20)},
        {'name': 'Thumb-Index', 'segment1': (3, 6), 'segment2': (4, 8)}
    ]

    # Ratios for outside gap negative samples
    FINGER_GAP_RATIOS_OUTSIDE = [0.9]

    # ===================================================================
    # A4 PAPER DETECTION PARAMETERS
    # ===================================================================

    # A4 aspect ratio (297mm / 210mm ≈ 1.414, adjusted for actual detection)
    A4_ASPECT_RATIO = 1.294117

    # Gaussian blur for A4 contour detection
    A4_GAUSSIAN_BLUR_SIZE = (11, 11)
    A4_GAUSSIAN_BLUR_SIGMA = 0

    # Canny edge detection
    A4_CANNY_LOWER_THRESHOLD = 50
    A4_CANNY_UPPER_THRESHOLD = 150
    A4_CANNY_SIGMA = 0.33

    # Morphological operations
    A4_MORPH_KERNEL_SIZE = (3, 3)
    A4_MORPH_DILATE_ITERATIONS = 3
    A4_MORPH_ERODE_ITERATIONS = 3

    # Contour filtering
    A4_MIN_AREA_RATIO = 0.5  # Minimum area as fraction of image size
    A4_MAX_CONTOURS_TO_CHECK = 5
    A4_APPROX_POLY_EPSILON = 0.05
    A4_REQUIRED_CORNERS = 4

    # ===================================================================
    # IMAGE ROTATION PARAMETERS
    # ===================================================================

    # Edge filling for rotated images
    ROTATION_EDGE_RATE = 0.001

    # ===================================================================
    # LAMA INPAINTING PARAMETERS
    # ===================================================================

    LAMA_LDM_STEPS = 150
    LAMA_HD_STRATEGY = "crop"
    LAMA_HD_STRATEGY_CROP_MARGIN = 256
    LAMA_HD_STRATEGY_CROP_TRIGGER_SIZE = 512
    LAMA_HD_STRATEGY_RESIZE_LIMIT = 512

    # Inpainting binarization threshold
    LAMA_BINARIZATION_THRESHOLD = 150

    # ===================================================================
    # COLOR VALUES
    # ===================================================================

    COLOR_BLACK_BGR = [0, 0, 0]
    COLOR_WHITE_BGR = [255, 255, 255]
    COLOR_BLACK_BGRA = [0, 0, 0, 255]
    COLOR_WHITE_BGRA = [255, 255, 255, 255]

    # ===================================================================
    # MEDIAPIPE HAND LANDMARKS
    # ===================================================================

    # Standard 21 landmarks indices
    MEDIAPIPE_LANDMARK_INDICES = [
        0,               # Wrist
        1, 2, 3, 4,     # Thumb
        5, 6, 7, 8,     # Index finger
        9, 10, 11, 12,  # Middle finger
        13, 14, 15, 16, # Ring finger
        17, 18, 19, 20  # Pinky finger
    ]

    MEDIAPIPE_EXPECTED_KEYPOINTS = 21

    # ===================================================================
    # EDGE DETECTION PARAMETERS
    # ===================================================================

    # White pixel threshold for edge detection
    WHITE_THRESHOLD = 230

    # White threshold for MediaPipe fusion (can be different)
    MP_WHITE_THRESHOLD = 250

    # Edge search distance as ratio of image width
    EDGE_SEARCH_DISTANCE_RATIO = 0.03

    # Maximum search distance for MediaPipe fusion
    MP_MAX_SEARCH_DISTANCE = 100

    # Edge detection criteria
    EDGE_MIN_NON_WHITE_NEIGHBORS = 3
    EDGE_MIN_WHITE_NEIGHBORS = 1

    # ===================================================================
    # A4 PAPER RATIO CONSTRAINTS
    # ===================================================================

    # A4 paper aspect ratio constraints for auto-correction
    A4_MIN_RATIO = 1.23
    A4_MAX_RATIO = 1.295

    # ===================================================================
    # MASK EXPANSION SIZES
    # ===================================================================

    # Hand mask expansion for background removal
    MASK_EXPANSION_HAND = 2

    # ===================================================================
    # VISUALIZATION COLORS (BGR format)
    # ===================================================================

    VIS_COLORS = {
        'gray': (128, 128, 128),
        'red': (0, 0, 255),
        'orange': (0, 165, 255),
        'cyan': (255, 255, 0),
        'yellow': (0, 255, 255),
        'Oblue': (255, 0, 0),
        'blue': (255, 200, 0),
        'purple': (255, 0, 255),
        'green': (0, 255, 0),
        'black': (0, 0, 0),
        'white': (255, 255, 255),
    }

    # ===================================================================
    # MEDIAPIPE YOLO FUSION PARAMETERS
    # ===================================================================

    # Maximum rotation angle for fusion adjustments (degrees)
    MP_MAX_ROTATION_ANGLE = 25.0

    # ===================================================================
    # KEYPOINT PAIR CONFIGURATION
    # ===================================================================

    # Keypoint pairs for edge detection and white pixel adjustment
    # Format: (point1_name, point2_name, pair_description)
    KEYPOINT_PAIRS = {
        # Finger knuckle pairs (for edge width calculation)
        'finger_knuckles': [
            ('L2', 'L3', 'Little finger 1st knuckle'),
            ('L4', 'L5', 'Little finger 2nd knuckle'),
            ('L6', 'L7', 'Little finger 3rd knuckle'),
            ('R2', 'R3', 'Ring finger 1st knuckle'),
            ('R4', 'R5', 'Ring finger 2nd knuckle'),
            ('R6', 'R7', 'Ring finger 3rd knuckle'),
            ('M2', 'M3', 'Middle finger 1st knuckle'),
            ('M4', 'M5', 'Middle finger 2nd knuckle'),
            ('M6', 'M7', 'Middle finger 3rd knuckle'),
            ('I2', 'I3', 'Index finger 1st knuckle'),
            ('I4', 'I5', 'Index finger 2nd knuckle'),
            ('I6', 'I7', 'Index finger 3rd knuckle'),
            ('T2', 'T3', 'Thumb 1st knuckle'),
            ('T4', 'T5', 'Thumb 2nd knuckle'),
        ],
        # Palm and wrist width pairs
        'palm_wrist': [
            ('P1', 'P2', 'Palm width'),
            ('W1', 'W2', 'Wrist width'),
        ],
        # Fingertip to midpoint pairs (for edge length calculation)
        'fingertip_lengths': [
            ('L1', 'MFKL', 'Little finger 1st knuckle length'),
            ('R1', 'MFKR', 'Ring finger 1st knuckle length'),
            ('M1', 'MFKM', 'Middle finger 1st knuckle length'),
            ('I1', 'MFKI', 'Index finger 1st knuckle length'),
            ('T1', 'MFKT', 'Thumb finger 1st knuckle length'),
        ],
    }

    @classmethod
    def get_all_keypoint_pairs(cls):
        """
        Get all keypoint pairs flattened into a single list.

        Returns:
            List of (point1, point2, description) tuples
        """
        all_pairs = []
        for pairs in cls.KEYPOINT_PAIRS.values():
            all_pairs.extend(pairs)
        return all_pairs

    @classmethod
    def generate_pair_data_dict(cls):
        """
        Generate the pair_data dictionary for update_keypoints_with_white_pixels.

        Returns:
            Dict mapping (p1_name, p2_name) to description
        """
        pair_data = {}
        for p1, p2, desc in cls.get_all_keypoint_pairs():
            pair_data[(p1, p2)] = desc
        return pair_data

    # ===================================================================
    # KEYPOINT ADJUSTMENT MODES
    # ===================================================================

    # Keypoints to skip (not adjust) for different adjustment modes
    # These keypoints will be kept as-is without edge pixel adjustment
    KEYPOINT_ADJUSTMENT_MODES = {
        'all': [
            # Skip all midpoints and special points
            'T5', 'T6', 'MoW',
            'MFKL', 'MFKR', 'MFKM', 'MFKI', 'MFKT',  # First knuckle midpoints
            'MSKL', 'MSKR', 'MSKM', 'MSKI',           # Second knuckle midpoints
            'MTKL', 'MTKR', 'MTKM', 'MTKI',           # Third knuckle midpoints
        ],
        'part': [
            # Skip midpoints + RO points + some finger points
            'T5', 'T6', 'MoW',
            'RO1', 'RO2', 'RO3',
            'MFKL', 'MFKR', 'MFKM', 'MFKI', 'MFKT',
            'MSKL', 'MSKR', 'MSKM', 'MSKI',
            'MTKL', 'MTKR', 'MTKM', 'MTKI',
            'L6', 'R6', 'R7', 'M6', 'M7', 'I7',
        ],
        'limit': [
            # Skip midpoints + RO points + extensive finger points
            'T5', 'T6', 'MoW', 'T4',
            'RO1', 'RO2', 'RO3',
            'MFKL', 'MFKR', 'MFKM', 'MFKI', 'MFKT',
            'MSKL', 'MSKR', 'MSKM', 'MSKI',
            'MTKL', 'MTKR', 'MTKM', 'MTKI',
            'L6', 'L5', 'L4', 'L3', 'L2',
            'R6', 'R7', 'R5', 'R4', 'R3', 'R2',
            'M6', 'M7', 'M5', 'M4', 'M3', 'M2',
            'I7', 'I6', 'I5', 'I4', 'I3', 'I2',
        ],
        'part_wo_tips': [
            # Skip midpoints + RO points + fingertips
            'T5', 'T6', 'MoW',
            'RO1', 'RO2', 'RO3',
            'T1', 'I1', 'M1', 'R1', 'L1',  # Fingertips
            'MFKL', 'MFKR', 'MFKM', 'MFKI', 'MFKT',
            'MSKL', 'MSKR', 'MSKM', 'MSKI',
            'MTKL', 'MTKR', 'MTKM', 'MTKI',
        ],
    }

    @classmethod
    def get_skip_keypoints(cls, mode='all'):
        """
        Get the list of keypoints to skip for a given adjustment mode.

        Args:
            mode: Adjustment mode ('all', 'part', 'limit', 'part_wo_tips')

        Returns:
            List of keypoint names to skip (not adjust)
        """
        return cls.KEYPOINT_ADJUSTMENT_MODES.get(mode, cls.KEYPOINT_ADJUSTMENT_MODES['all'])

    # ===================================================================
    # MediaPipe and YOLO Fusion Configuration
    # ===================================================================

    # MediaPipe finger midline definitions (start point, end point)
    MEDIAPIPE_FINGER_LINES = {
        'thumb': (3, 4),      # Thumb: IP joint to fingertip
        'index': (5, 8),      # Index: MCP joint to fingertip
        'middle': (9, 12),    # Middle: MCP joint to fingertip
        'ring': (13, 16),     # Ring: MCP joint to fingertip
        'little': (17, 20)    # Little: MCP joint to fingertip
    }

    # MediaPipe finger root points (used for forming new midlines)
    MEDIAPIPE_FINGER_ROOTS = {
        'thumb': 3,
        'index': 5,
        'middle': 9,
        'ring': 13,
        'little': 17
    }

    # MediaPipe finger width segment definitions (used to determine perpendicular direction)
    # These point pairs are near the middle of fingers, their connection represents finger width direction
    MEDIAPIPE_FINGER_WIDTH_SEGMENTS = {
        'thumb': (3, 4),      # Thumb: 3rd and 4th keypoints
        'index': (7, 8),      # Index: 7th and 8th keypoints
        'middle': (11, 12),   # Middle: 11th and 12th keypoints
        'ring': (15, 16),     # Ring: 15th and 16th keypoints
        'little': (19, 20)    # Little: 19th and 20th keypoints
    }

    # Finger boundary line definitions (used to limit edge point search range)
    # Each boundary line is formed by two joint midpoints: MCP midpoint + PIP midpoint
    FINGER_BOUNDARY_POINT_PAIRS = {
        'index_middle': [(5, 9), (6, 10)],      # MCP midpoint + PIP midpoint
        'middle_ring': [(9, 13), (10, 14)],     # MCP midpoint + PIP midpoint
        'ring_little': [(13, 17), (14, 18)]     # MCP midpoint + PIP midpoint
    }

    # Boundary lines corresponding to each finger (used for edge search constraints)
    FINGER_BOUNDARY_CONSTRAINTS = {
        'thumb': [],                                      # Thumb: no boundary constraints
        'index': ['index_middle'],                        # Index: right boundary (with middle finger)
        'middle': ['index_middle', 'middle_ring'],        # Middle: both left and right boundaries
        'ring': ['middle_ring', 'ring_little'],           # Ring: both left and right boundaries
        'little': ['ring_little']                         # Little: left boundary (with ring finger)
    }

    # Keypoint to boundary line mapping (used for boundary constraints during edge search)
    KEYPOINT_BOUNDARY_MAP = {
        # Little finger L points: right boundary with ring finger
        'L2': ['ring_little'], 'L3': ['ring_little'],
        'L4': ['ring_little'], 'L5': ['ring_little'],
        'L6': ['ring_little'], 'L7': ['ring_little'],

        # Ring finger R points: both left and right boundaries
        'R2': ['middle_ring', 'ring_little'], 'R3': ['middle_ring', 'ring_little'],
        'R4': ['middle_ring', 'ring_little'], 'R5': ['middle_ring', 'ring_little'],
        'R6': ['middle_ring', 'ring_little'], 'R7': ['middle_ring', 'ring_little'],

        # Middle finger M points: both left and right boundaries
        'M2': ['index_middle', 'middle_ring'], 'M3': ['index_middle', 'middle_ring'],
        'M4': ['index_middle', 'middle_ring'], 'M5': ['index_middle', 'middle_ring'],
        'M6': ['index_middle', 'middle_ring'], 'M7': ['index_middle', 'middle_ring'],

        # Index finger I points: right boundary with middle finger
        'I2': ['index_middle'], 'I3': ['index_middle'],
        'I4': ['index_middle'], 'I5': ['index_middle'],
        'I6': ['index_middle'], 'I7': ['index_middle'],

        # Thumb and other points: no boundary constraints
    }

    # Keypoint to finger root reference point mapping (used to determine direction during boundary checks)
    KEYPOINT_TO_FINGER_ROOT = {
        # Little finger: use corresponding joint root points
        'L2': 'MFKL', 'L3': 'MFKL', 'L4': 'MSKL', 'L5': 'MSKL', 'L6': 'MTKL', 'L7': 'MTKL',
        # Ring finger
        'R2': 'MFKR', 'R3': 'MFKR', 'R4': 'MSKR', 'R5': 'MSKR', 'R6': 'MTKR', 'R7': 'MTKR',
        # Middle finger
        'M2': 'MFKM', 'M3': 'MFKM', 'M4': 'MSKM', 'M5': 'MSKM', 'M6': 'MTKM', 'M7': 'MTKM',
        # Index finger
        'I2': 'MFKI', 'I3': 'MFKI', 'I4': 'MSKI', 'I5': 'MSKI', 'I6': 'MTKI', 'I7': 'MTKI',
    }

    # YOLO finger midline definitions (start point, end point) - using calculated midpoints
    YOLO_FINGER_LINES = {
        'thumb': ('T6', 'T1'),
        'index': ('MTKI', 'I1'),
        'middle': ('MTKM', 'M1'),
        'ring': ('MTKR', 'R1'),
        'little': ('MTKL', 'L1')
    }

    # YOLO all keypoints for each finger
    YOLO_FINGER_GROUPS = {
        # Thumb chain mirrors the other fingers: T2-T5 ride the same
        # rotation-scaling as T1 (T6 is the transform center and stays fixed)
        'thumb': ['T1', 'T2', 'T3', 'T4', 'T5'],
        'index': ['I1', 'I2', 'I3', 'I4', 'I5', 'I6', 'I7', 'MFKI', 'MSKI', 'MTKI'],
        'middle': ['M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'MFKM', 'MSKM', 'MTKM'],
        'ring': ['R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'MFKR', 'MSKR', 'MTKR'],
        'little': ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7', 'MFKL', 'MSKL', 'MTKL']
    }

    # YOLO fingertip point definitions
    YOLO_FINGERTIP_POINTS = {
        'thumb': 'T1',
        'index': 'I1',
        'middle': 'M1',
        'ring': 'R1',
        'little': 'L1'
    }

    # YOLO transform center point definitions (used for rotation and scaling, corresponding to YOLO_FINGER_LINES start points)
    YOLO_TRANSFORM_CENTERS = {
        'thumb': 'T6',      # Corresponds to YOLO_FINGER_LINES start point
        'index': 'MTKI',
        'middle': 'MTKM',
        'ring': 'MTKR',
        'little': 'MTKL'
    }

    # ===================================================================
    # MEASUREMENT DEFINITIONS (Configuration-driven distance calculation)
    # ===================================================================

    # Measurement definition format: (name, key1, key2, point_label, edge_type, finger_part)
    # - name: Measurement name (used as dict key)
    # - key1, key2: Keypoint names to measure between
    # - point_label: Label for point-to-point measurement (e.g., 'T2_to_T3')
    # - edge_type: 'black' (width), 'blue' (length), or 'yellow' (root-to-wrist)
    # - finger_part: Finger part name for grouping (marks start of new section, empty '' otherwise)
    MEASUREMENT_DEFINITIONS = [
        # Thumb measurements (5 total)
        ('thumb_finger_first_knuckle_width', 'T2', 'T3', 'T2_to_T3', 'black', 'Thumb'),
        ('thumb_finger_second_knuckle_width', 'T4', 'T5', 'T4_to_T5', 'black', ''),
        ('thumb_finger_first_knuckle_length', 'T1', 'MFKT', 'T1_to_MFKT', 'blue', ''),
        ('thumb_finger_second_knuckle_length', 'MFKT', 'T6', 'MFKT_to_T6', 'blue', ''),
        ('thumb_finger_length', 'T1', 'T6', 'T1_to_T6', 'yellow', ''),

        # Index finger measurements (7 total)
        ('index_finger_first_knuckle_width', 'I2', 'I3', 'I2_to_I3', 'black', 'Index Finger'),
        ('index_finger_second_knuckle_width', 'I4', 'I5', 'I4_to_I5', 'black', ''),
        ('index_finger_third_knuckle_width', 'I6', 'I7', 'I6_to_I7', 'black', ''),
        ('index_finger_first_knuckle_length', 'I1', 'MFKI', 'I1_to_MFKI', 'blue', ''),
        ('index_finger_second_knuckle_length', 'MFKI', 'MSKI', 'MFKI_to_MSKI', 'blue', ''),
        ('index_finger_third_knuckle_length', 'MSKI', 'MTKI', 'MSKI_to_MTKI', 'blue', ''),
        ('index_finger_length', 'I1', 'MTKI', 'I1_to_MTKI', 'yellow', ''),

        # Middle finger measurements (7 total)
        ('middle_finger_first_knuckle_width', 'M2', 'M3', 'M2_to_M3', 'black', 'Middle Finger'),
        ('middle_finger_second_knuckle_width', 'M4', 'M5', 'M4_to_M5', 'black', ''),
        ('middle_finger_third_knuckle_width', 'M6', 'M7', 'M6_to_M7', 'black', ''),
        ('middle_finger_first_knuckle_length', 'M1', 'MFKM', 'M1_to_MFKM', 'blue', ''),
        ('middle_finger_second_knuckle_length', 'MFKM', 'MSKM', 'MFKM_to_MSKM', 'blue', ''),
        ('middle_finger_third_knuckle_length', 'MSKM', 'MTKM', 'MSKM_to_MTKM', 'blue', ''),
        ('middle_finger_length', 'M1', 'MTKM', 'M1_to_MTKM', 'yellow', ''),

        # Ring finger measurements (7 total)
        ('ring_finger_first_knuckle_width', 'R2', 'R3', 'R2_to_R3', 'black', 'Ring Finger'),
        ('ring_finger_second_knuckle_width', 'R4', 'R5', 'R4_to_R5', 'black', ''),
        ('ring_finger_third_knuckle_width', 'R6', 'R7', 'R6_to_R7', 'black', ''),
        ('ring_finger_first_knuckle_length', 'R1', 'MFKR', 'R1_to_MFKR', 'blue', ''),
        ('ring_finger_second_knuckle_length', 'MFKR', 'MSKR', 'MFKR_to_MSKR', 'blue', ''),
        ('ring_finger_third_knuckle_length', 'MSKR', 'MTKR', 'MSKR_to_MTKR', 'blue', ''),
        ('ring_finger_length', 'R1', 'MTKR', 'R1_to_MTKR', 'yellow', ''),

        # Little finger measurements (7 total)
        ('little_finger_first_knuckle_width', 'L2', 'L3', 'L2_to_L3', 'black', 'Little Finger'),
        ('little_finger_second_knuckle_width', 'L4', 'L5', 'L4_to_L5', 'black', ''),
        ('little_finger_third_knuckle_width', 'L6', 'L7', 'L6_to_L7', 'black', ''),
        ('little_finger_first_knuckle_length', 'L1', 'MFKL', 'L1_to_MFKL', 'blue', ''),
        ('little_finger_second_knuckle_length', 'MFKL', 'MSKL', 'MFKL_to_MSKL', 'blue', ''),
        ('little_finger_third_knuckle_length', 'MSKL', 'MTKL', 'MSKL_to_MTKL', 'blue', ''),
        ('little_finger_length', 'L1', 'MTKL', 'L1_to_MTKL', 'yellow', ''),

        # Palm and wrist measurements (11 total)
        ('hand_width', 'P1', 'P2', 'P1_to_P2', 'black', 'Palm'),
        ('wrist_width', 'W1', 'W2', 'W1_to_W2', 'black', ''),
        ('thumb_finger_root_to_wrist_length', 'T6', 'MoW', 'T6_to_MoW', 'yellow', ''),
        ('root_between_thumb_and_index_to_wrist_length', 'T5', 'MoW', 'T5_to_MoW', 'yellow', ''),
        ('index_finger_root_to_wrist_length', 'MTKI', 'MoW', 'MTKI_to_MoW', 'yellow', ''),
        ('root_between_middle_and_index_to_wrist_length', 'RO1', 'MoW', 'RO1_to_MoW', 'yellow', ''),
        ('middle_finger_root_to_wrist_length', 'MTKM', 'MoW', 'MTKM_to_MoW', 'yellow', ''),
        ('root_between_middle_and_ring_to_wrist_length', 'RO2', 'MoW', 'RO2_to_MoW', 'yellow', ''),
        ('ring_finger_root_to_wrist_length', 'MTKR', 'MoW', 'MTKR_to_MoW', 'yellow', ''),
        ('root_between_little_and_ring_to_wrist_length', 'RO3', 'MoW', 'RO3_to_MoW', 'yellow', ''),
        ('little_finger_root_to_wrist_length', 'MTKL', 'MoW', 'MTKL_to_MoW', 'yellow', ''),
    ]


class PathManager:
    """
    Unified path generation manager for hand keypoints processing.

    This class centralizes all file path generation logic that was previously
    scattered across multiple functions, making it easier to manage and modify
    file naming conventions.

    Example usage:
        path_mgr = PathManager("input_image.jpg", "/tmp/processed")
        sam_hand_path = path_mgr.sam_hand_path()
        output_path = path_mgr.output_path()
    """

    def __init__(self, image_path: str, temp_dir: str = None):
        """
        Initialize PathManager with an input image path.

        Args:
            image_path: Path to the input image
            temp_dir: Temporary directory for output files.
                     If None, uses ProcessingConfig.DEFAULT_TEMP_PATH
        """
        self.image_path = image_path
        self.filename = os.path.basename(image_path).split('.')[0]
        self.temp_dir = temp_dir or ProcessingConfig.DEFAULT_TEMP_PATH

    def get_path(self, suffix: str, extension: str = "jpg") -> str:
        """
        Generate a path with a specific suffix.

        Args:
            suffix: Descriptive suffix for the file (e.g., "SAM_Hand")
            extension: File extension (default: "jpg")

        Returns:
            Full path to the file
        """
        return f"{self.temp_dir}/{self.filename}_{suffix}.{extension}"

    # ===================================================================
    # PERSPECTIVE TRANSFORMATION RELATED PATHS
    # ===================================================================

    def sam_a4_path(self) -> str:
        """Path for SAM paper mask detection result."""
        return self.get_path("SAM_Paper_Mask")

    def sam_hand_path(self) -> str:
        """Path for SAM hand mask (expanded version)."""
        return self.get_path("SAM_Hand_Mask_Expanded")

    def sam_hand_mask_path(self) -> str:
        """Path for SAM hand mask (inverted for LaMa inpainting)."""
        return self.get_path("SAM_Hand_Mask_Inverted")

    def sam_hand_original_path(self) -> str:
        """Path for SAM hand mask (original, not expanded)."""
        return self.get_path("SAM_Hand_Mask_Original")

    def perspective_mask_path(self) -> str:
        """Path for hand mask after perspective transformation."""
        return self.get_path("hand_mask_after_PT")

    def lama_inpaint_path(self) -> str:
        """Path for paper mask after LaMa inpainting."""
        return self.get_path("paper_mask_LaMa_Inpaint")

    def perspective_output_path(self) -> str:
        """Path for final perspective transformation output."""
        return self.get_path("Perspective_Transformation_Output")

    def contour_path(self) -> str:
        """Path for contour detection visualization."""
        return self.get_path("Contour")

    def resize_path(self) -> str:
        """Path for resized image."""
        return self.get_path("Resize")

    # ===================================================================
    # BACKGROUND REMOVAL RELATED PATHS
    # ===================================================================

    def output_path(self) -> str:
        """Path for general output (e.g., background removed)."""
        return self.get_path("Output")

    def kerneled_hand_path(self) -> str:
        """Path for kerneled hand image (deprecated)."""
        return self.get_path("SAM_Hand_kerneled")

    # ===================================================================
    # KEYPOINT PREDICTION RELATED PATHS
    # ===================================================================

    def keypoints_output_path(self) -> str:
        """Path for keypoints visualization output."""
        return self.get_path("keypoints_output_image")

    def edges_output_path(self) -> str:
        """Path for edge detection visualization output."""
        return self.get_path("edges_output_image")

    # ===================================================================
    # CONVENIENCE METHODS FOR BATCH PATH GENERATION
    # ===================================================================

    def get_all_perspective_paths(self) -> List[str]:
        """
        Get all paths used in perspective transformation pipeline.

        Returns:
            List of paths in the order they are typically used
        """
        return [
            self.image_path,
            self.sam_a4_path(),
            self.sam_hand_path(),
            self.sam_hand_mask_path(),
            self.sam_hand_original_path(),
            self.perspective_mask_path(),
            self.lama_inpaint_path(),
            self.contour_path(),
            self.resize_path(),
            self.perspective_output_path()
        ]

    def get_all_background_removal_paths(self) -> List[str]:
        """
        Get all paths used in background removal pipeline.

        Returns:
            List of paths in the order they are typically used
        """
        return [
            self.image_path,
            self.sam_hand_path(),
            self.kerneled_hand_path(),
            self.output_path()
        ]

    def get_all_keypoint_paths(self) -> List[str]:
        """
        Get all paths used in keypoint prediction pipeline.

        Returns:
            List of paths in the order they are typically used
        """
        return [
            self.image_path,
            self.keypoints_output_path(),
            self.edges_output_path()
        ]


# Create a singleton instance
config = ProcessingConfig()


# ===================================================================
# DEBUG HELPER FUNCTIONS
# ===================================================================

def debug_print_perspective(message: str, **kwargs):
    """Print DEBUG message for hand_perspective_transformation module if enabled."""
    if ProcessingConfig.DEBUG_PERSPECTIVE_TRANSFORMATION:
        print(message, **kwargs)


def debug_print_keypoints(message: str, **kwargs):
    """Print DEBUG message for predict_hand_keypoints module if enabled."""
    if ProcessingConfig.DEBUG_KEYPOINTS_PREDICTION:
        print(message, **kwargs)


def debug_print_background(message: str, **kwargs):
    """Print DEBUG message for remove_hand_background module if enabled."""
    if ProcessingConfig.DEBUG_BACKGROUND_REMOVAL:
        print(message, **kwargs)
