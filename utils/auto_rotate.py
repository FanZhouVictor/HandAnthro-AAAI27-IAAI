"""
Auto-rotation pre-processing using MediaPipe hand landmarks.

Detects whether a hand image is correctly oriented (wrist at bottom,
fingers pointing up). If not, rotates by the nearest 90° increment and
saves the corrected image into the intermediates directory.

The original input file is NEVER modified.

Logic
-----
Landmark 0 (wrist) → Landmark 9 (middle-finger MCP) defines the
hand direction vector.  We compute the angle of that vector from the
"up" direction (negative-y in image coordinates):

    angle = atan2(dx, -dy)          # degrees from vertical "up"

    |angle| < 45°       → already correct, no rotation
    45° – 135°          → hand tilted left  → rotate image 90° CCW
    > 135° or < -135°   → upside-down       → rotate image 180°
    -45° – -135°        → hand tilted right → rotate image 90° CW

If MediaPipe detects no hand the original path is returned unchanged.
"""

import math
from pathlib import Path

import cv2
import mediapipe as mp


def detect_and_rotate_image(
    image_path: Path,
    intermediates_dir: Path,
    timing_collector: dict = None,
) -> tuple:
    """
    Detect hand orientation and rotate if the wrist is not at the bottom.

    Args:
        image_path:        Path to the input JPEG image.
        intermediates_dir: Directory where the rotated image is saved.
                           Created automatically if it does not exist.
        timing_collector:  Optional dict (typically timing_collector['metadata']).
                           Keys written: auto_rotation_applied_deg,
                           auto_rotation_mediapipe_detected,
                           auto_rotation_elapsed_s.

    Returns:
        (path_to_use, rotation_degrees_applied)
        • path_to_use is intermediates_dir/<stem>_rotated.jpg when a
          rotation was applied; otherwise the original image_path.
        • rotation_degrees_applied is 0, 90, 180, or -90.
    """
    import time
    _t0 = time.time()

    image_path = Path(image_path)
    intermediates_dir = Path(intermediates_dir)
    intermediates_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Load image
    # ------------------------------------------------------------------ #
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        print("  [AutoRotate] Could not read image — skipping rotation")
        _record(timing_collector, 0, False, time.time() - _t0)
        return image_path, 0

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # ------------------------------------------------------------------ #
    # MediaPipe Hands — static image, single hand, low confidence threshold
    # ------------------------------------------------------------------ #
    mp_hands = mp.solutions.hands
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.3,
    ) as hands:
        result = hands.process(img_rgb)

    if not result.multi_hand_landmarks:
        print("  [AutoRotate] No hand detected — skipping rotation")
        _record(timing_collector, 0, False, time.time() - _t0)
        return image_path, 0

    landmarks = result.multi_hand_landmarks[0].landmark
    h, w = img_bgr.shape[:2]

    # Wrist = landmark 0, middle-finger MCP = landmark 9
    wrist = landmarks[0]
    mcp   = landmarks[9]
    wx, wy = wrist.x * w, wrist.y * h
    mx, my = mcp.x   * w, mcp.y   * h

    dx = mx - wx
    dy = my - wy  # positive = downward in image space

    # Angle from vertical "up" (-y direction)
    angle_deg = math.degrees(math.atan2(dx, -dy))

    # ------------------------------------------------------------------ #
    # Decide rotation
    # ------------------------------------------------------------------ #
    if -45 < angle_deg <= 45:
        print(f"  [AutoRotate] Angle {angle_deg:.1f}° — orientation correct, no rotation")
        _record(timing_collector, 0, True, time.time() - _t0)
        return image_path, 0

    if 45 < angle_deg <= 135:
        # Fingers point right → rotate image 90° CCW to bring them up
        rotation = -90
        cv2_flag = cv2.ROTATE_90_COUNTERCLOCKWISE
    elif angle_deg > 135 or angle_deg <= -135:
        rotation = 180
        cv2_flag = cv2.ROTATE_180
    else:
        # Fingers point left → rotate image 90° CW
        rotation = 90
        cv2_flag = cv2.ROTATE_90_CLOCKWISE

    # ------------------------------------------------------------------ #
    # Apply rotation and save into intermediates.
    # Keep the ORIGINAL filename so all downstream path construction
    # (SAM masks, LaMa inpaint, etc.) stays consistent with the stem.
    # ------------------------------------------------------------------ #
    rotated = cv2.rotate(img_bgr, cv2_flag)
    rotated_path = intermediates_dir / image_path.name
    cv2.imwrite(str(rotated_path), rotated)

    print(f"  [AutoRotate] Angle {angle_deg:.1f}° → applied {rotation:+d}° rotation"
          f" → intermediates/{rotated_path.name}")
    _record(timing_collector, rotation, True, time.time() - _t0)
    return rotated_path, rotation


# --------------------------------------------------------------------------- #
# Internal helper
# --------------------------------------------------------------------------- #

def _record(tc: dict, rotation: int, detected: bool, elapsed: float) -> None:
    if tc is None:
        return
    tc['auto_rotation_applied_deg']        = rotation
    tc['auto_rotation_mediapipe_detected'] = detected
    tc['auto_rotation_elapsed_s']          = round(elapsed, 4)
