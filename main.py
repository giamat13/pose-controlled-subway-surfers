import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import urllib.request
import os
import time
from pynput.keyboard import Key, Controller

keyboard = Controller()

# Maps gesture name → arrow key
GESTURE_KEY = {
    "JUMP":   Key.up,
    "CROUCH": Key.down,
    "LEFT":   Key.left,
    "RIGHT":  Key.right,
}

def press_arrow(gesture: str):
    """Press and immediately release the matching arrow key."""
    key = GESTURE_KEY.get(gesture)
    if key:
        keyboard.press(key)
        keyboard.release(key)

# ── Colors ─────────────────────────────────────────────────────────────────
LANDMARK_COLOR   = (0, 255, 120)
CONNECTION_COLOR = (255, 200, 0)
BBOX_COLOR       = (0, 180, 255)
TEXT_COLOR       = (255, 255, 255)

MODEL_PATH = "pose_landmarker_full.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"

POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(15,21),
    (12,14),(14,16),(16,18),(16,20),(16,22),(11,23),(12,24),
    (23,24),(23,25),(24,26),(25,27),(26,28),(27,29),(28,30),
    (29,31),(30,32),(27,31),(28,32),
]

# ── Gesture detection state ─────────────────────────────────────────────────
class GestureDetector:
    def __init__(self, history_len=5):
        self.hip_y_history      = []
        self.shoulder_y_history = []
        self.history_len        = history_len

        # Calibration baseline (set after first N frames)
        self.baseline_hip_y      = None
        self.baseline_shoulder_y = None
        self.calibration_frames  = 12
        self.frame_count         = 0

        # Current gesture label and display timer
        self.gesture          = None
        self.gesture_time     = 0.0
        self.display_duration = 0.6

        # Cooldown: prevent firing the same key repeatedly while pose is held
        self.last_fired      = None
        self.last_fired_time = 0.0
        self.cooldown        = 0.35

        # FIX 1: suppress CROUCH for this many seconds after a JUMP fires
        self.last_jump_time         = 0.0
        self.post_jump_crouch_delay = 0.75      # seconds to ignore crouch after jump

        # FIX 2: lean hysteresis — must return to neutral before re-firing
        self.lean_state = None                  # None | "LEFT" | "RIGHT"

    def update(self, landmarks):
        """Feed new landmarks and return (display_gesture, should_fire).
        display_gesture: gesture label to show on screen (or None)
        should_fire:     True if a keypress should be sent right now
        """
        left_shoulder  = landmarks[11]
        right_shoulder = landmarks[12]
        left_hip       = landmarks[23]
        right_hip      = landmarks[24]

        now = time.time()

        # Not enough visibility — just keep showing current gesture
        if min(left_shoulder.visibility, right_shoulder.visibility,
               left_hip.visibility, right_hip.visibility) < 0.4:
            display = self.gesture if now - self.gesture_time < self.display_duration else None
            return display, False

        hip_y      = (left_hip.y      + right_hip.y)      / 2
        shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
        hip_x      = (left_hip.x      + right_hip.x)      / 2
        shoulder_x = (left_shoulder.x + right_shoulder.x) / 2

        self.hip_y_history.append(hip_y)
        self.shoulder_y_history.append(shoulder_y)
        if len(self.hip_y_history) > self.history_len:
            self.hip_y_history.pop(0)
            self.shoulder_y_history.pop(0)

        self.frame_count += 1

        # Calibrate baseline from first N frames
        if self.frame_count == self.calibration_frames:
            self.baseline_hip_y      = sum(self.hip_y_history) / len(self.hip_y_history)
            self.baseline_shoulder_y = sum(self.shoulder_y_history) / len(self.shoulder_y_history)

        if self.baseline_hip_y is None:
            return None, False  # still calibrating

        # Slowly drift baseline toward current position
        drift_rate = 0.02
        self.baseline_hip_y      += (hip_y      - self.baseline_hip_y)      * drift_rate
        self.baseline_shoulder_y += (shoulder_y - self.baseline_shoulder_y) * drift_rate

        detected = self._classify(hip_y, shoulder_y, hip_x, shoulder_x, now)

        should_fire = False
        if detected:
            self.gesture      = detected
            self.gesture_time = now
            if detected != self.last_fired or (now - self.last_fired_time) > self.cooldown:
                should_fire          = True
                self.last_fired      = detected
                self.last_fired_time = now
                # FIX 1: record the time a jump was actually fired
                if detected == "JUMP":
                    self.last_jump_time = now

        display = self.gesture if now - self.gesture_time < self.display_duration else None
        if display is None:
            self.gesture = None
        return display, should_fire

    def _classify(self, hip_y, shoulder_y, hip_x, shoulder_x, now):
        # --- JUMP ---
        jump_thresh = 0.13
        if (self.baseline_hip_y - hip_y) > jump_thresh:
            self.lean_state = None          # reset lean while airborne
            return "JUMP"

        # --- CROUCH ---
        # FIX 1: ignore crouch during the descent/landing window after a jump
        crouch_thresh = 0.07
        if (hip_y - self.baseline_hip_y) > crouch_thresh:
            if (now - self.last_jump_time) > self.post_jump_crouch_delay:
                self.lean_state = None
                return "CROUCH"
            return None                     # still in post-jump window — skip

        # --- LEAN RIGHT / LEFT ---
        # FIX 2: hysteresis — emit a direction only when transitioning INTO it;
        #         clear lean_state when the body returns to neutral.
        lean_thresh = 0.025
        dx = shoulder_x - hip_x
        if dx > lean_thresh:
            if self.lean_state != "RIGHT":  # just entered right-lean zone
                self.lean_state = "RIGHT"
                return "RIGHT"
            return None                     # already leaning right — don't repeat
        elif dx < -lean_thresh:
            if self.lean_state != "LEFT":   # just entered left-lean zone
                self.lean_state = "LEFT"
                return "LEFT"
            return None                     # already leaning left — don't repeat
        else:
            self.lean_state = None          # back in neutral — ready to fire again
            return None


def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading body detection model (~28MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded successfully.")


def draw_skeleton(frame, landmarks, h, w):
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in POSE_CONNECTIONS:
        if landmarks[a].visibility > 0.3 and landmarks[b].visibility > 0.3:
            cv2.line(frame, points[a], points[b], CONNECTION_COLOR, 2)
    for i, (px, py) in enumerate(points):
        if landmarks[i].visibility > 0.3:
            cv2.circle(frame, (px, py), 4, LANDMARK_COLOR, -1)
            cv2.circle(frame, (px, py), 5, (0, 0, 0), 1)


def draw_bbox(frame, landmarks, h, w):
    xs = [int(lm.x * w) for lm in landmarks if lm.visibility > 0.3]
    ys = [int(lm.y * h) for lm in landmarks if lm.visibility > 0.3]
    if not xs:
        return None
    x1, x2 = max(0, min(xs)-15), min(w, max(xs)+15)
    y1, y2 = max(0, min(ys)-15), min(h, max(ys)+15)
    cv2.rectangle(frame, (x1, y1), (x2, y2), BBOX_COLOR, 2)
    c = 20
    for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx, cy), (cx+dx*c, cy), BBOX_COLOR, 3)
        cv2.line(frame, (cx, cy), (cx, cy+dy*c), BBOX_COLOR, 3)
    return (x1, y1, x2, y2)


# ── Arrow drawing helpers ───────────────────────────────────────────────────
def draw_arrow_up(frame, cx, cy, size=40, color=(0,255,200), thickness=4):
    pts = [
        (cx,            cy - size),
        (cx - size//2,  cy),
        (cx - size//4,  cy),
        (cx - size//4,  cy + size),
        (cx + size//4,  cy + size),
        (cx + size//4,  cy),
        (cx + size//2,  cy),
    ]
    cv2.fillPoly(frame, [__pts_to_np(pts)], color)


def draw_arrow_down(frame, cx, cy, size=40, color=(0,200,255), thickness=4):
    pts = [
        (cx,            cy + size),
        (cx - size//2,  cy),
        (cx - size//4,  cy),
        (cx - size//4,  cy - size),
        (cx + size//4,  cy - size),
        (cx + size//4,  cy),
        (cx + size//2,  cy),
    ]
    cv2.fillPoly(frame, [__pts_to_np(pts)], color)


def draw_arrow_left(frame, cx, cy, size=40, color=(255,180,0), thickness=4):
    pts = [
        (cx - size,     cy),
        (cx,            cy - size//2),
        (cx,            cy - size//4),
        (cx + size,     cy - size//4),
        (cx + size,     cy + size//4),
        (cx,            cy + size//4),
        (cx,            cy + size//2),
    ]
    cv2.fillPoly(frame, [__pts_to_np(pts)], color)


def draw_arrow_right(frame, cx, cy, size=40, color=(255,80,180), thickness=4):
    pts = [
        (cx + size,     cy),
        (cx,            cy - size//2),
        (cx,            cy - size//4),
        (cx - size,     cy - size//4),
        (cx - size,     cy + size//4),
        (cx,            cy + size//4),
        (cx,            cy + size//2),
    ]
    cv2.fillPoly(frame, [__pts_to_np(pts)], color)


def __pts_to_np(pts):
    import numpy as np
    return np.array(pts, dtype=np.int32)


GESTURE_CONFIG = {
    "JUMP":   ("JUMP",   draw_arrow_up,    (0, 255, 200)),
    "CROUCH": ("CROUCH", draw_arrow_down,  (0, 200, 255)),
    "LEFT":   ("LEFT",   draw_arrow_left,  (255, 180, 0)),
    "RIGHT":  ("RIGHT",  draw_arrow_right, (255, 80, 180)),
}


def draw_gesture_overlay(frame, gesture, h, w):
    if gesture not in GESTURE_CONFIG:
        return
    label, arrow_fn, color = GESTURE_CONFIG[gesture]

    overlay = frame.copy()
    banner_h = 90
    cy = h // 2
    cv2.rectangle(overlay, (0, cy - banner_h//2), (w, cy + banner_h//2), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    arrow_fn(frame, 80, cy, size=35, color=color)

    font       = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 2.2
    thickness  = 4
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
    tx = (w - tw) // 2
    ty = cy + th // 2
    cv2.putText(frame, label, (tx+3, ty+3), font, font_scale, (0,0,0), thickness+2)
    cv2.putText(frame, label, (tx, ty),     font, font_scale, color,   thickness)

    arrow_fn(frame, w - 80, cy, size=35, color=color)


def draw_hud(frame, fps, bbox, num_visible, gesture):
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (230, 115), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    status = "BODY DETECTED" if bbox else "SEARCHING..."
    color  = (0, 255, 100) if bbox else (0, 130, 255)
    cv2.putText(frame, status,                     (14, 32),  cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    cv2.putText(frame, f"FPS: {fps:.1f}",          (14, 57),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_COLOR, 1)
    cv2.putText(frame, f"Points: {num_visible}/33", (14, 80),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_COLOR, 1)
    g_text = gesture if gesture else "none"
    cv2.putText(frame, f"Gesture: {g_text}",       (14, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_COLOR, 1)
    cv2.putText(frame, "Q - quit",                 (14, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150,150,150), 1)


def main():
    download_model()

    print("Step 1: Loading BaseOptions...")
    base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    print("Step 2: Configuring PoseLandmarkerOptions...")
    opts = vision.PoseLandmarkerOptions(
        base_options=base_opts,
        output_segmentation_masks=False,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        num_poses=1,
    )
    print("Step 3: Searching for camera...")
    cap = None
    for i in range(4):
        print(f"  Trying camera {i}...")
        c = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if c.isOpened():
            ret, _ = c.read()
            if ret:
                print(f"  Camera {i} found!")
                cap = c
                break
            c.release()
    if cap is None:
        print("No active camera found.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("Step 4: Creating PoseLandmarker (this may take a few seconds)...")
    print("Camera running - press Q to quit")

    prev_time = time.time()
    detector  = GestureDetector(history_len=5)

    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        print("Step 5: Model loaded! Starting camera capture...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result    = landmarker.detect(mp_image)

            bbox        = None
            num_visible = 0
            gesture     = None

            if result.pose_landmarks:
                lms = result.pose_landmarks[0]
                num_visible = sum(1 for lm in lms if lm.visibility > 0.3)
                draw_skeleton(frame, lms, h, w)
                bbox    = draw_bbox(frame, lms, h, w)
                gesture, should_fire = detector.update(lms)
                if should_fire:
                    press_arrow(gesture)

            curr_time = time.time()
            fps       = 1.0 / (curr_time - prev_time + 1e-9)
            prev_time = curr_time

            if gesture:
                draw_gesture_overlay(frame, gesture, h, w)

            draw_hud(frame, fps, bbox, num_visible, gesture)
            cv2.imshow("Body Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Exiting.")


if __name__ == "__main__":
    main()
