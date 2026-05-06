# rps_cozmo_camera.py
# Keys: 'g' to start a round (Rock… Paper… Scissors… Shoot!), 'q' to quit
# Requires: pip install mediapipe opencv-python pycozmo pillow

import time
import random
import threading
from queue import Queue, Empty
from collections import deque

import numpy as np
import cv2
import mediapipe as mp
import pycozmo
from PIL import Image, ImageDraw

# ---------- Cozmo face helpers (128x32, 1-bit) ----------
WIDTH, HEIGHT = 128, 32

def center_image(img, canvas_size=(WIDTH, HEIGHT), x_offset=0, y_offset=0):
    if img.mode != "1":
        img = img.convert("1")
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    w, h = img.size
    cw, ch = canvas_size
    x = (cw - w) // 2 + x_offset
    y = (ch - h) // 2 + y_offset
    out = Image.new("1", canvas_size, 0)
    out.paste(img, (x, y), mask=img)
    return out

def make_rock():
    img = Image.new("1", (WIDTH, HEIGHT), 0)
    d = ImageDraw.Draw(img)
    d.ellipse((8, 4, 40, 28), fill=1, outline=1)
    d.ellipse((24, 6, 52, 26), fill=1, outline=1)
    d.rectangle((12, 18, 56, 28), fill=1, outline=1)
    return img

def make_paper():
    img = Image.new("1", (WIDTH, HEIGHT), 0)
    d = ImageDraw.Draw(img)
    d.rectangle((10, 4, 70, 28), outline=1, width=2)
    for y in (10, 16, 22, 26):
        d.line((16, y, 64, y), fill=1, width=2)
    d.polygon([(54, 4), (70, 4), (70, 20)], outline=1)
    return img

def make_scissors():
    img = Image.new("1", (WIDTH, HEIGHT), 0)
    d = ImageDraw.Draw(img)
    d.line((10, 6, 60, 26), fill=1, width=3)
    d.line((10, 26, 60, 6), fill=1, width=3)
    d.ellipse((4, 2, 20, 18), outline=1, width=2)
    d.ellipse((4, 14, 20, 30), outline=1, width=2)
    return img

RPS_IMAGES = {
    "rock": center_image(make_rock()),
    "paper": center_image(make_paper()),
    "scissors": center_image(make_scissors()),
}

# ---------- MediaPipe classifier ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def finger_extended_y(landmarks, tip_id, pip_id, image_h):
    tip_y = landmarks[tip_id].y * image_h
    pip_y = landmarks[pip_id].y * image_h
    return tip_y < pip_y  # tip above PIP => extended (image origin top-left)

def classify_rps(landmarks, w, h):
    idx_up = finger_extended_y(landmarks, 8, 6, h)
    mid_up = finger_extended_y(landmarks, 12, 10, h)
    rng_up = finger_extended_y(landmarks, 16, 14, h)
    pnk_up = finger_extended_y(landmarks, 20, 18, h)
    up_count = sum([idx_up, mid_up, rng_up, pnk_up])
    if up_count == 0:
        return "rock"
    if up_count == 4:
        return "paper"
    if idx_up and mid_up and (not rng_up) and (not pnk_up):
        return "scissors"
    return None  # simple, robust RPS rule on a single hand

def overlay_text(img, text, pos, scale=1.6, color=(0, 215, 255), thick=4):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

# ---------- Robot manager (single connection: camera + lift + face + head) ----------
class RobotManager(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.conn = None
        self.cmdq = Queue()
        self.running = True
        self.frame_lock = threading.Lock()
        self.last_rgb = None  # latest RGB frame from Cozmo camera for MediaPipe
        # Lift/head ranges
        self.LIFT_MIN = 32.0
        self.LIFT_MAX = 92.0
        self.LIFT_MID = (self.LIFT_MIN + self.LIFT_MAX) * 0.5
        # Head angle (radians): ~ -0.44 rad down to ~ 0.78 rad up in SDK docs
        self.HEAD_LEVEL = 0.0
        self.HEAD_LOOK_UP = 0.35  # ~20 degrees up

    def on_camera_image(self, cli, image: Image.Image):
        # image is PIL (RGB); convert to NumPy RGB for MediaPipe
        arr = np.array(image)
        with self.frame_lock:
            self.last_rgb = arr

    def run(self):
        with pycozmo.connect() as conn:
            self.conn = conn
            # Camera on (color) and handler
            conn.enable_camera(True, color=True)
            conn.add_handler(pycozmo.event.EvtNewRawCameraImage, self.on_camera_image)
            # Default idle posture: eyes on, lift mid, head level
            conn.enable_procedural_face(True)
            conn.set_lift_height(self.LIFT_MID)
            conn.set_head_angle(self.HEAD_LEVEL, accel=1.0, max_speed=2.0, duration=0.4)

            while self.running:
                try:
                    cmd, args = self.cmdq.get(timeout=0.05)
                except Empty:
                    continue
                if cmd == "eyes":
                    conn.enable_procedural_face(bool(args.get("enable", True)))
                elif cmd == "icon":
                    img = RPS_IMAGES[args["label"]]
                    conn.display_image(img)
                elif cmd == "head":
                    ang = float(args.get("angle", self.HEAD_LEVEL))
                    conn.set_head_angle(ang, accel=1.2, max_speed=2.2, duration=0.45)
                    time.sleep(0.45)
                elif cmd == "lift_bounce":
                    self._lift_bounce(period=args.get("period", 1.0), amp=args.get("amp", 16.0))
                elif cmd == "stop":
                    break

            try:
                conn.enable_camera(False)
                conn.enable_procedural_face(True)
                conn.del_all_handlers()
            except Exception:
                pass
            self.conn = None

    def stop(self):
        self.running = False
        self.cmdq.put(("stop", {}))

    def get_latest_rgb(self):
        with self.frame_lock:
            return None if self.last_rgb is None else self.last_rgb.copy()

    # Command APIs
    def set_eyes(self, enable: bool):
        self.cmdq.put(("eyes", {"enable": enable}))

    def show_icon(self, label: str):
        self.cmdq.put(("icon", {"label": label}))

    def set_head(self, angle_rad: float):
        self.cmdq.put(("head", {"angle": angle_rad}))

    def bounce_once(self, period=1.0, amp=16.0):
        self.cmdq.put(("lift_bounce", {"period": period, "amp": amp}))

    # Smooth serialized bounce: gentle accel/speed + non‑zero duration
    def _lift_bounce(self, period=1.0, amp=16.0):
        up = min(self.LIFT_MAX, self.LIFT_MID + amp * 0.5)
        dn = max(self.LIFT_MIN, self.LIFT_MID - amp * 0.5)
        seg = max(0.2, period * 0.45)
        self.conn.set_lift_height(up, accel=18.0, max_speed=32.0, duration=seg)
        time.sleep(seg)
        self.conn.set_lift_height(dn, accel=18.0, max_speed=32.0, duration=seg)
        time.sleep(seg)
        rest = max(0.2, period - 2*seg)
        self.conn.set_lift_height(self.LIFT_MID, accel=18.0, max_speed=28.0, duration=rest)
        time.sleep(rest)

# ---------- Orchestrated main loop (uses Cozmo camera frames) ----------
def main():
    robot = RobotManager()
    robot.start()

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    PHRASES = ["Rock", "Paper", "Scissors", "Shoot"]
    round_active = False
    t0 = None
    last_idx = -1
    smooth = deque(maxlen=7)

    print("Press 'g' to start round, 'q' to quit.")
    try:
        while True:
            rgb = robot.get_latest_rgb()
            if rgb is None:
                time.sleep(0.01)
                continue

            # MediaPipe expects RGB; for display, convert to BGR
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            h, w = bgr.shape[:2]
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_lms in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        bgr, hand_lms, mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style()
                    )

            if round_active:
                elapsed = time.time() - t0
                idx = int(elapsed)
                if idx < len(PHRASES):
                    overlay_text(bgr, PHRASES[idx], (int(0.05*w), int(0.18*h)))
                    if idx != last_idx and idx in (0, 1, 2):
                        robot.bounce_once(period=1.0, amp=16.0)
                        last_idx = idx
                else:
                    label = None
                    if results.multi_hand_landmarks:
                        lms = results.multi_hand_landmarks[0].landmark
                        label = classify_rps(lms, w, h)
                        smooth.append(label)
                        votes = [x for x in smooth if x is not None]
                        if len(votes) >= 3:
                            label = max(set(votes), key=votes.count)

                    robot_choice = random.choice(["rock", "paper", "scissors"])
                    robot.show_icon(robot_choice)

                    overlay_text(bgr, f"You: {label or 'undetected'}", (int(0.05*w), int(0.36*h)),
                                 scale=1.2, color=(0,200,0))
                    overlay_text(bgr, f"Cozmo: {robot_choice}", (int(0.05*w), int(0.56*h)),
                                 scale=1.2, color=(0,200,255))
                    cv2.imshow("RPS CozmoCam", bgr)
                    cv2.waitKey(1)
                    time.sleep(2.0)

                    # Return to eyes between games
                    robot.set_eyes(True)

                    round_active = False
                    last_idx = -1
                    smooth.clear()
            else:
                overlay_text(bgr, "Press 'g' to start", (int(0.05*w), int(0.18*h)),
                             scale=1.0, color=(255,255,255))

            cv2.imshow("RPS CozmoCam", bgr)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('g') and not round_active:
                round_active = True
                t0 = time.time()
                last_idx = -1
                smooth.clear()
                # Tilt head slightly up at start of game, and disable eyes until result is shown
                robot.set_head(robot.HEAD_LOOK_UP)
                robot.set_eyes(False)
    finally:
        try:
            hands.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
        robot.stop()
        robot.join()

if __name__ == "__main__":
    main()
