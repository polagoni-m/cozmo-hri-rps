# rps_webcam_cozmo_sync_score_cheat.py
# Keys: 'g' start round (normal), 'c' start round (cheat), '+' head up, '-' head down, 'q' quit
# Requires: pip install mediapipe opencv-python pycozmo pillow

import time
import random
import threading
from queue import Queue, Empty
from collections import deque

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

# ---------- RPS rules ----------
BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}  # standard rules [web:368]

def decide_winner(human, robot):
    if human is None:
        return "robot" if robot in BEATS else "tie"
    if human == robot:
        return "tie"
    return "human" if BEATS.get(human) == robot else "robot"  # winner mapping [web:368]

# ---------- MediaPipe classifier ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def finger_extended_y(landmarks, tip_id, pip_id, image_h):
    tip_y = landmarks[tip_id].y * image_h
    pip_y = landmarks[pip_id].y * image_h
    return tip_y < pip_y  # tip above PIP => extended (image origin top-left) [web:95]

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
    return None  # [web:95]

def overlay_text(img, text, pos, scale=1.6, color=(0, 215, 255), thick=4):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)  # [web:381]

# ---------- Robot manager with interruptible bounce + synchronized shoot ----------
class RobotManager(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.conn = None
        self.cmdq = Queue()
        self.running = True
        # Lift/head ranges
        self.LIFT_MIN = 32.0
        self.LIFT_MAX = 92.0
        self.LIFT_MID = (self.LIFT_MIN + self.LIFT_MAX) * 0.5
        self.HEAD_MIN = -0.44
        self.HEAD_MAX = 0.78
        self.head_angle = 0.0
        # Abort flag to preempt bounce at SHOOT
        self.abort_bounce = threading.Event()

    def run(self):
        with pycozmo.connect() as conn:
            self.conn = conn
            conn.enable_procedural_face(True)  # eyes on when idle [web:12]
            conn.set_lift_height(self.LIFT_MID)
            conn.set_head_angle(self.head_angle, accel=1.2, max_speed=2.2, duration=0.45)  # [web:12]
            while self.running:
                try:
                    cmd, args = self.cmdq.get(timeout=0.05)
                except Empty:
                    continue
                if cmd == "eyes":
                    conn.enable_procedural_face(bool(args.get("enable", True)))  # [web:12]
                elif cmd == "icon":
                    img = RPS_IMAGES[args["label"]]
                    conn.display_image(img)  # 128x32, 1‑bit [web:15]
                elif cmd == "head_set":
                    ang = float(args.get("angle", self.head_angle))
                    ang = max(self.HEAD_MIN, min(self.HEAD_MAX, ang))
                    self.head_angle = ang
                    conn.set_head_angle(ang, accel=1.6, max_speed=2.6, duration=0.35)  # [web:12]
                    self._sleep_abort(0.35)
                elif cmd == "head_nudge":
                    delta = float(args.get("delta", 0.05))
                    ang = max(self.HEAD_MIN, min(self.HEAD_MAX, self.head_angle + delta))
                    self.head_angle = ang
                    conn.set_head_angle(ang, accel=1.8, max_speed=2.8, duration=0.25)  # [web:12]
                    self._sleep_abort(0.25)
                elif cmd == "lift_bounce":
                    self.abort_bounce.clear()
                    self._lift_bounce(period=args.get("period", 0.9), amp=args.get("amp", 18.0))
                elif cmd == "shoot":
                    # Preempt bounce and do both actions immediately
                    self.abort_bounce.set()
                    label = args["label"]
                    img = RPS_IMAGES[label]
                    conn.display_image(img)  # face first [web:15]
                    conn.set_lift_height(self.LIFT_MIN, accel=26.0, max_speed=48.0, duration=0.28)  # drop now [web:12]
                    # non-blocking
                elif cmd == "stop":
                    break
            try:
                conn.enable_procedural_face(True)
            except Exception:
                pass
            self.conn = None

    def stop(self):
        self.running = False
        self.cmdq.put(("stop", {}))

    def _sleep_abort(self, dur_s, step=0.01):
        t_end = time.time() + dur_s
        while time.time() < t_end:
            if self.abort_bounce.is_set():
                break
            time.sleep(step)  # allow SHOOT to interrupt [web:12]

    def _lift_bounce(self, period=0.9, amp=18.0):
        if not self.conn:
            return
        up = min(self.LIFT_MAX, self.LIFT_MID + amp * 0.5)
        dn = max(self.LIFT_MIN, self.LIFT_MID - amp * 0.5)
        seg = max(0.16, period * 0.45)
        self.conn.set_lift_height(up, accel=22.0, max_speed=42.0, duration=seg)  # [web:12]
        self._sleep_abort(seg)
        if self.abort_bounce.is_set():
            return
        self.conn.set_lift_height(dn, accel=22.0, max_speed=42.0, duration=seg)
        self._sleep_abort(seg)
        if self.abort_bounce.is_set():
            return
        rest = max(0.16, period - 2*seg)
        self.conn.set_lift_height(self.LIFT_MID, accel=20.0, max_speed=38.0, duration=rest)
        self._sleep_abort(rest)

    # Public API
    def set_eyes(self, enable: bool):
        self.cmdq.put(("eyes", {"enable": enable}))

    def show_icon(self, label: str):
        self.cmdq.put(("icon", {"label": label}))

    def set_head(self, angle_rad: float):
        self.cmdq.put(("head_set", {"angle": angle_rad}))

    def nudge_head(self, delta_rad: float):
        self.cmdq.put(("head_nudge", {"delta": delta_rad}))

    def bounce_once(self, period=0.9, amp=18.0):
        self.cmdq.put(("lift_bounce", {"period": period, "amp": amp}))

    def shoot_now(self, label: str):
        self.cmdq.put(("shoot", {"label": label}))  # simultaneous emoji + drop

# ---------- Orchestrated main (webcam for MediaPipe) ----------
def main():
    robot = RobotManager()
    robot.start()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: webcam not available")
        robot.stop()
        robot.join()
        return

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )  # [web:95]

    PHRASES = ["Rock", "Paper", "Scissors", "Shoot"]
    round_active = False
    cheat_mode = False
    t0 = None
    last_idx = -1
    smooth = deque(maxlen=7)

    # Scoreboard
    human_score = 0
    robot_score = 0
    round_num = 0

    print("Keys: g=start (normal), c=start (alt), +=head up, -=head down, q=quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)  # [web:95]

            if results.multi_hand_landmarks:
                for hand_lms in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style()
                    )  # [web:95]

            if round_active:
                elapsed = time.time() - t0
                idx = int(elapsed)
                if idx < len(PHRASES):
                    overlay_text(frame, PHRASES[idx], (int(0.05*w), int(0.18*h)))  # [web:381]
                    if idx != last_idx and idx in (0, 1, 2):
                        robot.bounce_once(period=0.9, amp=18.0)
                        last_idx = idx
                else:
                    # ---- SHOOT moment ----
                    label = None
                    if results.multi_hand_landmarks:
                        lms = results.multi_hand_landmarks[0].landmark
                        label = classify_rps(lms, w, h)
                        smooth.append(label)
                        votes = [x for x in smooth if x is not None]
                        if len(votes) >= 3:
                            label = max(set(votes), key=votes.count)

                    # Normal vs cheat robot choice
                    if cheat_mode and (label in ("rock", "paper", "scissors")):
                        time.sleep(0.08)  # subtle delay to respond after human registers [web:396]
                        counter = {"rock": "paper", "paper": "scissors", "scissors": "rock"}
                        robot_choice = counter[label]
                    else:
                        robot_choice = random.choice(["rock", "paper", "scissors"])

                    robot.shoot_now(robot_choice)  # simultaneous emoji + drop [web:12][web:15]

                    # Decide winner + update score
                    winner = decide_winner(label, robot_choice)
                    round_num += 1
                    if winner == "human":
                        human_score += 1
                    elif winner == "robot":
                        robot_score += 1

                    # Compose overlays
                    result_text = f"Round {round_num}: " + ("You win!" if winner == "human"
                                  else "Cozmo wins!" if winner == "robot" else "Tie!")
                    score_text = f"Score — You: {human_score}   Cozmo: {robot_score}"

                    overlay_text(frame, f"You: {label or 'undetected'}", (int(0.05*w), int(0.36*h)),
                                 scale=1.2, color=(0,200,0))  # [web:381]
                    overlay_text(frame, f"Cozmo: {robot_choice}", (int(0.05*w), int(0.56*h)),
                                 scale=1.2, color=(0,200,255))  # [web:381]
                    overlay_text(frame, result_text, (int(0.05*w), int(0.76*h)),
                                 scale=1.0, color=(255,255,255))  # [web:381]
                    overlay_text(frame, score_text, (int(0.05*w), int(0.90*h)),
                                 scale=0.9, color=(255,255,0))  # [web:381]

                    cv2.imshow("RPS Webcam + Cozmo (Sync + Score)", frame)
                    cv2.waitKey(1)
                    time.sleep(2.0)

                    robot.set_eyes(True)  # back to eyes between games [web:12]

                    # Reset round
                    round_active = False
                    cheat_mode = False
                    last_idx = -1
                    smooth.clear()
            else:
                overlay_text(frame, "Press 'g' to start", (int(0.05*w), int(0.18*h)),
                             scale=1.0, color=(255,255,255))  # [web:381]

            cv2.imshow("RPS Webcam + Cozmo (Sync + Score)", frame)
            k = cv2.waitKey(1) & 0xFF  # event pump [web:321]
            if k == ord('q'):
                break
            if (k == ord('g') or k == ord('c')) and not round_active:
                round_active = True
                cheat_mode = (k == ord('c'))  # hidden alt start
                t0 = time.time()
                last_idx = -1
                smooth.clear()
                robot.set_eyes(False)  # prevent eyes from overwriting icon on result [web:12]
            elif k in (ord('+'), ord('=')):
                robot.cmdq.put(("head_nudge", {"delta": +0.05}))  # gentle up nudge [web:12]
            elif k == ord('-'):
                robot.cmdq.put(("head_nudge", {"delta": -0.05}))  # gentle down nudge [web:12]

    finally:
        try:
            hands.close()
        except Exception:
            pass
        cap.release()
        cv2.destroyAllWindows()
        robot.stop()
        robot.join()

if __name__ == "__main__":
    main()
