# rps_cozmo_personality_audio.py
# COMPLETE SYSTEM: Webcam RPS + Sync + Personality + Cozmo Voice
# Keys: 'g'=start, 'c'=cheat, '1'/'2'/'3'=Switch Personality, 'q'=quit

import time
import random
import threading
import os
from queue import Queue, Empty
from collections import deque

import cv2
import mediapipe as mp
import pycozmo
from PIL import Image, ImageDraw

# Audio Dependencies
import pyttsx3
import numpy as np
from scipy.io import wavfile
from scipy import signal

# ==========================================
# 1. PERSONALITY & AUDIO CONFIGURATION
# ==========================================

PERSONALITIES = {
    "COMPETITIVE": {
        "robot_win": [
            "Is that all you got?", "Too easy!", "I am the champion!", 
            "Better luck next year!", "You cannot defeat machine intelligence!"
        ],
        "robot_lose": [
            "You got lucky.", "My sensors were glitching!", "That was unfair!", 
            "I demand a rematch!", "Impossible!"
        ],
        "tie": ["Copycat.", "Stop copying me!", "Boring."]
    },
    "SUPPORTIVE": {
        "robot_win": [
            "Good game!", "That was fun!", "I got lucky that time.", "You almost had me!"
        ],
        "robot_lose": [
            "Wow, great move!", "You are really good at this!", "Nice job!", 
            "I am learning so much from you."
        ],
        "tie": ["Great minds think alike!", "We are in sync!"]
    },
    "NEUTRAL": {
        "robot_win": ["I win.", "Robot victory.", "Point for Cozmo."],
        "robot_lose": ["You win.", "Human victory.", "Point for Human."],
        "tie": ["Tie game.", "Draw."]
    }
}

def create_cozmo_audio(text, filename="cozmo_speech.wav"):
    """
    Generates TTS audio and converts it to Cozmo-compatible format:
    22050 Hz, 16-bit, Mono.
    """
    temp_file = "temp_speech.wav"
    
    # 1. Generate standard TTS
    try:
        engine = pyttsx3.init()
        # Optional: Adjust voice/speed here
        engine.setProperty('rate', 160) 
        engine.save_to_file(text, temp_file)
        engine.runAndWait()
    except Exception as e:
        print(f"TTS Error: {e}")
        return False

    # 2. Convert to Cozmo format using Scipy/Numpy
    try:
        sr, data = wavfile.read(temp_file)
        
        # Convert to Mono if stereo
        if len(data.shape) > 1:
            data = data.mean(axis=1)
            
        # Resample to 22050 Hz
        target_sr = 22050
        if sr != target_sr:
            secs = len(data) / sr
            num_samples = int(secs * target_sr)
            data = signal.resample(data, num_samples)
            
        # Normalize and convert to 16-bit int
        max_val = np.max(np.abs(data))
        if max_val > 0:
            data = data / max_val * 32767
        data = data.astype(np.int16)
        
        wavfile.write(filename, target_sr, data)
        return True
    except Exception as e:
        print(f"Audio Conversion Error: {e}")
        return False

# ==========================================
# 2. IMAGE HELPERS (128x32 1-bit)
# ==========================================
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

BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}

def decide_winner(human, robot):
    if human is None: return "robot" if robot in BEATS else "tie"
    if human == robot: return "tie"
    return "human" if BEATS.get(human) == robot else "robot"

# ==========================================
# 3. MEDIAPIPE HELPERS
# ==========================================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

def finger_extended_y(landmarks, tip_id, pip_id, image_h):
    return (landmarks[tip_id].y * image_h) < (landmarks[pip_id].y * image_h)

def classify_rps(landmarks, w, h):
    idx_up = finger_extended_y(landmarks, 8, 6, h)
    mid_up = finger_extended_y(landmarks, 12, 10, h)
    rng_up = finger_extended_y(landmarks, 16, 14, h)
    pnk_up = finger_extended_y(landmarks, 20, 18, h)
    up_count = sum([idx_up, mid_up, rng_up, pnk_up])
    if up_count == 0: return "rock"
    if up_count == 4: return "paper"
    if idx_up and mid_up and (not rng_up) and (not pnk_up): return "scissors"
    return None

def overlay_text(img, text, pos, scale=1.6, color=(0, 215, 255), thick=4):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

# ==========================================
# 4. ROBOT MANAGER (Movement + Audio)
# ==========================================
class RobotManager(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.conn = None
        self.cmdq = Queue()
        self.running = True
        self.LIFT_MIN = 32.0
        self.LIFT_MAX = 92.0
        self.LIFT_MID = (self.LIFT_MIN + self.LIFT_MAX) * 0.5
        self.HEAD_MIN = -0.44
        self.HEAD_MAX = 0.78
        self.head_angle = 0.0
        self.abort_bounce = threading.Event()

    def run(self):
        with pycozmo.connect() as conn:
            self.conn = conn
            conn.enable_procedural_face(True)
            conn.set_lift_height(self.LIFT_MID)
            conn.set_head_angle(self.head_angle)
            
            while self.running:
                try:
                    cmd, args = self.cmdq.get(timeout=0.05)
                except Empty:
                    continue
                
                if cmd == "eyes":
                    conn.enable_procedural_face(bool(args.get("enable", True)))
                elif cmd == "icon":
                    conn.display_image(RPS_IMAGES[args["label"]])
                elif cmd == "head_nudge":
                    delta = float(args.get("delta", 0.05))
                    ang = max(self.HEAD_MIN, min(self.HEAD_MAX, self.head_angle + delta))
                    self.head_angle = ang
                    conn.set_head_angle(ang, accel=2.0)
                elif cmd == "lift_bounce":
                    self.abort_bounce.clear()
                    self._lift_bounce(args.get("period", 0.9), args.get("amp", 18.0))
                elif cmd == "shoot":
                    self.abort_bounce.set()
                    conn.display_image(RPS_IMAGES[args["label"]])
                    conn.set_lift_height(self.LIFT_MIN, accel=30.0, max_speed=50.0, duration=0.2)
                
                # --- NEW: PHYSICAL REACTIONS ---
                elif cmd == "reaction":
                    rtype = args["type"]
                    if rtype == "celebrate":
                        # Head Up + Fast Bounces
                        conn.set_head_angle(self.HEAD_MAX, accel=3.0)
                        self._lift_bounce(period=0.5, amp=25.0)
                        self._lift_bounce(period=0.5, amp=25.0)
                    elif rtype == "sore_loser":
                        # Head Down + Lift Down
                        conn.set_lift_height(self.LIFT_MIN, accel=10.0)
                        conn.set_head_angle(self.HEAD_MIN, accel=2.0)
                        time.sleep(1.0)
                    elif rtype == "happy":
                        # Head Neutral + Gentle Bounce
                        conn.set_head_angle(0.2, accel=2.0)
                        self._lift_bounce(period=1.0, amp=10.0)
                    elif rtype == "encourage":
                        # Head Up (Attentive) + Lift Mid
                        conn.set_head_angle(0.4, accel=2.0)
                        conn.set_lift_height(self.LIFT_MID, accel=5.0)
                
                # --- NEW: AUDIO SPEAKING ---
                elif cmd == "speak":
                    # Generate audio file (CPU intensive, so done here to not block CV)
                    text = args["text"]
                    if create_cozmo_audio(text):
                        # Play on robot (Wifi transfer)
                        conn.play_audio("cozmo_speech.wav")
                        conn.wait_for(pycozmo.event.EvtAudioCompleted)

                elif cmd == "stop":
                    break
            self.conn = None

    def stop(self):
        self.running = False
        self.cmdq.put(("stop", {}))

    def _sleep_abort(self, dur_s, step=0.01):
        t_end = time.time() + dur_s
        while time.time() < t_end:
            if self.abort_bounce.is_set(): break
            time.sleep(step)

    def _lift_bounce(self, period=0.9, amp=18.0):
        if not self.conn: return
        up = min(self.LIFT_MAX, self.LIFT_MID + amp * 0.5)
        dn = max(self.LIFT_MIN, self.LIFT_MID - amp * 0.5)
        seg = period * 0.45
        self.conn.set_lift_height(up, accel=22.0, max_speed=42.0, duration=seg)
        self._sleep_abort(seg)
        if self.abort_bounce.is_set(): return
        self.conn.set_lift_height(dn, accel=22.0, max_speed=42.0, duration=seg)
        self._sleep_abort(seg)
        if self.abort_bounce.is_set(): return
        self.conn.set_lift_height(self.LIFT_MID, duration=period*0.1)

    # API
    def set_eyes(self, enable): self.cmdq.put(("eyes", {"enable": enable}))
    def nudge_head(self, delta): self.cmdq.put(("head_nudge", {"delta": delta}))
    def bounce_once(self): self.cmdq.put(("lift_bounce", {}))
    def shoot_now(self, label): self.cmdq.put(("shoot", {"label": label}))
    
    # New API
    def play_reaction(self, rtype): self.cmdq.put(("reaction", {"type": rtype}))
    def speak(self, text): self.cmdq.put(("speak", {"text": text}))

# ==========================================
# 5. MAIN LOOP
# ==========================================
def main():
    robot = RobotManager()
    robot.start()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): return

    hands = mp_hands.Hands(
        max_num_hands=1, model_complexity=1, 
        min_detection_confidence=0.6, min_tracking_confidence=0.6
    )

    PHRASES = ["Rock", "Paper", "Scissors", "Shoot"]
    current_personality = "NEUTRAL" # Default
    
    round_active = False
    cheat_mode = False
    t0 = None
    last_idx = -1
    smooth = deque(maxlen=7)
    
    human_score = 0
    robot_score = 0
    round_num = 0

    print("=== CONTROLS ===")
    print("'g': Start Game (Normal)")
    print("'c': Start Game (Cheat Mode)")
    print("'1': Switch to COMPETITIVE")
    print("'2': Switch to SUPPORTIVE")
    print("'3': Switch to NEUTRAL")
    print("'q': Quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_lms in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

            if round_active:
                elapsed = time.time() - t0
                idx = int(elapsed)
                
                if idx < len(PHRASES):
                    overlay_text(frame, PHRASES[idx], (int(0.05*w), int(0.18*h)))
                    if idx != last_idx and idx in (0, 1, 2):
                        robot.bounce_once()
                        last_idx = idx
                else:
                    # SHOOT
                    label = None
                    if results.multi_hand_landmarks:
                        lms = results.multi_hand_landmarks[0].landmark
                        label = classify_rps(lms, w, h)
                        smooth.append(label)
                        votes = [x for x in smooth if x is not None]
                        if len(votes) >= 3: label = max(set(votes), key=votes.count)

                    if cheat_mode and (label in ("rock", "paper", "scissors")):
                        time.sleep(0.08)
                        counter = {"rock": "paper", "paper": "scissors", "scissors": "rock"}
                        robot_choice = counter[label]
                    else:
                        robot_choice = random.choice(["rock", "paper", "scissors"])

                    robot.shoot_now(robot_choice)
                    
                    winner = decide_winner(label, robot_choice)
                    round_num += 1
                    if winner == "human": human_score += 1
                    elif winner == "robot": robot_score += 1
                    
                    # --- PERSONALITY LOGIC TRIGGER ---
                    scenario = "tie"
                    if winner == "robot": scenario = "robot_win"
                    elif winner == "human": scenario = "robot_lose"
                    
                    # 1. Pick Text
                    line = random.choice(PERSONALITIES[current_personality][scenario])
                    
                    # 2. Pick Reaction
                    action = "neutral"
                    if current_personality == "COMPETITIVE":
                        if winner == "robot": action = "celebrate"
                        elif winner == "human": action = "sore_loser"
                    elif current_personality == "SUPPORTIVE":
                        if winner == "robot": action = "happy"
                        elif winner == "human": action = "encourage"
                    
                    # 3. Send Commands
                    # We play reaction first so robot moves while audio generates/transfers
                    robot.play_reaction(action)
                    robot.speak(line)

                    # Display Score
                    res_txt = f"{winner.upper()}! ({current_personality})"
                    overlay_text(frame, res_txt, (int(0.05*w), int(0.76*h)))
                    
                    cv2.imshow("Team Velocity RPS", frame)
                    cv2.waitKey(1)
                    
                    # Wait for robot to finish speaking/acting (approx delay)
                    time.sleep(4.0) 
                    
                    robot.set_eyes(True)
                    round_active = False
                    cheat_mode = False
                    last_idx = -1
                    smooth.clear()
            else:
                status = f"Mode: {current_personality} | Score: You {human_score} - {robot_score} Cozmo"
                overlay_text(frame, status, (int(0.02*w), int(0.10*h)), scale=0.8, color=(200,200,200))
                overlay_text(frame, "Press 'g' to start", (int(0.05*w), int(0.50*h)))

            cv2.imshow("Team Velocity RPS", frame)
            k = cv2.waitKey(1) & 0xFF
            
            if k == ord('q'): break
            elif (k == ord('g') or k == ord('c')) and not round_active:
                round_active = True
                cheat_mode = (k == ord('c'))
                t0 = time.time()
                robot.set_eyes(False)
            
            # Personality Switchers
            elif k == ord('1'): current_personality = "COMPETITIVE"
            elif k == ord('2'): current_personality = "SUPPORTIVE"
            elif k == ord('3'): current_personality = "NEUTRAL"
            
            elif k == ord('+'): robot.nudge_head(0.05)
            elif k == ord('-'): robot.nudge_head(-0.05)

    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        robot.stop()
        robot.join()
        # Clean up temp files
        if os.path.exists("temp_speech.wav"): os.remove("temp_speech.wav")
        if os.path.exists("cozmo_speech.wav"): os.remove("cozmo_speech.wav")

if __name__ == "__main__":
    main()