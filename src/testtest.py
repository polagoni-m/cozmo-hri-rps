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
# [cite_start]1. PERSONALITY SCRIPTS [cite: 19-23]
# ==========================================
PERSONALITIES = {
    "COMPETITIVE": {
        "robot_win": [
            "Is that all you got?", "Too easy!", "I am the champion!", 
            "Better luck next year!", "You cannot defeat me!"
        ],
        "robot_lose": [
            "You got lucky.", "My sensors were glitching!", 
            "That was unfair!", "I demand a rematch!"
        ],
        "tie": ["Copycat.", "Stop copying me!", "Boring."]
    },
    "SUPPORTIVE": {
        "robot_win": [
            "Good game!", "That was fun!", "I got lucky that time.", "You almost had me!"
        ],
        "robot_lose": [
            "Wow, great move!", "You are really good at this!", 
            "Nice job!", "I am learning so much from you."
        ],
        "tie": ["Great minds think alike!", "We are in sync!"]
    },
    "NEUTRAL": {
        "robot_win": ["I win.", "Robot victory.", "Point for Cozmo."],
        "robot_lose": ["You win.", "Human victory.", "Point for Human."],
        "tie": ["Tie game.", "Draw."]
    }
}

# ==========================================
# 2. AUDIO HELPERS
# ==========================================
def create_cozmo_audio(text, filename="cozmo_speech.wav"):
    temp_file = "temp_speech.wav"
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 160) 
        engine.save_to_file(text, temp_file)
        engine.runAndWait()
    except Exception as e:
        print(f"TTS Error: {e}")
        return False

    try:
        sr, data = wavfile.read(temp_file)
        if len(data.shape) > 1: data = data.mean(axis=1)
        
        target_sr = 22050
        if sr != target_sr:
            secs = len(data) / sr
            num_samples = int(secs * target_sr)
            data = signal.resample(data, num_samples)
            
        max_val = np.max(np.abs(data))
        if max_val > 0: data = data / max_val * 32767
        data = data.astype(np.int16)
        
        wavfile.write(filename, target_sr, data)
        if os.path.exists(temp_file): os.remove(temp_file)
        return True
    except Exception as e:
        print(f"Audio Conversion Error: {e}")
        return False

# ==========================================
# 3. IMAGE GENERATION (Faces)
# ==========================================
WIDTH, HEIGHT = 128, 32
def center_image(img, canvas_size=(WIDTH, HEIGHT)):
    if img.mode != "1": img = img.convert("1")
    bbox = img.getbbox()
    if bbox: img = img.crop(bbox)
    w, h = img.size
    cw, ch = canvas_size
    out = Image.new("1", canvas_size, 0)
    out.paste(img, ((cw - w) // 2, (ch - h) // 2), mask=img)
    return out

def make_rock():
    img = Image.new("1", (WIDTH, HEIGHT), 0)
    d = ImageDraw.Draw(img)
    d.ellipse((8, 4, 40, 28), fill=1, outline=1)
    d.rectangle((12, 18, 56, 28), fill=1, outline=1)
    return img
def make_paper():
    img = Image.new("1", (WIDTH, HEIGHT), 0)
    d = ImageDraw.Draw(img)
    d.rectangle((10, 4, 70, 28), outline=1, width=2)
    return img
def make_scissors():
    img = Image.new("1", (WIDTH, HEIGHT), 0)
    d = ImageDraw.Draw(img)
    d.line((10, 6, 60, 26), fill=1, width=3); d.line((10, 26, 60, 6), fill=1, width=3)
    return img

RPS_IMAGES = {"rock": center_image(make_rock()), "paper": center_image(make_paper()), "scissors": center_image(make_scissors())}
BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}

def decide_winner(human, robot):
    if human is None: return "robot" if robot in BEATS else "tie"
    if human == robot: return "tie"
    return "human" if BEATS.get(human) == robot else "robot"

# ==========================================
# 4. MEDIAPIPE LOGIC
# ==========================================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def classify_rps(landmarks, w, h):
    def is_up(tip, pip): return (landmarks[tip].y * h) < (landmarks[pip].y * h)
    idx = is_up(8, 6); mid = is_up(12, 10); rng = is_up(16, 14); pnk = is_up(20, 18)
    up_count = sum([idx, mid, rng, pnk])
    if up_count == 0: return "rock"
    if up_count == 4: return "paper"
    if idx and mid and (not rng) and (not pnk): return "scissors"
    return None

def overlay_text(img, text, pos, scale=1.0, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

# ==========================================
# 5. ROBOT MANAGER
# ==========================================
class RobotManager(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.conn = None; self.cmdq = Queue(); self.running = True
        self.LIFT_MID = 62.0; self.abort_bounce = threading.Event()
        self.head_angle = 0.0; self.HEAD_MIN = -0.44; self.HEAD_MAX = 0.78

    def run(self):
        with pycozmo.connect() as conn:
            self.conn = conn
            conn.enable_procedural_face(True)
            conn.set_lift_height(self.LIFT_MID)
            conn.set_head_angle(self.head_angle)
            while self.running:
                try: cmd, args = self.cmdq.get(timeout=0.05)
                except Empty: continue
                
                if cmd == "play_wav":
                    if os.path.exists(args["file"]): conn.play_audio(args["file"])
                elif cmd == "speak":
                    if create_cozmo_audio(args["text"], "temp_reaction.wav"):
                        conn.play_audio("temp_reaction.wav")
                        conn.wait_for(pycozmo.event.EvtAudioCompleted)
                elif cmd == "lift_bounce":
                    self.abort_bounce.clear(); self._lift_bounce()
                elif cmd == "shoot":
                    self.abort_bounce.set()
                    conn.display_image(RPS_IMAGES[args["label"]])
                    conn.set_lift_height(32.0, accel=30.0, max_speed=50.0, duration=0.2)
                elif cmd == "reaction":
                    t = args["type"]
                    if t == "celebrate":
                        conn.set_head_angle(self.HEAD_MAX, accel=3.0)
                        self._lift_bounce(amp=25.0, period=0.6); self._lift_bounce(amp=25.0, period=0.6)
                    elif t == "sore_loser":
                        conn.set_lift_height(32.0, accel=10.0); conn.set_head_angle(self.HEAD_MIN, accel=2.0)
                        time.sleep(1.0)
                    elif t == "happy":
                        conn.set_head_angle(0.2, accel=2.0); self._lift_bounce(amp=10.0, period=1.0)
                    elif t == "encourage":
                        conn.set_head_angle(0.4, accel=2.0); conn.set_lift_height(self.LIFT_MID, accel=5.0)
                elif cmd == "head_nudge":
                    self.head_angle = max(self.HEAD_MIN, min(self.HEAD_MAX, self.head_angle + args["delta"]))
                    conn.set_head_angle(self.head_angle, accel=2.0)
                elif cmd == "eyes": conn.enable_procedural_face(args["enable"])
                elif cmd == "stop": break
            self.conn = None

    def _lift_bounce(self, period=0.9, amp=18.0):
        if not self.conn: return
        self.conn.set_lift_height(min(92.0, self.LIFT_MID+amp/2), accel=22.0, duration=period*0.45); self._sleep_abort(period*0.45)
        if self.abort_bounce.is_set(): return
        self.conn.set_lift_height(max(32.0, self.LIFT_MID-amp/2), accel=22.0, duration=period*0.45); self._sleep_abort(period*0.45)
        if self.abort_bounce.is_set(): return
        self.conn.set_lift_height(self.LIFT_MID, duration=0.1)

    def _sleep_abort(self, dur):
        t_end = time.time() + dur
        while time.time() < t_end:
            if self.abort_bounce.is_set(): break
            time.sleep(0.01)

    def play_wav(self, f): self.cmdq.put(("play_wav", {"file": f}))
    def speak(self, t): self.cmdq.put(("speak", {"text": t}))
    def bounce_once(self): self.cmdq.put(("lift_bounce", {}))
    def shoot_now(self, l): self.cmdq.put(("shoot", {"label": l}))
    def play_reaction(self, t): self.cmdq.put(("reaction", {"type": t}))
    def set_eyes(self, e): self.cmdq.put(("eyes", {"enable": e}))
    def nudge_head(self, d): self.cmdq.put(("head_nudge", {"delta": d}))
    def stop(self): self.running = False; self.cmdq.put(("stop", {}))

# ==========================================
# 6. MAIN GAME LOOP (CLEAN UI)
# ==========================================
def main():
    print("--- Generating Audio... ---")
    PHRASES = ["Rock", "Paper", "Scissors", "Shoot"]
    CHANT_FILES = []
    for i, p in enumerate(PHRASES):
        fname = f"chant_{i}.wav"
        if not os.path.exists(fname): create_cozmo_audio(p, fname)
        CHANT_FILES.append(fname)
        
    print("\n=== TERMINAL CONTROL ONLY ===")
    print("[g] Start | [x] Cheat | [a/b/c] Mode | [q] Quit\n")

    robot = RobotManager(); robot.start()
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(max_num_hands=1)

    round_active = False; cheat_mode = False; current_personality = "NEUTRAL"
    t0 = None; last_idx = -1; smooth = deque(maxlen=7)
    human_score = 0; robot_score = 0; last_round_data = None 

    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            if results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

            # --- 1. ALWAYS DISPLAY SCORE (Top Left) ---
            overlay_text(frame, f"Score: You {human_score} - {robot_score} Cozmo", (20, 50), scale=0.8, color=(0, 255, 255))

            if round_active:
                elapsed = time.time() - t0
                idx = int(elapsed)
                
                # Chant Phase
                if idx < len(PHRASES):
                    overlay_text(frame, PHRASES[idx], (50, 150), scale=2.5, color=(0,255,0))
                    if idx != last_idx:
                        robot.play_wav(CHANT_FILES[idx])
                        if idx in (0, 1, 2): robot.bounce_once()
                        last_idx = idx
                
                # Result Phase
                else:
                    l = None
                    if results.multi_hand_landmarks:
                        lms = results.multi_hand_landmarks[0].landmark
                        l = classify_rps(lms, w, h)
                        smooth.append(l)
                        votes = [x for x in smooth if x is not None]
                        if len(votes) >= 3: l = max(set(votes), key=votes.count)

                    if cheat_mode and (l in ("rock", "paper", "scissors")):
                        time.sleep(0.08)
                        counter = {"rock": "paper", "paper": "scissors", "scissors": "rock"}
                        robot_choice = counter[l]
                    else:
                        robot_choice = random.choice(["rock", "paper", "scissors"])

                    robot.shoot_now(robot_choice)
                    winner = decide_winner(l, robot_choice)
                    if winner == "human": human_score += 1
                    elif winner == "robot": robot_score += 1

                    # Personality
                    scenario = "tie"
                    if winner == "robot": scenario = "robot_win"
                    elif winner == "human": scenario = "robot_lose"
                    line = random.choice(PERSONALITIES[current_personality][scenario])
                    
                    action = "neutral"
                    if current_personality == "COMPETITIVE": action = "celebrate" if winner == "robot" else "sore_loser"
                    elif current_personality == "SUPPORTIVE": action = "happy" if winner == "robot" else "encourage"

                    robot.play_reaction(action)
                    robot.speak(line)
                    print(f"Result: {winner} | {line}")

                    # Save Result Data
                    last_round_data = {
                        "winner": winner.upper(),
                        "human": l or "None",
                        "robot": robot_choice,
                        "line": line
                    }
                    
                    time.sleep(2.0)
                    round_active = False; last_idx = -1; smooth.clear(); robot.set_eyes(True)

            # --- 2. IDLE SCREEN LOGIC (CLEAN) ---
            else:
                if last_round_data:
                    # POST-GAME: Show ONLY Winner, Moves, and Line. NO INSTRUCTIONS.
                    c = (0, 255, 0) if last_round_data["winner"] == "HUMAN" else (0, 0, 255)
                    overlay_text(frame, f"Winner: {last_round_data['winner']}", (50, 200), scale=1.5, color=c)
                    overlay_text(frame, f"You: {last_round_data['human']}", (50, 260), scale=0.8)
                    overlay_text(frame, f"Cozmo: {last_round_data['robot']}", (50, 300), scale=0.8)
                    #overlay_text(frame, f"\"{last_round_data['line']}\"", (50, 360), scale=0.6, color=(200, 200, 255))
                else:
                    # PRE-GAME: Show NOTHING (Score is already handled at top)
                    pass

            cv2.imshow("Team Velocity RPS", frame)
            
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'): break
            if (k == ord('g') or k == ord('x')) and not round_active:
                round_active = True; cheat_mode = (k == ord('x'))
                time.sleep(0.5); t0 = time.time(); robot.set_eyes(False); last_round_data = None
            
            elif k == ord('a'): current_personality = "NEUTRAL"; print("Mode: NEUTRAL")
            elif k == ord('b'): current_personality = "SUPPORTIVE"; print("Mode: SUPPORTIVE")
            elif k == ord('c'): current_personality = "COMPETITIVE"; print("Mode: COMPETITIVE")
            elif k == ord('+'): robot.nudge_head(0.05)
            elif k == ord('-'): robot.nudge_head(-0.05)

    finally:
        robot.stop(); cap.release(); cv2.destroyAllWindows()
        for f in CHANT_FILES:
            if os.path.exists(f): os.remove(f)
        if os.path.exists("temp_reaction.wav"): os.remove("temp_reaction.wav")

if __name__ == "__main__":
    main()