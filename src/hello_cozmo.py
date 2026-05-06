import os
import time
import threading
import math
import numpy as np
import cv2
import pycozmo
from PIL import Image
from pynput import keyboard
import wave
import tempfile

# -------------------------------
# Camera handling (PyCozmo -> OpenCV)
# -------------------------------
_FRAME_LOCK = threading.Lock()
_LAST_FRAME = None

def on_camera_image(cli, image: Image.Image):
    global _LAST_FRAME
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    with _FRAME_LOCK:
        _LAST_FRAME = frame

# -------------------------------
# Keyboard state via pynput
# -------------------------------
keys_down = set()
keys_lock = threading.Lock()
running = True

def KC(ch):
    return keyboard.KeyCode.from_char(ch)

KEY_UP    = keyboard.Key.up
KEY_DOWN  = keyboard.Key.down
KEY_LEFT  = keyboard.Key.left
KEY_RIGHT = keyboard.Key.right

K_W = KC('w'); K_A = KC('a'); K_S = KC('s'); K_D = KC('d')
K_R = KC('r'); K_F = KC('f')   # head up/down (hold)
K_E = KC('e'); K_C = KC('c')   # lift up/down (hold)
K_G = KC('g'); K_V = KC('v')   # head stop / lift stop
K_H = KC('h'); K_T = KC('t')   # headlight toggle / color toggle
K_Q = KC('q'); K_SPACE = KC(' ')  # quit / emergency stop
K_B = KC('b')                  # self-test beep

# Song key/file (accept both m and M)
SONG_KEYS = {KC('m'), KC('M')}
SONG_FILE = "voice.wav"

def on_press(key):
    global running
    with keys_lock:
        keys_down.add(key)
        if key in (K_Q, keyboard.Key.esc):
            running = False

def on_release(key):
    with keys_lock:
        keys_down.discard(key)

def is_down(*query_keys):
    with keys_lock:
        return any(k in keys_down for k in query_keys)

def print_controls():
    print("""
Controls
--------
Drive:         Arrows or WASD (hold)
Head up/down:  R / F (hold), stop: G
Lift up/down:  E / C (hold), stop: V
Headlight:     H (toggle)
Camera:        T (re-enable color)
Beep:          B (speaker self-test)
Space:         Emergency stop (wheels+head)
Q / ESC:       Quit

Song
  m / M: Play voice.wav (must be 16-bit PCM mono @ 22050/48000 Hz)
""")

# -------------------------------
# WAV inspector (prints exact header + compatibility)
# -------------------------------
def inspect_wav(path):
    abs_path = os.path.abspath(path)
    print(f"[audio] Inspecting: {abs_path}")
    if not os.path.exists(path):
        print("[audio] Exists: NO")
        return
    try:
        size = os.path.getsize(path)
        with wave.open(path, "rb") as wf:
            nch = wf.getnchannels()
            sw  = wf.getsampwidth()
            sr  = wf.getframerate()
            nf  = wf.getnframes()
            ct  = wf.getcomptype()
            dur = (nf / sr) if sr else 0.0
        print(f"[audio] Exists: YES, Size: {size} bytes")
        print(f"[audio] WAV params: channels={nch}, sampwidth_bytes={sw}, "
              f"bit_depth={sw*8}, rate={sr} Hz, frames={nf}, "
              f"duration={dur:.3f} s, comptype={ct}")
        ok = (ct == "NONE") and (sw == 2) and (sr in (22050, 48000)) and (nch == 1)
        print(f"[audio] Robot-compatible (PCM16/mono/22.05k or 48k): {ok}")
    except wave.Error as e:
        print(f"[audio] Not a standard PCM WAV or unreadable: {e}")
    except Exception as e:
        print(f"[audio] Unexpected error: {e}")

# -------------------------------
# Speaker self-test: 1 s beep (48 kHz, mono, 16-bit), plays on robot
# -------------------------------
def play_beep_on_robot(conn, freq=800, dur_s=1.0, rate=48000, amp=0.8):
    n = int(dur_s * rate)
    # Generate PCM 16-bit little-endian samples
    samples = bytearray()
    for t in range(n):
        s = int(amp * 32767 * math.sin(2 * math.pi * freq * t / rate))
        samples += int(s).to_bytes(2, "little", signed=True)
    fd, tmp = tempfile.mkstemp(prefix="cozmo_beep_", suffix=".wav")
    os.close(fd)
    with wave.open(tmp, "wb") as wf:
        wf.setnchannels(1)        # mono
        wf.setsampwidth(2)        # 16-bit
        wf.setframerate(rate)     # 48000 Hz
        wf.writeframes(samples)
    print(f"[audio] Beep WAV ready: {tmp}")
    conn.play_audio(tmp)

def play_wav_on_robot_async(conn, path):
    def _run():
        try:
            print(f"[audio] play_audio -> {os.path.abspath(path)}")
            conn.play_audio(path)  # expects PCM16 mono 22.05k/48k
        except Exception as e:
            print(f"[audio] Failed to play {path}: {e}")
    threading.Thread(target=_run, daemon=True).start()

def main():
    # Speeds
    fwd_speed  = 150.0     # mm/s
    turn_speed = 150.0     # mm/s
    head_speed = 0.8       # rad/s
    lift_rate  = 60.0      # mm/s change while key held

    # Lift command state (approx range; adjust if needed)
    LIFT_MIN_MM = 32.0
    LIFT_MAX_MM = 92.0
    lift_cmd_mm = (LIFT_MIN_MM + LIFT_MAX_MM) * 0.5

    # Track “press once” edges
    prev_keys = set()

    # Keyboard listener
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    with pycozmo.connect() as conn:
        # Eyes and color camera
        conn.enable_animations(False)
        conn.enable_procedural_face(True)
        conn.set_volume(65000)  # raise volume for audio tests (0..65535)

        conn.enable_camera(True, color=True)
        conn.add_handler(pycozmo.event.EvtNewRawCameraImage, on_camera_image)

        time.sleep(0.2)
        cv2.namedWindow("Cozmo camera", cv2.WINDOW_AUTOSIZE)
        print_controls()

        # Inspect voice.wav once at startup
        base = os.path.dirname(__file__) if '__file__' in globals() else os.getcwd()
        startup_song_path = os.path.join(base, SONG_FILE)
        inspect_wav(startup_song_path)

        global running
        prev = time.time()
        try:
            while running:
                now = time.time()
                dt = max(1e-3, min(0.05, now - prev))
                prev = now

                # Snapshot current keys and compute newly pressed
                with keys_lock:
                    curr_keys = set(keys_down)
                just_pressed = curr_keys - prev_keys
                prev_keys = curr_keys

                # --- Drive (hold) ---
                forward = 0.0
                if (KEY_UP in curr_keys) or (KC('w') in curr_keys):
                    if not ((KEY_DOWN in curr_keys) or (KC('s') in curr_keys)):
                        forward = fwd_speed
                if (KEY_DOWN in curr_keys) or (KC('s') in curr_keys):
                    if not ((KEY_UP in curr_keys) or (KC('w') in curr_keys)):
                        forward = -fwd_speed

                turn = 0.0
                if (KEY_LEFT in curr_keys) or (KC('a') in curr_keys):
                    if not ((KEY_RIGHT in curr_keys) or (KC('d') in curr_keys)):
                        turn = +turn_speed
                if (KEY_RIGHT in curr_keys) or (KC('d') in curr_keys):
                    if not ((KEY_LEFT in curr_keys) or (KC('a') in curr_keys)):
                        turn = -turn_speed

                lw = forward - turn
                rw = forward + turn

                # --- Head (hold) ---
                head_dir = 0
                if (KC('r') in curr_keys) and (KC('f') not in curr_keys):
                    head_dir = +1
                elif (KC('f') in curr_keys) and (KC('r') not in curr_keys):
                    head_dir = -1

                # --- Lift (hold using absolute height) ---
                if (KC('e') in curr_keys) and (KC('c') not in curr_keys):
                    lift_cmd_mm += lift_rate * dt
                elif (KC('c') in curr_keys) and (KC('e') not in curr_keys):
                    lift_cmd_mm -= lift_rate * dt
                lift_cmd_mm = max(LIFT_MIN_MM, min(LIFT_MAX_MM, lift_cmd_mm))

                # --- Song: trigger ONCE on press (m or M) ---
                if any(k in just_pressed for k in SONG_KEYS):
                    base = os.path.dirname(__file__) if '__file__' in globals() else os.getcwd()
                    song_path = os.path.join(base, SONG_FILE)
                    print("[audio] 'm' detected -> attempting playback")
                    inspect_wav(song_path)
                    if os.path.exists(song_path):
                        play_wav_on_robot_async(conn, song_path)
                    else:
                        print(f"[audio] File not found: {song_path}")

                # --- Beep self-test ---
                if K_B in just_pressed:
                    print("[audio] 'b' detected -> playing self-test beep")
                    play_beep_on_robot(conn)

                # --- Utilities ---
                if K_H in just_pressed:
                    conn.set_head_light(True)
                if K_T in just_pressed:
                    conn.enable_camera(True, color=True)

                # Emergency stop (space)
                if K_SPACE in curr_keys:
                    lw = rw = 0.0
                    head_dir = 0

                # --- Send commands ---
                conn.drive_wheels(lw, rw, duration=None)
                conn.move_head(head_speed * head_dir)
                conn.set_lift_height(lift_cmd_mm)

                # --- Camera display ---
                with _FRAME_LOCK:
                    frame = None if _LAST_FRAME is None else _LAST_FRAME.copy()
                if frame is not None:
                    cv2.imshow("Cozmo camera", frame)
                cv2.waitKey(1)

                time.sleep(0.01)

        finally:
            try:
                conn.drive_wheels(0.0, 0.0, duration=None)
                conn.move_head(0.0)
            except Exception:
                pass
            try:
                conn.enable_camera(False)
            except Exception:
                pass
            try:
                conn.del_all_handlers()
            except Exception:
                pass
            cv2.destroyAllWindows()
            listener.stop()

if __name__ == "__main__":
    main()
