# rps_webcam_mediapipe_round.py
# Keys: 'g' = start a round, 'q' = quit
# Requires: pip install mediapipe opencv-python

import cv2
import time
from collections import deque
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

PHRASES = ["Rock", "Paper", "Scissors", "Shoot"]  # 1 second each

def finger_extended_y(landmarks, tip_id, pip_id, image_h):
    tip_y = landmarks[tip_id].y * image_h
    pip_y = landmarks[pip_id].y * image_h
    return tip_y < pip_y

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
    return None

def overlay_text(img, text, pos, scale=1.2, color=(0, 255, 255), thick=3):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    round_active = False
    countdown_start = None
    final_label = None
    smooth = deque(maxlen=7)  # smoothing for the shoot instant

    print("Press 'g' to start a round (Rock… Paper… Scissors… Shoot!), 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_lms in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_lms,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style()
                    )

            # Manage round state
            if round_active and countdown_start is not None:
                elapsed = time.time() - countdown_start
                idx = int(elapsed)  # 0,1,2,3 over ~4 seconds
                if idx < len(PHRASES):
                    phrase = PHRASES[idx]
                    overlay_text(frame, phrase, (int(0.05*w), int(0.15*h)), scale=1.6,
                                 color=(0, 215, 255), thick=4)  # big countdown overlay
                else:
                    # SHOOT moment: capture a single stabilized label, then end round
                    label = None
                    if results.multi_hand_landmarks:
                        lms = results.multi_hand_landmarks[0].landmark
                        label = classify_rps(lms, w, h)
                        smooth.append(label)
                        votes = [x for x in smooth if x is not None]
                        if len(votes) >= 3:
                            label = max(set(votes), key=votes.count)

                    final_label = label or "undetected"
                    # Show final result prominently for two seconds
                    overlay_text(frame, f"Result: {final_label}", (int(0.05*w), int(0.30*h)),
                                 scale=1.4, color=(0, 200, 0), thick=4)
                    cv2.imshow("RPS Countdown", frame)
                    cv2.waitKey(1)
                    t_done = time.time() + 2.0
                    while time.time() < t_done:
                        ok2, frame2 = cap.read()
                        if not ok2:
                            break
                        frame2 = cv2.flip(frame2, 1)
                        overlay_text(frame2, f"Result: {final_label}", (int(0.05*w), int(0.30*h)),
                                     scale=1.4, color=(0, 200, 0), thick=4)
                        cv2.imshow("RPS Countdown", frame2)
                        cv2.waitKey(1)
                    # Reset for next round
                    round_active = False
                    countdown_start = None
                    smooth.clear()

            else:
                # Idle HUD
                overlay_text(frame, "Press 'g' to start round", (int(0.05*w), int(0.15*h)),
                             scale=0.9, color=(255, 255, 255), thick=2)

            cv2.imshow("RPS Countdown", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('g') and not round_active:
                round_active = True
                countdown_start = time.time()
                final_label = None
                smooth.clear()
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
