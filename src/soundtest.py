# cozmo_speaker_beep_test_long.py
# Plays a 3s 800 Hz beep on Cozmo at 48 kHz mono PCM16

import math
import os
import tempfile
import wave
import pycozmo

def make_beep_wav(path, freq=800, dur_s=3.0, rate=48000, amp=0.9):
    n = int(dur_s * rate)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)        # mono
        wf.setsampwidth(2)        # 16-bit
        wf.setframerate(rate)     # 48000 Hz
        frames = bytearray()
        two_pi_f = 2.0 * math.pi * freq
        for t in range(n):
            s = int(amp * 32767 * math.sin(two_pi_f * (t / rate)))
            frames += int(s).to_bytes(2, "little", signed=True)
        wf.writeframes(frames)

def main():
    fd, wav_path = tempfile.mkstemp(prefix="cozmo_beep_", suffix=".wav")
    os.close(fd)
    make_beep_wav(wav_path, freq=800, dur_s=3.0, rate=48000, amp=0.9)

    with pycozmo.connect() as conn:
        conn.set_volume(64000)  # louder (0..65535) [web:12]
        print(f"Playing: {wav_path} (3s)")
        conn.play_audio(wav_path)  # requires PCM16 mono 22.05k or 48k WAV [web:12]

    try:
        os.remove(wav_path)
    except Exception:
        pass

if __name__ == "__main__":
    main()
