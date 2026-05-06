# rps_display_centered.py
import threading
import time
from PIL import Image, ImageDraw
from pynput import keyboard
import pycozmo

# Cozmo face expects 128x32 per frame, 1-bit (binary) image
WIDTH, HEIGHT = 128, 32

def center_image(img, canvas_size=(WIDTH, HEIGHT), x_offset=0, y_offset=0):
    # Ensure binary, crop tight to content, and paste centered onto 128x32 canvas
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

IMAGES = {
    'r': make_rock(),
    'p': make_paper(),
    's': make_scissors(),
}

def main():
    disp_lock = threading.Lock()
    running = True

    with pycozmo.connect() as conn:
        # Disable eye renderer so it doesn't overwrite custom bitmaps
        conn.enable_procedural_face(False)
        print("Connected. Press r / p / s to show Rock / Paper / Scissors. Press q or Esc to quit.")

        def show_icon(ch):
            base = IMAGES.get(ch.lower())
            if not base:
                return
            centered = center_image(base)  # perfectly centered on 128x32
            with disp_lock:
                conn.display_image(centered)  # expects 128x32, 1-bit image

        def on_press(key):
            nonlocal running
            if key == keyboard.Key.esc:
                running = False
                return False
            if hasattr(key, "char"):
                ch = key.char
                if ch in ("q", "Q"):
                    running = False
                    return False
                if ch and ch.lower() in ("r", "p", "s"):
                    print(f"Key '{ch}' pressed -> displaying")
                    try:
                        show_icon(ch)
                    except Exception as e:
                        print(f"Display failed: {e}")

        listener = keyboard.Listener(on_press=on_press)
        listener.start()

        try:
            while running:
                time.sleep(0.05)
        finally:
            # Re-enable eyes when exiting
            conn.enable_procedural_face(True)

if __name__ == "__main__":
    main()
