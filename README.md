# Cozmo HRI — Rock-Paper-Scissors with a Personality-Modulated Robot

> A within-subjects user study (**N=24**) evaluating how robot personality affects user perception during a synchronous Rock-Paper-Scissors game with an Anki Cozmo robot. Three personality conditions: **Neutral**, **Supportive**, **Competitive**.

**Course:** CS 6983 — Human-Robot Interaction (Fall 2025, Northeastern University)
**Authors:** Team Velocity — R. Fernandes · L. Chandrasekar · K. Vellanki · Mayank Goud Polagoni

---

## What this project investigates

Does a robot's **personality** change how humans feel about playing with it?

We built a real-time RPS game where a Cozmo robot reads the human's hand gesture from a webcam (using MediaPipe Hands), decides its own move, and reacts with personality-specific verbal, facial, and physical animations:

- **Neutral (Condition A):** Cozmo announces results with no affect
- **Supportive (Condition B):** Cozmo cheers when the human wins, encourages on losses
- **Competitive (Condition C):** Cozmo trash-talks, gloats, and dismisses losses

24 participants played **3 rounds in each condition** (within-subjects, counterbalanced order). After each block they completed a survey on enjoyment, comfort, perceived robot warmth, perceived robot competence, and willingness to play again.

---

## Architecture

```
                ┌──────────────────────────────────────────────────┐
                │            Webcam Frame  (live, 30 fps)          │
                └────────────────────┬─────────────────────────────┘
                                     │
                                     ▼
                ┌──────────────────────────────────────────────────┐
                │  MediaPipe Hands  (opencv.py)                    │
                │  → 21 landmarks per detected hand                │
                │  → gesture classifier  (rock / paper / scissors) │
                └────────────────────┬─────────────────────────────┘
                                     │ gesture
                                     ▼
                ┌──────────────────────────────────────────────────┐
                │  Game State Machine  (game.py)                   │
                │  → countdown → reveal → result → animation       │
                └────────────────────┬─────────────────────────────┘
                                     │
                                     ▼
                ┌──────────────────────────────────────────────────┐
                │  Cozmo Behavior Manager  (game.py / hello_cozmo) │
                │   personality switch:                            │
                │     A → Neutral animation set                    │
                │     B → Supportive animation set                 │
                │     C → Competitive animation set                │
                │   triggers: voice line + facial expression +     │
                │             body movement                        │
                └──────────────────────────────────────────────────┘
```

---

## Highlights

| Metric | Value |
|---|---|
| Participants | **N = 24** |
| Conditions | 3 (Neutral / Supportive / Competitive) |
| Design | Within-subjects, counterbalanced |
| Vision | MediaPipe Hands + custom gesture classifier |
| Robot platform | Anki Cozmo |
| Outcomes measured | Enjoyment, comfort, warmth, competence, retention |

---

## Repository layout

```
cozmo-hri-rps/
├── src/
│   ├── game.py            # Main game loop with personality switch
│   ├── game1.py           # Earlier prototype game loop
│   ├── hello_cozmo.py     # Cozmo SDK init + base animation routines
│   ├── opencv.py          # MediaPipe Hands gesture detection
│   ├── new.py             # Updated game variant
│   ├── converter.py       # Audio file format converter helper
│   ├── soundtest.py       # Voice line audio test harness
│   ├── test.py            # Smoke tests for SDK connection
│   └── testtest.py        # Additional integration tests
├── plots/
│   ├── pre_survey_attitudes_plot.png
│   ├── graph1_favorite.png         # Favorite condition (post-study)
│   ├── graph2_comfort_challenge.png # Comfort vs. challenge
│   └── graph3_retention.png         # Willingness to play again
└── report/
    ├── Final_Report.pdf
    └── Poster_Presentation.pptx
```

---

## Running the code

### Prerequisites

```bash
pip install cozmo opencv-python mediapipe numpy
```

You also need:

- An **Anki Cozmo robot** connected via the Cozmo iOS/Android SDK app
- A webcam
- (Optional) FFmpeg if you want to convert custom voice lines

### Launch the game

```bash
cd src
python game.py
```

The game will:

1. Initialize Cozmo (must be connected via SDK)
2. Open a webcam feed
3. Run the experimental block (countdown → reveal → result)
4. Apply the configured personality (A/B/C) for all rounds in the block

To switch personality conditions, change the `CONDITION` variable at the top of `game.py`.

---

## Notes & limitations

- Cozmo's discontinued status (Anki shut down in 2019) makes this hardware niche, but the SDK still functions for research.
- The MediaPipe-based gesture classifier handles the canonical rock/paper/scissors poses — ambiguous or partial gestures may be misclassified.
- Synchronous gameplay (both players reveal simultaneously) was a deliberate design choice — it forces both human and robot to commit before seeing the other's move.

---

## Author

**Mayank Goud Polagoni**
M.S. Robotics, Northeastern University
[mayankpolagoni.space](https://mayankpolagoni.space) · [linkedin.com/in/mayank-goud](https://linkedin.com/in/mayank-goud) · polagoni.m@northeastern.edu

**Team Velocity:** R. Fernandes · L. Chandrasekar · K. Vellanki
