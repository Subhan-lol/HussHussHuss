# Dab Tracking

Swing your arms side to side in front of your webcam and a "HUSS" pops up and plays.

It works like the app in the sample video. Every huss there came from both arms swinging sideways
together, so that's what triggers it here:

- Both arms swing the same way (left or right): **half dab**, one huss. Swinging right, left, right…
  gives a huss on every swing.
- Finish a swing in a real dab (one arm out to the side and up, the other folded across your face):
  **full dab**, a big HUSS and huss-huss-huss.
- Raising or lowering your hands does nothing. Neither does one arm moving on its own, or your arms
  swinging apart.

Speed is measured in shoulder widths per second, so it works the same close to the camera or far
away. A gentle swing is enough: the default (1.5) is about half as fast as the slowest swing the
original app counted. On the sample clip it catches 10 of the original's 11 husses, with no extras.

## Run

```
python dab_tracking.py
```

On a new machine, first run `pip install -r requirements.txt`. (Skip that if `opencv-contrib-python` is
already installed: having both OpenCV packages at once breaks `cv2`.)

Sit back so your shoulders and both arms are in the picture. Two trackers run together: a hand tracker
for exact hand positions, and a body tracker that follows your shoulders and arms, so it keeps track of
a hand even when it moves too fast to see (that used to be when it "lost" your hand). The models are in
`models/`. If either is missing, the script downloads it on first run.

## Keys

| Key       | Does                                   |
|-----------|----------------------------------------|
| `q` / Esc | quit                                   |
| `m`       | mute / unmute                          |
| `r`       | reset the counts                       |
| `[` / `]` | swings need less / more speed (±0.25)  |
| `l`       | show / hide the hand and arm skeleton  |

If it fires too easily, press `]` a couple of times. If you have to flail, press `[`.
The WRIST SPEED bar shows how fast both arms are swinging sideways together; its white mark is the
threshold. The status line shows `SHOW BOTH ARMS` when it can't see both of your arms.

## Options

```
python dab_tracking.py --camera 1            # a different webcam
python dab_tracking.py --threshold 2.5       # start harder to trigger
python dab_tracking.py --record dab.mp4      # also save what you see (no sound)
```

## Files

- `dab_tracking.py`: camera, hand and body tracking, swing detection, the HUD and the HUSS pops
- `sounds.py`: plays the hits (several can overlap), through Windows' low-delay audio path (WASAPI)
  when it can
- `sounds/huss_1-6.wav`: the six husses from `huss-huss-huss.mp3` with its music taken out;
  `huss_triple.wav` is for full dabs
