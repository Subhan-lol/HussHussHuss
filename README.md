# Dab Tracking

Swing your arms side to side in front of your webcam and a "HUSS" pops up and plays.

**Play it in your browser:** https://subhan-lol.github.io/HussHussHuss/ (once GitHub Pages is on, see
below). Nothing to install, and the camera video never leaves your device.

It works like the app in the sample video. Every huss there came from both arms swinging sideways
together, so that's what triggers it here:

- Both arms swing the same way (left or right): **half dab**, one huss. Swinging right, left, right…
  gives a huss on every swing.
- Finish a swing in a real dab (one arm out to the side and up, the other folded across your face):
  **full dab**, a big HUSS on screen (no extra sound: every swing is one huss).
- Raising or lowering your hands does nothing. Neither does one arm moving on its own, or your arms
  swinging apart.

Speed is measured in shoulder widths per second, so it works the same close to the camera or far
away. A gentle swing is enough: the default (1.5) is about half as fast as the slowest swing the
original app counted. On the sample clip it catches 10 of the original's 11 husses, with no extras,
in both the browser and the Python version.

Sit back so your shoulders and both arms are in the picture. Two trackers run together: a hand tracker
for exact hand positions, and a body tracker that follows your shoulders and arms, so it keeps track of
a hand even when it moves too fast to see.

## Controls

| Key       | Button        | Does                                   |
|-----------|---------------|----------------------------------------|
| `m`       | Mute          | mute / unmute                          |
| `r`       | Reset         | reset the counts                       |
| `[` / `]` | Easier/Harder | swings need less / more speed (±0.25)  |
| `l`       | Skeleton      | show / hide the hand and arm skeleton  |
| `q` / Esc |               | quit (Python version)                  |

In the browser, **Play 30s** (top left) starts a 30-second round: a big timer counts down with your
huss count under it, and when time's up it shows how many husses you got. A score that makes the
top 10 can go on the leaderboard with a name.

If it fires too easily, press `]` a couple of times. If you have to flail, press `[`.
The WRIST SPEED bar shows how fast both arms are swinging sideways together; its white mark is the
threshold. The status line shows `SHOW BOTH ARMS` when it can't see both of your arms.

## Leaderboard

The top 10 is kept in Firebase Firestore (project `husshusshuss-f2329`; the connection is in
`web/leaderboard.js`). The start screen shows it, and after a round you can add your name if your
score makes it. Names are up to 12 letters, numbers, spaces, or `_ . -`.

The rules in `firestore.rules` decide what visitors can do: read the top 10 and add a score
(1 to 120, the most a 30-second round allows), nothing else. To set them, open the Firebase console,
go to **Firestore Database → Rules**, paste in `firestore.rules`, and press **Publish**. To remove a
score, delete it in **Firestore Database → Data → scores**.

If Firebase can't be reached, the game still works; the board just says it's unavailable.

## Put it online (GitHub Pages)

1. On GitHub, open the repo's **Settings → Pages**.
2. Under **Build and deployment**, set Source to **Deploy from a branch**, Branch to **main** and folder
   **/ (root)**, then **Save**.
3. After a minute it's live at https://subhan-lol.github.io/HussHussHuss/. Every push to `main`
   updates it.

The page is `index.html` with `web/app.js`, `web/leaderboard.js` and `web/style.css`. It uses the same `models/` and `sounds/`
as the Python version, and loads MediaPipe's web library from the jsDelivr CDN. The camera only works
over https (GitHub Pages is) or on `localhost`.

To try the page on your own computer first:

```
python -m http.server 8000
```

then open http://localhost:8000. Add `?video=clip.mp4&mirror=0` to run it on a video file instead of
the camera (`&step=1` tracks every frame of it, however slow the machine).

## Python version

```
python dab_tracking.py
```

On a new machine, first run `pip install -r requirements.txt`. (Skip that if `opencv-contrib-python` is
already installed: having both OpenCV packages at once breaks `cv2`.) If a model in `models/` is
missing, the script downloads it on first run.

```
python dab_tracking.py --camera 1            # a different webcam
python dab_tracking.py --threshold 2.5       # start harder to trigger
python dab_tracking.py --record dab.mp4      # also save what you see (no sound)
```

## Files

- `index.html`, `web/`: the browser version
- `firestore.rules`: who can read and write the leaderboard
- `dab_tracking.py`: the Python version: camera, hand and body tracking, swing detection, the HUD and
  the HUSS pops
- `sounds.py`: plays the hits for the Python version (several can overlap), through Windows'
  low-delay audio path (WASAPI) when it can
- `models/`: MediaPipe's hand and body pose models, used by both versions
- `sounds/huss_1-6.wav`: the six husses from `huss-huss-huss.mp3` with its music taken out
