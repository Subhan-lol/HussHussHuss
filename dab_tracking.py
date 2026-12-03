"""Dab Tracking: swing your arms side to side in front of the webcam and it goes HUSS.

Works like the app in the sample video:
  - Swing both arms sideways together (a dab swing) -> HALF DAB, one huss.
    Swinging right then left then right... gives a huss every swing.
  - Finish a swing in a real dab (one arm out and up, the other folded across
    your face) -> full DAB: huss-huss-huss and a big HUSS.
  - Raising or lowering a hand does nothing, and neither does one arm moving
    on its own: both arms have to swing the same way.

Speed is in shoulder widths per second, like the original, so it works the
same close to the camera or far from it. Sit back so your shoulders and arms
are in view.

Keys:  q / Esc  quit      m  mute       r  reset counts
       [ / ]    swing needs less / more speed
       l        show / hide hand and arm landmarks
"""
from __future__ import annotations

import argparse
import math
import random
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from sounds import SOUNDS_DIR, SoundBoard

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
# Body pose: follows your shoulders and arms, so it still knows where a wrist
# is when a fast hand is just a blur the hand tracker can't see.
POSE_MODEL_PATH = HERE / "models" / "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
WINDOW = "Dab Tracking"
DISPLAY_WIDTH = 1280      # the camera image is shown (and drawn on) at this width
DETECT_WIDTH = 640        # and handed to MediaPipe at this width (faster)

# --- colours (BGR) -----------------------------------------------------------
MINT = (150, 225, 90)
LAVENDER = (250, 150, 185)
AMBER = (40, 190, 255)
WHITE = (238, 238, 238)
BORDER = (75, 75, 75)
PANEL = np.array((24, 24, 24), dtype=np.float32)
HAND_COLORS = {"Left": MINT, "Right": LAVENDER}
POP_COLORS = [
    (170, 235, 90),    # mint
    (95, 95, 255),     # coral red
    (255, 135, 175),   # lavender
    (40, 200, 255),    # amber
    (90, 240, 120),    # lime
    (255, 180, 80),    # sky blue
    (200, 110, 255),   # pink
]
FONT = cv2.FONT_HERSHEY_SIMPLEX
POP_FONT = cv2.FONT_HERSHEY_DUPLEX

# --- swing detection -----------------------------------------------------------
# Tuned on the sample video: the original fired 11 times, always when both
# arms swung sideways together, at 2.9 to 9.3 shoulder widths per second. These
# settings catch 10 of those 11 with no extra triggers, and they keep doing so
# anywhere from 1.0 to 2.0, so the default sits low enough for gentle swings.
DEFAULT_THRESHOLD = 1.5   # shoulder widths/s both wrists must swing sideways at
SWING_WINDOW = 0.15       # s of wrist history a swing speed is measured over
SIDEWAYS = 0.7            # a swing is sideways if |dx| >= SIDEWAYS * |dy|
REARM_RATIO = 0.5         # the swing has to slow below threshold * this before the next one
COOLDOWN = 0.25           # s between two huss
MAX_GAP = 0.25            # s without seeing a wrist before its history is dropped
MAX_JUMP = 1.2            # shoulder widths between two frames: more is a tracking glitch
MATCH = 0.6               # a hand belongs to an arm if its wrist is this close (shoulder widths)
COAST = 0.4               # s to keep a hand's box on screen, following the arm, after a blur
DAB_WINDOW = 0.45         # s after a swing to hit the dab pose for a full DAB
SHOULDER_M = 0.33         # metres between the shoulder points, for the m/s readout
POP_LIFE = 0.75           # s a HUSS stays on screen

# Body-pose landmark numbers: shoulder, elbow, wrist
POSE_ARMS = {"Left": (11, 13, 15), "Right": (12, 14, 16)}
POSE_MIN_VISIBILITY = 0.5

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


# =============================================================================
# reading MediaPipe results
# =============================================================================
def read_hands(result, width: int, height: int) -> list[tuple[str, np.ndarray]]:
    """Hand tracker result -> [(label, 21x2 pixel array)]."""
    return [
        (handedness[0].category_name,
         np.array([(lm.x * width, lm.y * height) for lm in landmarks], dtype=np.float32))
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness)
    ]


def read_pose(result, width: int, height: int) -> dict | None:
    """Body-pose result -> {"arms": {pose side: [shoulder, elbow, wrist]}, "shoulder": px}.

    Points the model isn't confident about, or that are off screen, are None.
    """
    if not result.pose_landmarks:
        return None
    landmarks = result.pose_landmarks[0]

    def point(i: int):
        lm = landmarks[i]
        visibility = getattr(lm, "visibility", None)
        x, y = lm.x * width, lm.y * height
        if (visibility is not None and visibility < POSE_MIN_VISIBILITY) or not (0 <= x < width and 0 <= y < height):
            return None
        return (x, y)

    arms = {side: [point(i) for i in ids] for side, ids in POSE_ARMS.items()}
    ls, rs = arms["Left"][0], arms["Right"][0]
    shoulder = math.hypot(ls[0] - rs[0], ls[1] - rs[1]) if ls and rs else 0.0
    return {"arms": arms, "shoulder": shoulder}


# =============================================================================
# arms
# =============================================================================
@dataclass
class Arm:
    """One arm: where its wrist is and how fast it's swinging.

    The wrist comes from the hand tracker when it can see the hand (precise),
    and from body pose when it can't (a fast hand is just a blur). The two put
    the wrist a little apart, so `offset` remembers the difference and the
    position doesn't jump when it switches.
    """
    name: str                  # "Left" / "Right": which side of the screen its shoulder is on
    history: deque = field(default_factory=lambda: deque(maxlen=24))  # (t, x, y)
    pos: np.ndarray | None = None     # wrist this frame, None if unknown
    vel: np.ndarray | None = None     # (vx, vy) in shoulder widths/s over SWING_WINDOW
    last_seen: float = -1.0
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    pts: np.ndarray | None = None     # hand landmarks this frame, if the hand tracker sees the hand
    joints: list | None = None        # body pose [shoulder, elbow, wrist] this frame
    box: np.ndarray | None = None     # last hand box (x0, y0, x1, y1), relative to the wrist
    box_t: float = -10.0

    def update(self, t: float, hand_pts, joints, shoulder: float) -> None:
        self.pts, self.joints = hand_pts, joints
        pose_wrist = np.array(joints[2], dtype=float) if joints and joints[2] is not None else None
        if hand_pts is not None:
            pos = hand_pts[0].astype(float)
            if pose_wrist is not None and np.linalg.norm(pos - pose_wrist) < MATCH * shoulder:
                self.offset = 0.7 * self.offset + 0.3 * (pos - pose_wrist)
            lo, hi = hand_pts.min(axis=0), hand_pts.max(axis=0)
            pad = 0.12 * float(max(hi - lo))
            self.box = np.array([lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad]) - np.tile(pos, 2)
            self.box_t = t
        elif pose_wrist is not None:
            pos = pose_wrist + self.offset
        else:
            pos = None

        if pos is None:
            self.pos = self.vel = None
            if t - self.last_seen > MAX_GAP:
                self.history.clear()
            return
        if self.history:
            _, lx, ly = self.history[-1]
            if t - self.last_seen > MAX_GAP or math.hypot(pos[0] - lx, pos[1] - ly) / shoulder > MAX_JUMP:
                self.history.clear()
        self.history.append((t, float(pos[0]), float(pos[1])))
        self.pos, self.last_seen = pos, t

        self.vel = None
        for ts, x, y in self.history:  # oldest sample still inside the window
            if t - ts <= SWING_WINDOW + 1e-6:
                if t - ts >= 0.05:
                    self.vel = np.array([pos[0] - x, pos[1] - y]) / shoulder / (t - ts)
                break


def sideways(v) -> bool:
    return v is not None and abs(v[0]) > 0 and abs(v[0]) >= SIDEWAYS * abs(v[1])


def swing_score(va, vb) -> tuple[float, int, float]:
    """How hard both arms are swinging sideways together -> (score, direction, speed).

    score is the slower wrist's sideways speed (so one arm alone scores 0) and
    is compared with the threshold; direction is +1 right, -1 left; speed
    (shoulder widths/s) is the faster wrist, for the readout.
    """
    if sideways(va) and sideways(vb) and np.sign(va[0]) == np.sign(vb[0]):
        return min(abs(va[0]), abs(vb[0])), int(np.sign(va[0])), max(abs(va[0]), abs(vb[0]))
    return 0.0, 0, 0.0


def screen_sides(pose: dict, last: dict) -> dict:
    """Pose calls arms left/right by the body; we name them by screen side
    (the arm whose shoulder is on the left of the screen is "Left"), which
    is also what the original app showed. Returns {screen side: pose side}."""
    ls, rs = pose["arms"]["Left"][0], pose["arms"]["Right"][0]
    if ls and rs:
        return {"Left": "Left", "Right": "Right"} if ls[0] < rs[0] else {"Left": "Right", "Right": "Left"}
    return last


# =============================================================================
# HUSS pops
# =============================================================================
def rotate_sprite(bgr: np.ndarray, alpha: np.ndarray, angle: float):
    h, w = alpha.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    bgr = cv2.warpAffine(bgr, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
    alpha = cv2.warpAffine(alpha, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
    return bgr, alpha


def make_sprite(text: str, color, font_scale: float, angle: float):
    """Chunky outlined text with a drop shadow, as a BGR image + alpha mask."""
    fill = max(3, int(font_scale * 4.0))
    outline = fill + max(4, int(font_scale * 3.4))
    shadow = max(3, int(font_scale * 2.2))
    (tw, th), base = cv2.getTextSize(text, POP_FONT, font_scale, outline)
    pad = outline + shadow + 6
    w, h = tw + pad * 2, th + base + pad * 2
    org = (pad, pad + th)

    dark = tuple(int(c * 0.32) for c in color)
    light = tuple(int(c + (255 - c) * 0.6) for c in color)

    bgr = np.zeros((h, w, 3), np.uint8)
    body = np.zeros((h, w), np.uint8)
    drop = np.zeros((h, w), np.uint8)
    aa = cv2.LINE_AA
    cv2.putText(drop, text, (org[0] + shadow, org[1] + shadow), POP_FONT, font_scale, 255, outline, aa)
    cv2.putText(body, text, org, POP_FONT, font_scale, 255, outline, aa)
    cv2.putText(bgr, text, org, POP_FONT, font_scale, dark, outline, aa)
    cv2.putText(bgr, text, org, POP_FONT, font_scale, color, fill, aa)
    cv2.putText(bgr, text, (org[0] - 1, org[1] - 2), POP_FONT, font_scale, light,
                max(1, fill // 3), aa)

    alpha = np.maximum(body.astype(np.float32) / 255, drop.astype(np.float32) / 255 * 0.45)
    return rotate_sprite(bgr, alpha, angle)


def blend(frame: np.ndarray, bgr: np.ndarray, alpha: np.ndarray, cx: float, cy: float,
          opacity: float) -> None:
    fh, fw = frame.shape[:2]
    h, w = alpha.shape
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(fw, x0 + w), min(fh, y0 + h)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    sx, sy = fx0 - x0, fy0 - y0
    a = alpha[sy:sy + fy1 - fy0, sx:sx + fx1 - fx0, None] * opacity
    src = bgr[sy:sy + fy1 - fy0, sx:sx + fx1 - fx0].astype(np.float32)
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = (roi * (1 - a) + src * a).astype(np.uint8)


@dataclass
class Pop:
    """One HUSS on screen."""
    bgr: np.ndarray
    alpha: np.ndarray
    x: float
    y: float
    vx: float
    vy: float
    born: float
    life: float = POP_LIFE

    def alive(self, t: float) -> bool:
        return t - self.born < self.life

    def draw(self, frame: np.ndarray, t: float) -> None:
        age = t - self.born
        p = age / self.life
        # pop in with an overshoot, settle, then grow a touch while fading
        if age < 0.08:
            scale = 0.45 + 0.65 * (age / 0.08)
        elif age < 0.16:
            scale = 1.10 - 0.18 * ((age - 0.08) / 0.08)
        else:
            scale = 0.92 + 0.08 * p
        opacity = 1.0 if p < 0.55 else max(0.0, 1 - (p - 0.55) / 0.45)
        drift = (1 - math.exp(-age * 6)) / 6
        x, y = self.x + self.vx * drift, self.y + self.vy * drift
        bgr, alpha = self.bgr, self.alpha
        if abs(scale - 1) > 0.01:
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            alpha = cv2.resize(alpha, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        blend(frame, bgr, alpha, x, y, opacity)


# =============================================================================
# HUD
# =============================================================================
def panel(frame, x, y, w, h, accent, alpha=0.72) -> None:
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + w), min(fh, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (roi * (1 - alpha) + PANEL * alpha).astype(np.uint8)
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), BORDER, 1)
    cv2.line(frame, (x0, y0), (x0, y1 - 1), accent, 2)


def label(frame, text, x, y, accent, scale=0.5, pad=10, anchor="tl") -> tuple[int, int]:
    """Text in a dark box. anchor: tl / tr / bl. Returns (w, h)."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    w, h = tw + pad * 2, th + pad * 2
    if anchor == "tr":
        x -= w
    elif anchor == "bl":
        y -= h
    panel(frame, x, y, w, h, accent)
    cv2.putText(frame, text, (x + pad, y + pad + th), FONT, scale, WHITE, 1, cv2.LINE_AA)
    return w, h


def draw_box(frame, x0, y0, x1, y1, color, name, faint=False) -> None:
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
    c = max(10, int(0.16 * min(x1 - x0, y1 - y0)))
    thick = 2 if faint else 3
    for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + c * dx, cy), color, thick, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + c * dy), color, thick, cv2.LINE_AA)
    label(frame, name, x0, y0 - 6, color, scale=0.48, pad=8, anchor="bl")


def draw_arm(frame, arm: Arm, t: float, show_landmarks: bool) -> None:
    color = HAND_COLORS[arm.name]
    if show_landmarks and arm.joints:
        pts = arm.joints
        for a, b in ((0, 1), (1, 2)):
            if pts[a] is not None and pts[b] is not None:
                cv2.line(frame, (int(pts[a][0]), int(pts[a][1])), (int(pts[b][0]), int(pts[b][1])),
                         color, 2, cv2.LINE_AA)
        for p in pts:
            if p is not None:
                cv2.circle(frame, (int(p[0]), int(p[1])), 5, WHITE, -1, cv2.LINE_AA)
    if arm.pts is not None:
        # the hand tracker sees the hand
        lo, hi = arm.pts.min(axis=0), arm.pts.max(axis=0)
        pad = 0.12 * float(max(hi - lo))
        draw_box(frame, lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad, color, arm.name)
        if show_landmarks:
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, tuple(arm.pts[a].astype(int)), tuple(arm.pts[b].astype(int)), color, 2, cv2.LINE_AA)
            for p in arm.pts:
                cv2.circle(frame, tuple(p.astype(int)), 3, WHITE, -1, cv2.LINE_AA)
    elif arm.pos is not None and arm.box is not None and t - arm.box_t <= COAST:
        # hand blurred out: keep its box, carried along by the arm
        x0, y0, x1, y1 = arm.box + np.tile(arm.pos, 2)
        draw_box(frame, x0, y0, x1, y1, color, arm.name, faint=True)
    elif arm.pos is not None:
        x, y = int(arm.pos[0]), int(arm.pos[1])
        cv2.circle(frame, (x, y), 22, color, 2, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 4, color, -1, cv2.LINE_AA)


def draw_meter(frame, x, y, w, h, speed, threshold, meter_max) -> None:
    panel(frame, x, y, w, h, MINT)
    inner_w = w - 12
    frac = min(1.0, speed / meter_max)
    color = AMBER if speed >= threshold else MINT
    if frac > 0:
        cv2.rectangle(frame, (x + 6, y + 6), (x + 6 + int(inner_w * frac), y + h - 7), color, -1)
    mark = x + 6 + int(inner_w * threshold / meter_max)
    cv2.line(frame, (mark, y + 3), (mark, y + h - 4), WHITE, 2)


# =============================================================================
# app
# =============================================================================
@dataclass
class Swing:
    t: float
    direction: int
    counted_full: bool = False


class DabTracker:
    def __init__(self, sounds: SoundBoard, threshold: float, verbose: bool = True):
        self.sounds = sounds
        self.threshold = threshold
        self.arms = {"Left": Arm("Left"), "Right": Arm("Right")}
        self.sides = {"Left": "Right", "Right": "Left"}  # screen side -> pose side (mirrored view)
        self.shoulder = 0.0        # shoulder width in px, smoothed
        self.shoulders: dict | None = None  # screen side -> shoulder point, this frame
        self.pose_seen = False
        self.pops: list[Pop] = []
        self.dabs = 0
        self.half = 0
        self.best = 0.0
        self.armed = True
        self.last_fire = -10.0
        self.last_dir = 0          # direction of the last swing
        self.swing = 0.0           # current swing score
        self.meter = 0.0           # same, with a slow fall-off, for the meter
        self.last_swing: Swing | None = None
        self.last_color = None
        self.show_landmarks = False
        self.frame_h = 720
        self.verbose = verbose
        self.events: list[tuple[float, str]] = []

    # -- tracking ------------------------------------------------------------
    def match_hands(self, t: float, hands, joints: dict, shoulder: float) -> dict:
        """Which detected hand belongs to which arm -> {arm name: hand points or None}."""
        refs = {}
        for name, arm in self.arms.items():
            wrist = joints[name][2] if joints and joints[name] else None
            if wrist is not None:
                refs[name] = np.array(wrist) + arm.offset
            elif arm.pos is not None or (arm.history and t - arm.last_seen <= MAX_GAP):
                refs[name] = np.array(arm.history[-1][1:])
            else:
                refs[name] = None
        out = {"Left": None, "Right": None}
        if not hands:
            return out
        if all(r is None for r in refs.values()):
            # nothing to go on yet: the hand on the left of the screen is "Left"
            ordered = sorted((pts for _, pts in hands), key=lambda p: p[0][0])
            if len(ordered) >= 2:
                out["Left"], out["Right"] = ordered[0], ordered[-1]
            else:
                out["Left" if ordered[0][0][0] < DISPLAY_WIDTH / 2 else "Right"] = ordered[0]
            return out

        def cost(pts, name):
            ref = refs[name]
            return 0.5 * MATCH if ref is None else float(np.linalg.norm(pts[0] - ref)) / shoulder

        best, best_key = {}, (-1, 0.0)
        names = ["Left", "Right"]
        pts_list = [pts for _, pts in hands[:2]]
        slots = names + [None] * len(pts_list)
        for choice in set(permutations(slots, len(pts_list))):
            pairing, total = {}, 0.0
            for pts, name in zip(pts_list, choice):
                if name is None:
                    continue
                c = cost(pts, name)
                if c > MATCH:
                    break
                pairing[name] = pts
                total += c
            else:
                key = (len(pairing), -total)
                if key > best_key:
                    best, best_key = pairing, key
        out.update(best)
        return out

    def step(self, t: float, hands, pose: dict | None = None) -> None:
        joints = None
        self.pose_seen = pose is not None
        if pose is not None:
            self.sides = screen_sides(pose, self.sides)
            joints = {name: pose["arms"][side] for name, side in self.sides.items()}
            self.shoulders = {name: j[0] for name, j in joints.items()}
            if pose["shoulder"] > 0:
                self.shoulder = pose["shoulder"] if self.shoulder <= 0 else 0.9 * self.shoulder + 0.1 * pose["shoulder"]
        else:
            self.shoulders = None
            if hands and self.shoulder <= 0:
                palm = float(np.linalg.norm(hands[0][1][9] - hands[0][1][0]))
                self.shoulder = max(palm * 3.3, 50.0)
        shoulder = self.shoulder if self.shoulder > 0 else 300.0

        matched = self.match_hands(t, hands, joints, shoulder)
        if pose is None:
            # no body: keep the shoulder estimate going from hand size
            for pts in matched.values():
                if pts is not None:
                    palm = float(np.linalg.norm(pts[9] - pts[0]))
                    self.shoulder = 0.95 * self.shoulder + 0.05 * palm * 3.3
        for name, arm in self.arms.items():
            arm.update(t, matched[name], joints[name] if joints else None, shoulder)

        self.detect(t)
        self.pops = [p for p in self.pops if p.alive(t)]

    # -- game logic ----------------------------------------------------------
    def detect(self, t: float) -> None:
        score, direction, speed = swing_score(self.arms["Left"].vel, self.arms["Right"].vel)
        self.swing = score
        # ready again once the swing slows down, or as soon as it swings back the other way
        if not self.armed and (score < self.threshold * REARM_RATIO or (direction and direction != self.last_dir)):
            self.armed = True
        if self.armed and score >= self.threshold and t - self.last_fire >= COOLDOWN:
            self.armed = False
            self.last_fire = t
            self.last_dir = direction
            self.on_swing(t, direction, speed)
        self.check_full_dab(t)

    def lead_wrist(self, direction: int):
        """The wrist furthest along in the swing direction."""
        wrists = [a.pos for a in self.arms.values() if a.pos is not None]
        if not wrists:
            return None
        return max(wrists, key=lambda p: p[0] * direction)

    def on_swing(self, t: float, direction: int, speed: float) -> None:
        self.best = max(self.best, speed)
        self.half += 1
        self.sounds.play_huss()
        side = "right" if direction > 0 else "left"
        self.log(t, f"HALF DAB! {side} swipe  /  {speed:.1f} shoulders/s  /  ~{speed * SHOULDER_M:.1f} m/s")
        lead = self.lead_wrist(direction)
        shoulder = self.shoulder if self.shoulder > 0 else 300.0
        if lead is not None:
            self.spawn_pop(lead[0] + direction * 0.35 * shoulder, lead[1] - 0.15 * shoulder, direction, t)
        self.last_swing = Swing(t, direction)

    def is_dab_pose(self, direction: int) -> bool:
        """One arm out to the swing side and up, the other folded across the body near the face."""
        if not self.shoulders or any(s is None for s in self.shoulders.values()):
            return False
        out_name = "Right" if direction > 0 else "Left"
        fold_name = "Left" if direction > 0 else "Right"
        out_w, fold_w = self.arms[out_name].pos, self.arms[fold_name].pos
        if out_w is None or fold_w is None:
            return False
        out_s, fold_s = self.shoulders[out_name], self.shoulders[fold_name]
        width = abs(out_s[0] - fold_s[0])
        mid_x = (out_s[0] + fold_s[0]) / 2
        arm_out_and_up = (out_w[0] - out_s[0]) * direction > 0.3 * width and out_w[1] < out_s[1]
        arm_across = (fold_w[0] - mid_x) * direction > 0 and fold_w[1] < fold_s[1] + 0.4 * width
        return arm_out_and_up and arm_across

    def check_full_dab(self, t: float) -> None:
        swing = self.last_swing
        if swing is None or swing.counted_full or t - swing.t > DAB_WINDOW:
            return
        if self.is_dab_pose(swing.direction):
            swing.counted_full = True
            self.half = max(0, self.half - 1)
            self.dabs += 1
            self.sounds.play_triple()
            self.log(t, "FULL DAB!!")
            xs = [a.pos for a in self.arms.values() if a.pos is not None]
            mx, my = np.mean(xs, axis=0)
            self.spawn_pop(mx, my, swing.direction, t, big=True)

    def spawn_pop(self, x, y, direction, t, big=False) -> None:
        color = random.choice([c for c in POP_COLORS if c != self.last_color])
        self.last_color = color
        size = random.uniform(4.2, 4.8) if big else random.uniform(2.0, 2.9)
        angle = random.uniform(-8, 8) if big else random.uniform(-18, 18)
        bgr, alpha = make_sprite("HUSS", color, size, angle)
        # keep the whole word on screen
        h, w = alpha.shape
        x = min(max(x, w * 0.5 + 8), DISPLAY_WIDTH - w * 0.5 - 8)
        y = min(max(y, h * 0.5 + 8), self.frame_h - h * 0.5 - 8)
        speed = 120 if big else 260
        self.pops.append(Pop(bgr, alpha, x, y, direction * speed, -40, t,
                             life=POP_LIFE * (1.4 if big else 1.0)))

    def log(self, t: float, text: str) -> None:
        self.events.append((t, text))
        if self.verbose:
            print(text, flush=True)

    def reset(self) -> None:
        self.dabs = self.half = 0
        self.best = 0.0

    # -- drawing -----------------------------------------------------------
    def draw(self, frame, t: float, dt: float, fps: float) -> None:
        h, w = frame.shape[:2]
        meter_max = self.threshold * 2
        self.meter = max(self.swing, self.meter - meter_max * 1.8 * dt)
        for arm in self.arms.values():
            draw_arm(frame, arm, t, self.show_landmarks)
        for pop in self.pops:
            pop.draw(frame, t)

        m = 16
        _, lh = label(frame, "DAB TRACKING", m, m, MINT)
        label(frame, f"DABS {self.dabs:02d}  /  HALF {self.half:02d}  /  BEST {self.best:.1f} SHOULDERS/S",
              m, m + lh + 8, AMBER)
        label(frame, f"{fps:.1f}", w - m, m, MINT, anchor="tr")

        meter_w, meter_h = 300, 24
        my = h - m - meter_h
        label(frame, "WRIST SPEED", m, my - 6, MINT, scale=0.42, pad=7, anchor="bl")
        draw_meter(frame, m, my, meter_w, meter_h, self.meter, self.threshold, meter_max)

        tracked = sum(arm.pos is not None for arm in self.arms.values())
        if tracked == 2:
            status = ["READY"]
        elif not self.pose_seen and tracked == 0:
            status = ["SIT BACK: SHOULDERS + ARMS IN VIEW"]
        else:
            status = ["SHOW BOTH ARMS"]
        if self.sounds.muted:
            status.append("MUTED")
        status.append(f"SWING {self.threshold:g}")
        status.append("Q TO EXIT")
        label(frame, "  /  ".join(status), m + meter_w + 10, h - m, MINT, scale=0.45, pad=7, anchor="bl")


def ensure_model(path: Path, url: str, what: str) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the MediaPipe {what} to {path} ...")
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"Could not download the {what} ({exc}).\n"
            f"Download it yourself from\n  {url}\nand save it as\n  {path}"
        ) from exc


def open_source(source: str):
    if source.isdigit():
        index = int(source)
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else None
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # don't queue up old frames
        is_file = False
    else:
        cap = cv2.VideoCapture(source)
        is_file = True
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {source!r}. Try --camera 1")
    return cap, is_file


class LatestFrame:
    """Reads the camera on its own thread and keeps only the newest frame.

    Otherwise frames pile up in the camera's buffer whenever a frame takes a
    little long to process, and we end up reacting to video from the past.
    """

    def __init__(self, cap):
        self.cap = cap
        self.cond = threading.Condition()
        self.frame = None
        self.stamp = 0.0
        self.seq = 0
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            stamp = time.perf_counter()
            with self.cond:
                if ok:
                    self.frame, self.stamp = frame, stamp
                    self.seq += 1
                else:
                    self.running = False
                self.cond.notify_all()

    def read(self, last_seq: int, timeout: float = 2.0):
        """Wait for a frame newer than last_seq -> (ok, frame, capture time, seq)."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.running, timeout)
            if self.seq == last_seq:
                return False, None, 0.0, last_seq
            return True, self.frame, self.stamp, self.seq

    def stop(self) -> None:
        self.running = False
        self.thread.join(timeout=2)


def parse_args():
    ap = argparse.ArgumentParser(description="Swing your arms side to side at the webcam. HUSS.")
    ap.add_argument("--camera", default="0", help="camera index (default 0) or a video file path")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help=f"swing speed in shoulder widths/s that counts (default {DEFAULT_THRESHOLD})")
    ap.add_argument("--no-mirror", action="store_true", help="don't flip the image like a mirror")
    ap.add_argument("--mute", action="store_true", help="start muted")
    ap.add_argument("--record", metavar="OUT.mp4", help="also save what you see to a video file (no sound)")
    ap.add_argument("--headless", action="store_true", help="no window (for processing a video file)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ensure_model(MODEL_PATH, MODEL_URL, "hand model (~7.5 MB)")
    ensure_model(POSE_MODEL_PATH, POSE_MODEL_URL, "body pose model (~5.5 MB)")

    sounds = SoundBoard()
    sounds.muted = args.mute
    print(f"Loaded {len(sounds.hits)} sounds from {SOUNDS_DIR}")

    cap, is_file = open_source(args.camera)
    file_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ))
    pose_landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    ))
    # runs alongside the hand tracker, so it costs ~4 ms a frame instead of ~17
    pose_worker = ThreadPoolExecutor(max_workers=1)
    tracker = DabTracker(sounds, args.threshold)

    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    writer = None
    fps = 0.0
    t0 = time.perf_counter()
    last_wall = t0
    last_t = 0.0
    last_ms = -1
    frame_no = 0
    grabber = None if is_file else LatestFrame(cap)
    seq = 0
    print("Sit back so your shoulders and arms are in view, then swing your arms side to side. q to quit.")

    try:
        while True:
            if grabber is None:
                ok, frame = cap.read()
                stamp = 0.0
            else:
                ok, frame, stamp, seq = grabber.read(seq)
            if not ok:
                if not is_file:
                    print("Lost the camera feed.")
                break
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            fh, fw = frame.shape[:2]
            if fw != DISPLAY_WIDTH:
                frame = cv2.resize(frame, (DISPLAY_WIDTH, round(fh * DISPLAY_WIDTH / fw)))
            h, w = frame.shape[:2]
            tracker.frame_h = h

            # time the frame was taken (video files run on their own clock)
            t = frame_no / file_fps if is_file else stamp - t0
            frame_no += 1
            ms = max(int(t * 1000), last_ms + 1)
            last_ms = ms

            small = cv2.resize(frame, (DETECT_WIDTH, round(h * DETECT_WIDTH / w)))
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            pose_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_job = pose_worker.submit(pose_landmarker.detect_for_video, pose_image, ms)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
            pose = read_pose(pose_job.result(), w, h)
            tracker.step(t, read_hands(result, w, h), pose)

            now = time.perf_counter()
            wall_dt = max(now - last_wall, 1e-6)
            last_wall = now
            fps = 1 / wall_dt if fps == 0 else 0.9 * fps + 0.1 / wall_dt
            tracker.draw(frame, t, max(t - last_t, 1e-3), fps)
            last_t = t

            if args.record:
                if writer is None:
                    out_fps = file_fps if is_file else 30.0
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                writer.write(frame)

            if args.headless:
                continue
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                sounds.muted = not sounds.muted
            elif key == ord("r"):
                tracker.reset()
            elif key == ord("["):
                tracker.threshold = max(0.5, tracker.threshold - 0.25)
            elif key == ord("]"):
                tracker.threshold += 0.25
            elif key == ord("l"):
                tracker.show_landmarks = not tracker.show_landmarks
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if grabber is not None:
            grabber.stop()
        cap.release()
        if writer is not None:
            writer.release()
        landmarker.close()
        pose_worker.shutdown(wait=True)
        pose_landmarker.close()
        sounds.close()
        cv2.destroyAllWindows()
        print(f"Done: {tracker.dabs} dabs, {tracker.half} half dabs, best {tracker.best:.1f} shoulders/s")


if __name__ == "__main__":
    main()
