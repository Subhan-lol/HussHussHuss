// Dab Tracking in the browser: swing both arms side to side and it goes HUSS.
//
// A port of dab_tracking.py with the same detection and the same settings.
// Everything runs on the visitor's own device; the camera video never leaves it.
//
// Test with a video file instead of the camera:  index.html?video=clip.mp4&mirror=0
// (add &step=1 to track every frame of it, however slow the machine).
import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm";
const HAND_MODEL = "models/hand_landmarker.task";
const POSE_MODEL = "models/pose_landmarker_lite.task";
const HUSS_FILES = [1, 2, 3, 4, 5, 6].map((i) => `sounds/huss_${i}.wav`);

const DISPLAY_WIDTH = 1280; // the picture is drawn at this width, then scaled to fit the window

// --- colours ------------------------------------------------------------------
const MINT = "#5ae196";
const LAVENDER = "#b996fa";
const AMBER = "#ffbe28";
const WHITE = "#eeeeee";
const BORDER = "#4b4b4b";
const PANEL = "rgba(24, 24, 24, 0.72)";
const HAND_COLORS = { Left: MINT, Right: LAVENDER };
const POP_COLORS = ["#5aebaa", "#ff5f5f", "#af87ff", "#ffc828", "#78f05a", "#50b4ff", "#ff6ec8"];
const HUD_FONT = 'ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace';
const POP_FONT = '"Lilita One", "Arial Black", Impact, sans-serif';

// --- swing detection (same numbers as dab_tracking.py, tuned on the sample video) ---
const DEFAULT_THRESHOLD = 1.5; // shoulder widths/s both wrists must swing sideways at
const SWING_WINDOW = 0.15;     // s of wrist history a swing speed is measured over
const SIDEWAYS = 0.7;          // a swing is sideways if |dx| >= SIDEWAYS * |dy|
const REARM_RATIO = 0.5;       // the swing has to slow below threshold * this before the next one
const COOLDOWN = 0.25;         // s between two huss
const MAX_GAP = 0.25;          // s without seeing a wrist before its history is dropped
const MAX_JUMP = 1.2;          // shoulder widths between two frames: more is a tracking glitch
const MATCH = 0.6;             // a hand belongs to an arm if its wrist is this close (shoulder widths)
const COAST = 0.4;             // s to keep a hand's box on screen, following the arm, after a blur
const DAB_WINDOW = 0.45;       // s after a swing to hit the dab pose for a full DAB
const SHOULDER_M = 0.33;       // metres between the shoulder points, for the m/s readout
const POP_LIFE = 0.75;         // s a HUSS stays on screen
const ROUND_SECONDS = 30;      // length of a round started with the Play button

const SIDES = ["Left", "Right"];
const POSE_ARMS = { Left: [11, 13, 15], Right: [12, 14, 16] }; // shoulder, elbow, wrist
const POSE_MIN_VISIBILITY = 0.5;
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15],
  [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const sign = (v) => (v > 0) - (v < 0);
const rand = (a, b) => a + Math.random() * (b - a);
const fmt = (v) => String(+v.toFixed(2)); // 1.5, 1.25

function bounds(pts) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of pts) {
    x0 = Math.min(x0, x); y0 = Math.min(y0, y);
    x1 = Math.max(x1, x); y1 = Math.max(y1, y);
  }
  return [x0, y0, x1, y1];
}

// =============================================================================
// reading MediaPipe results (x is flipped when the picture is shown as a mirror)
// =============================================================================
function readHands(result, W, H, mirror) {
  return (result.landmarks || []).map((lms) =>
    lms.map((p) => [mirror ? (1 - p.x) * W : p.x * W, p.y * H]));
}

function readPose(result, W, H, mirror) {
  const lms = result.landmarks && result.landmarks[0];
  if (!lms) return null;
  // some builds report every visibility as 0; then ignore it
  const visKnown = lms.some((p) => (p.visibility || 0) > 0);
  const point = (i) => {
    const p = lms[i];
    const x = mirror ? (1 - p.x) * W : p.x * W;
    const y = p.y * H;
    if ((visKnown && p.visibility < POSE_MIN_VISIBILITY) || x < 0 || x >= W || y < 0 || y >= H) return null;
    return [x, y];
  };
  const arms = {};
  for (const side of SIDES) arms[side] = POSE_ARMS[side].map(point);
  const ls = arms.Left[0], rs = arms.Right[0];
  return { arms, shoulder: ls && rs ? dist(ls, rs) : 0 };
}

// =============================================================================
// arms
// =============================================================================
// One arm: where its wrist is and how fast it's swinging. The wrist comes from
// the hand tracker when it can see the hand, and from body pose when it can't
// (a fast hand is just a blur). `offset` remembers the difference between the
// two so the position doesn't jump when it switches.
class Arm {
  constructor(name) {
    this.name = name;       // which side of the screen its shoulder is on
    this.history = [];      // [t, x, y]
    this.pos = null;
    this.vel = null;        // [vx, vy] in shoulder widths/s
    this.lastSeen = -1;
    this.offset = [0, 0];
    this.pts = null;        // hand landmarks this frame, if the hand tracker sees the hand
    this.joints = null;     // body pose [shoulder, elbow, wrist] this frame
    this.box = null;        // last hand box, relative to the wrist
    this.boxT = -10;
  }

  update(t, handPts, joints, shoulder) {
    this.pts = handPts;
    this.joints = joints;
    const poseWrist = joints && joints[2] ? joints[2] : null;
    let pos = null;
    if (handPts) {
      pos = handPts[0].slice();
      if (poseWrist && dist(pos, poseWrist) < MATCH * shoulder) {
        this.offset = [
          0.7 * this.offset[0] + 0.3 * (pos[0] - poseWrist[0]),
          0.7 * this.offset[1] + 0.3 * (pos[1] - poseWrist[1]),
        ];
      }
      const [x0, y0, x1, y1] = bounds(handPts);
      const pad = 0.12 * Math.max(x1 - x0, y1 - y0);
      this.box = [x0 - pad - pos[0], y0 - pad - pos[1], x1 + pad - pos[0], y1 + pad - pos[1]];
      this.boxT = t;
    } else if (poseWrist) {
      pos = [poseWrist[0] + this.offset[0], poseWrist[1] + this.offset[1]];
    }

    if (!pos) {
      this.pos = this.vel = null;
      if (t - this.lastSeen > MAX_GAP) this.history = [];
      return;
    }
    const last = this.history[this.history.length - 1];
    if (last && (t - this.lastSeen > MAX_GAP || Math.hypot(pos[0] - last[1], pos[1] - last[2]) / shoulder > MAX_JUMP)) {
      this.history = [];
    }
    this.history.push([t, pos[0], pos[1]]);
    if (this.history.length > 48) this.history.shift();
    this.pos = pos;
    this.lastSeen = t;

    this.vel = null;
    for (const [ts, x, y] of this.history) { // oldest sample still inside the window
      if (t - ts <= SWING_WINDOW + 1e-6) {
        if (t - ts >= 0.05) this.vel = [(pos[0] - x) / shoulder / (t - ts), (pos[1] - y) / shoulder / (t - ts)];
        break;
      }
    }
  }
}

const sideways = (v) => v && Math.abs(v[0]) > 0 && Math.abs(v[0]) >= SIDEWAYS * Math.abs(v[1]);

// Both arms swinging sideways the same way -> [score, direction, speed].
// score is the slower wrist (so one arm alone scores 0), direction +1 right / -1 left,
// speed the faster wrist, for the readout.
function swingScore(va, vb) {
  if (sideways(va) && sideways(vb) && sign(va[0]) === sign(vb[0])) {
    return [Math.min(Math.abs(va[0]), Math.abs(vb[0])), sign(va[0]), Math.max(Math.abs(va[0]), Math.abs(vb[0]))];
  }
  return [0, 0, 0];
}

// Pose names arms by the body; we name them by screen side. -> {screen side: pose side}
function screenSides(pose, last) {
  const ls = pose.arms.Left[0], rs = pose.arms.Right[0];
  if (ls && rs) return ls[0] < rs[0] ? { Left: "Left", Right: "Right" } : { Left: "Right", Right: "Left" };
  return last;
}

// =============================================================================
// sound
// =============================================================================
class SoundBoard {
  constructor() {
    this.ctx = null;
    this.hits = [];
    this.muted = false;
    this.last = -1;
  }

  async load() {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    this.ctx = new Ctx({ latencyHint: "interactive" });
    this.out = this.ctx.createGain();
    this.out.gain.value = 0.9;
    this.out.connect(this.ctx.destination);
    const decode = async (url) => {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${url}: ${res.status}`);
      return this.ctx.decodeAudioData(await res.arrayBuffer());
    };
    this.hits = await Promise.all(HUSS_FILES.map(decode));
  }

  resume() {
    if (this.ctx && this.ctx.state !== "running") this.ctx.resume();
  }

  play(buffer) {
    if (!buffer || this.muted || !this.ctx) return;
    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.out);
    src.start();
  }

  playHuss() { // a random hit, never the same one twice in a row
    if (!this.hits.length) return;
    const choices = this.hits.map((_, i) => i).filter((i) => i !== this.last);
    this.last = choices[Math.floor(Math.random() * choices.length)];
    this.play(this.hits[this.last]);
  }
}

// =============================================================================
// HUSS pops
// =============================================================================
function rgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
const shade = (hex, k) => `rgb(${rgb(hex).map((c) => Math.round(c * k)).join(",")})`;
const tint = (hex, k) => `rgb(${rgb(hex).map((c) => Math.round(c + (255 - c) * k)).join(",")})`;

// Chunky outlined text with a drop shadow, drawn once onto its own canvas.
function makeSprite(text, color, size) {
  const font = `${size}px ${POP_FONT}`;
  const probe = document.createElement("canvas").getContext("2d");
  probe.font = font;
  const outline = Math.max(6, Math.round(size * 0.17));
  const shadow = Math.max(3, Math.round(size * 0.06));
  const pad = outline + shadow + 6;
  const w = Math.ceil(probe.measureText(text).width + pad * 2);
  const h = Math.ceil(size * 1.15 + pad * 2);
  const canvas = () => {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const g = c.getContext("2d");
    Object.assign(g, { font, textAlign: "center", textBaseline: "middle", lineJoin: "round", lineWidth: outline });
    return [c, g];
  };
  const [silhouette, s] = canvas();
  s.strokeStyle = s.fillStyle = "#000";
  s.strokeText(text, w / 2, h / 2);
  s.fillText(text, w / 2, h / 2);

  const [c, g] = canvas();
  g.globalAlpha = 0.45;
  g.drawImage(silhouette, shadow, shadow);
  g.globalAlpha = 1;
  g.strokeStyle = shade(color, 0.32);
  g.strokeText(text, w / 2, h / 2);
  const grad = g.createLinearGradient(0, h / 2 - size * 0.45, 0, h / 2 + size * 0.35);
  grad.addColorStop(0, tint(color, 0.6));
  grad.addColorStop(0.45, color);
  grad.addColorStop(1, color);
  g.fillStyle = grad;
  g.fillText(text, w / 2, h / 2);
  return c;
}

class Pop {
  constructor(sprite, x, y, vx, vy, angle, born, life) {
    Object.assign(this, { sprite, x, y, vx, vy, angle, born, life });
  }

  alive(t) {
    return t - this.born < this.life;
  }

  draw(ctx, t) {
    const age = t - this.born;
    const p = age / this.life;
    // pop in with an overshoot, settle, then grow a touch while fading
    let scale;
    if (age < 0.08) scale = 0.45 + 0.65 * (age / 0.08);
    else if (age < 0.16) scale = 1.1 - 0.18 * ((age - 0.08) / 0.08);
    else scale = 0.92 + 0.08 * p;
    const opacity = p < 0.55 ? 1 : Math.max(0, 1 - (p - 0.55) / 0.45);
    const drift = (1 - Math.exp(-age * 6)) / 6;
    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.translate(this.x + this.vx * drift, this.y + this.vy * drift);
    ctx.rotate(this.angle);
    ctx.scale(scale, scale);
    ctx.drawImage(this.sprite, -this.sprite.width / 2, -this.sprite.height / 2);
    ctx.restore();
  }
}

// =============================================================================
// HUD
// =============================================================================
function panel(ctx, x, y, w, h, accent) {
  ctx.fillStyle = PANEL;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = BORDER;
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x + 1, y);
  ctx.lineTo(x + 1, y + h);
  ctx.stroke();
}

// Text in a dark box. anchor: tl / tr / bl. Returns [w, h].
function label(ctx, text, x, y, accent, size = 15, pad = 10, anchor = "tl") {
  ctx.font = `${size}px ${HUD_FONT}`;
  const th = Math.round(size * 0.72);
  const w = Math.round(ctx.measureText(text).width + pad * 2);
  const h = th + pad * 2;
  if (anchor === "tr") x -= w;
  else if (anchor === "bl") y -= h;
  panel(ctx, x, y, w, h, accent);
  ctx.fillStyle = WHITE;
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(text, x + pad, y + pad + th);
  return [w, h];
}

function drawBox(ctx, x0, y0, x1, y1, color, name, faint = false) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  const c = Math.max(10, 0.16 * Math.min(x1 - x0, y1 - y0));
  ctx.lineWidth = faint ? 2 : 3;
  ctx.beginPath();
  for (const [cx, cy, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) {
    ctx.moveTo(cx + c * dx, cy);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx, cy + c * dy);
  }
  ctx.stroke();
  ctx.restore();
  label(ctx, name, x0, y0 - 6, color, 14, 8, "bl");
}

function drawArm(ctx, arm, t, showLandmarks) {
  const color = HAND_COLORS[arm.name];
  ctx.lineCap = "round";
  if (showLandmarks && arm.joints) {
    const j = arm.joints;
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    for (const [a, b] of [[0, 1], [1, 2]]) {
      if (j[a] && j[b]) {
        ctx.beginPath();
        ctx.moveTo(...j[a]);
        ctx.lineTo(...j[b]);
        ctx.stroke();
      }
    }
    ctx.fillStyle = WHITE;
    for (const p of j) {
      if (p) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], 5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  if (arm.pts) { // the hand tracker sees the hand
    const [x0, y0, x1, y1] = bounds(arm.pts);
    const pad = 0.12 * Math.max(x1 - x0, y1 - y0);
    drawBox(ctx, x0 - pad, y0 - pad, x1 + pad, y1 + pad, color, arm.name);
    if (showLandmarks) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        ctx.moveTo(...arm.pts[a]);
        ctx.lineTo(...arm.pts[b]);
      }
      ctx.stroke();
      ctx.fillStyle = WHITE;
      for (const p of arm.pts) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  } else if (arm.pos && arm.box && t - arm.boxT <= COAST) { // blurred out: keep its box, carried by the arm
    const [x, y] = arm.pos;
    drawBox(ctx, arm.box[0] + x, arm.box[1] + y, arm.box[2] + x, arm.box[3] + y, color, arm.name, true);
  } else if (arm.pos) {
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(arm.pos[0], arm.pos[1], 22, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(arm.pos[0], arm.pos[1], 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

// Big chunky text (round timer and score), drawn straight onto the picture.
function bigText(ctx, text, x, y, size, color) {
  ctx.save();
  ctx.font = `${size}px ${POP_FONT}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineJoin = "round";
  ctx.lineWidth = Math.max(6, Math.round(size * 0.17));
  const shadow = Math.max(3, Math.round(size * 0.06));
  ctx.strokeStyle = ctx.fillStyle = "rgba(0, 0, 0, 0.45)";
  ctx.strokeText(text, x + shadow, y + shadow);
  ctx.fillText(text, x + shadow, y + shadow);
  ctx.strokeStyle = shade(color, 0.32);
  ctx.strokeText(text, x, y);
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
  ctx.restore();
}

function drawMeter(ctx, x, y, w, h, speed, threshold, meterMax) {
  panel(ctx, x, y, w, h, MINT);
  const inner = w - 12;
  const frac = Math.min(1, speed / meterMax);
  if (frac > 0) {
    ctx.fillStyle = speed >= threshold ? AMBER : MINT;
    ctx.fillRect(x + 6, y + 6, inner * frac, h - 12);
  }
  const mark = x + 6 + inner * Math.min(1, threshold / meterMax);
  ctx.strokeStyle = WHITE;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(mark, y + 3);
  ctx.lineTo(mark, y + h - 3);
  ctx.stroke();
}

// =============================================================================
// the tracker
// =============================================================================
class DabTracker {
  constructor(sounds, threshold, width, height) {
    this.sounds = sounds;
    this.threshold = threshold;
    this.width = width;
    this.height = height;
    this.arms = { Left: new Arm("Left"), Right: new Arm("Right") };
    this.sides = { Left: "Right", Right: "Left" }; // screen side -> pose side (mirrored view)
    this.shoulder = 0;   // shoulder width in px, smoothed
    this.shoulders = null;
    this.poseSeen = false;
    this.pops = [];
    this.dabs = 0;
    this.half = 0;
    this.best = 0;
    this.armed = true;
    this.lastFire = -10;
    this.lastDir = 0;    // direction of the last swing
    this.swing = 0;
    this.meter = 0;
    this.lastSwing = null;
    this.lastColor = null;
    this.showLandmarks = false;
    this.events = [];
    this.roundSeconds = ROUND_SECONDS;
    this.round = null;         // {end, count} while a timed round is on
    this.roundPending = false; // Play was pressed: the round starts on the next frame
    this.result = null;        // {count, t} of the last round
    this.onRoundEnd = null;    // called with the score when a round ends
    this.paused = false;       // no husses (the results card is open)
  }

  startRound() { // Play: count the husses in the next ROUND_SECONDS
    this.roundPending = true;
    this.result = null;
  }

  // Which detected hand belongs to which arm -> {Left: pts|null, Right: pts|null}
  matchHands(t, hands, joints, shoulder) {
    const refs = {};
    for (const name of SIDES) {
      const arm = this.arms[name];
      const wrist = joints && joints[name] ? joints[name][2] : null;
      const last = arm.history[arm.history.length - 1];
      if (wrist) refs[name] = [wrist[0] + arm.offset[0], wrist[1] + arm.offset[1]];
      else if (last && (arm.pos || t - arm.lastSeen <= MAX_GAP)) refs[name] = [last[1], last[2]];
      else refs[name] = null;
    }
    const out = { Left: null, Right: null };
    if (!hands.length) return out;
    if (!refs.Left && !refs.Right) { // nothing to go on yet: the hand on the left of the screen is "Left"
      const ordered = [...hands].sort((a, b) => a[0][0] - b[0][0]);
      if (ordered.length >= 2) {
        out.Left = ordered[0];
        out.Right = ordered[ordered.length - 1];
      } else {
        out[ordered[0][0][0] < this.width / 2 ? "Left" : "Right"] = ordered[0];
      }
      return out;
    }
    const cost = (pts, name) => (refs[name] ? dist(pts[0], refs[name]) / shoulder : 0.5 * MATCH);
    const list = hands.slice(0, 2);
    let best = {};
    let bestKey = [-1, 0];
    const assign = (i, pairing, total) => {
      if (i === list.length) {
        const n = Object.keys(pairing).length;
        if (n > bestKey[0] || (n === bestKey[0] && -total > bestKey[1])) {
          best = { ...pairing };
          bestKey = [n, -total];
        }
        return;
      }
      assign(i + 1, pairing, total); // this hand belongs to neither arm
      for (const name of SIDES) {
        if (pairing[name]) continue;
        const c = cost(list[i], name);
        if (c > MATCH) continue;
        pairing[name] = list[i];
        assign(i + 1, pairing, total + c);
        delete pairing[name];
      }
    };
    assign(0, {}, 0);
    return Object.assign(out, best);
  }

  step(t, hands, pose) {
    let joints = null;
    this.poseSeen = !!pose;
    if (pose) {
      this.sides = screenSides(pose, this.sides);
      joints = { Left: pose.arms[this.sides.Left], Right: pose.arms[this.sides.Right] };
      this.shoulders = { Left: joints.Left[0], Right: joints.Right[0] };
      if (pose.shoulder > 0) {
        this.shoulder = this.shoulder <= 0 ? pose.shoulder : 0.9 * this.shoulder + 0.1 * pose.shoulder;
      }
    } else {
      this.shoulders = null;
      if (hands.length && this.shoulder <= 0) this.shoulder = Math.max(dist(hands[0][9], hands[0][0]) * 3.3, 50);
    }
    const shoulder = this.shoulder > 0 ? this.shoulder : 300;

    const matched = this.matchHands(t, hands, joints, shoulder);
    if (!pose) { // no body: keep the shoulder estimate going from hand size
      for (const pts of Object.values(matched)) {
        if (pts) this.shoulder = 0.95 * this.shoulder + 0.05 * dist(pts[9], pts[0]) * 3.3;
      }
    }
    for (const name of SIDES) this.arms[name].update(t, matched[name], joints ? joints[name] : null, shoulder);

    if (this.roundPending) {
      this.round = { end: t + this.roundSeconds, count: 0 };
      this.roundPending = false;
    } else if (this.round && t >= this.round.end) {
      this.result = { count: this.round.count, t };
      this.round = null;
      if (this.onRoundEnd) this.onRoundEnd(this.result.count);
    }
    this.detect(t);
    this.pops = this.pops.filter((p) => p.alive(t));
  }

  detect(t) {
    const [score, direction, speed] = swingScore(this.arms.Left.vel, this.arms.Right.vel);
    this.swing = score;
    // ready again once the swing slows down, or as soon as it swings back the other way
    if (!this.armed && (score < this.threshold * REARM_RATIO || (direction && direction !== this.lastDir))) this.armed = true;
    if (this.armed && !this.paused && score >= this.threshold && t - this.lastFire >= COOLDOWN) {
      this.armed = false;
      this.lastFire = t;
      this.lastDir = direction;
      this.onSwing(t, direction, speed);
    }
    this.checkFullDab(t);
  }

  leadWrist(direction) { // the wrist furthest along in the swing direction
    const wrists = SIDES.map((n) => this.arms[n].pos).filter(Boolean);
    if (!wrists.length) return null;
    return wrists.reduce((a, b) => (b[0] * direction > a[0] * direction ? b : a));
  }

  onSwing(t, direction, speed) {
    this.best = Math.max(this.best, speed);
    this.half += 1;
    if (this.round) this.round.count += 1;
    this.sounds.playHuss();
    const side = direction > 0 ? "right" : "left";
    this.log(t, `HALF DAB! ${side} swipe  /  ${speed.toFixed(1)} shoulders/s  /  ~${(speed * SHOULDER_M).toFixed(1)} m/s`);
    const lead = this.leadWrist(direction);
    const shoulder = this.shoulder > 0 ? this.shoulder : 300;
    if (lead) this.spawnPop(lead[0] + direction * 0.35 * shoulder, lead[1] - 0.15 * shoulder, direction, t);
    this.lastSwing = { t, direction, countedFull: false };
  }

  // one arm out to the swing side and up, the other folded across the body near the face
  isDabPose(direction) {
    const s = this.shoulders;
    if (!s || !s.Left || !s.Right) return false;
    const outName = direction > 0 ? "Right" : "Left";
    const foldName = direction > 0 ? "Left" : "Right";
    const outW = this.arms[outName].pos, foldW = this.arms[foldName].pos;
    if (!outW || !foldW) return false;
    const outS = s[outName], foldS = s[foldName];
    const width = Math.abs(outS[0] - foldS[0]);
    const midX = (outS[0] + foldS[0]) / 2;
    const armOutAndUp = (outW[0] - outS[0]) * direction > 0.3 * width && outW[1] < outS[1];
    const armAcross = (foldW[0] - midX) * direction > 0 && foldW[1] < foldS[1] + 0.4 * width;
    return armOutAndUp && armAcross;
  }

  checkFullDab(t) {
    const swing = this.lastSwing;
    if (!swing || swing.countedFull || t - swing.t > DAB_WINDOW) return;
    if (!this.isDabPose(swing.direction)) return;
    swing.countedFull = true;
    this.half = Math.max(0, this.half - 1);
    this.dabs += 1;
    this.log(t, "FULL DAB!!");
    const ps = SIDES.map((n) => this.arms[n].pos).filter(Boolean);
    const mx = ps.reduce((a, p) => a + p[0], 0) / ps.length;
    const my = ps.reduce((a, p) => a + p[1], 0) / ps.length;
    this.spawnPop(mx, my, swing.direction, t, true);
  }

  spawnPop(x, y, direction, t, big = false) {
    const color = POP_COLORS.filter((c) => c !== this.lastColor)[Math.floor(Math.random() * (POP_COLORS.length - 1))];
    this.lastColor = color;
    const sprite = makeSprite("HUSS", color, Math.round(big ? rand(125, 145) : rand(62, 86)));
    const angle = (big ? rand(-8, 8) : rand(-18, 18)) * (Math.PI / 180);
    // keep the whole word on screen
    const hw = sprite.width * 0.55, hh = sprite.height * 0.55;
    x = Math.min(Math.max(x, hw + 8), this.width - hw - 8);
    y = Math.min(Math.max(y, hh + 8), this.height - hh - 8);
    const speed = big ? 120 : 260;
    this.pops.push(new Pop(sprite, x, y, direction * speed, -40, angle, t, POP_LIFE * (big ? 1.4 : 1)));
  }

  log(t, text) {
    this.events.push([t, text]);
    console.log(text);
  }

  reset() {
    this.dabs = this.half = 0;
    this.best = 0;
  }

  draw(ctx, t, dt, fps) {
    const W = this.width, H = this.height;
    const meterMax = this.threshold * 2;
    this.meter = Math.max(this.swing, this.meter - meterMax * 1.8 * dt);
    for (const name of SIDES) drawArm(ctx, this.arms[name], t, this.showLandmarks);
    for (const pop of this.pops) pop.draw(ctx, t);

    if (this.round) { // seconds left and husses so far, big enough to read from across the room
      const secs = Math.ceil(Math.max(0, this.round.end - t));
      bigText(ctx, String(secs), W / 2, 165, 96, secs <= 5 ? AMBER : WHITE); // below the button row
      bigText(ctx, `${this.round.count} HUSS`, W / 2, 245, 48, MINT);
    }

    const m = 16;
    const [, lh] = label(ctx, "DAB TRACKING", m, m, MINT);
    label(ctx, `DABS ${String(this.dabs).padStart(2, "0")}  /  HALF ${String(this.half).padStart(2, "0")}  /  BEST ${this.best.toFixed(1)} SHOULDERS/S`,
      m, m + lh + 8, AMBER);
    label(ctx, fps.toFixed(1), W - m, m, MINT, 15, 10, "tr");

    const meterW = 300, meterH = 24;
    const my = H - m - meterH;
    label(ctx, "WRIST SPEED", m, my - 6, MINT, 13, 7, "bl");
    drawMeter(ctx, m, my, meterW, meterH, this.meter, this.threshold, meterMax);

    const tracked = SIDES.filter((n) => this.arms[n].pos).length;
    const status = [tracked === 2 ? "READY" : !this.poseSeen && tracked === 0 ? "SIT BACK: SHOULDERS + ARMS IN VIEW" : "SHOW BOTH ARMS"];
    if (this.sounds.muted) status.push("MUTED");
    status.push(`SWING ${fmt(this.threshold)}`);
    label(ctx, status.join("  /  "), m + meterW + 10, H - m, MINT, 14, 7, "bl");
  }
}

// =============================================================================
// page
// =============================================================================
const params = new URLSearchParams(location.search);
const videoUrl = params.get("video");          // play a clip instead of the camera
const mirror = params.get("mirror") !== "0";   // show the camera like a mirror
const startThreshold = parseFloat(params.get("threshold")) || DEFAULT_THRESHOLD;

const $ = (id) => document.getElementById(id);
const stage = $("stage");
const canvas = $("view");
const ctx = canvas.getContext("2d");
const video = $("video");
const startBtn = $("start");
const errorBox = $("error");
const controls = $("controls");
const muteBtn = $("mute");
const roundBox = $("round");
const playBtn = $("play");
const scoreEl = $("score");
const introBoard = $("intro-board");
const results = $("results");
const finalEl = $("final");
const rankMsg = $("rank-msg");
const submitForm = $("submit-form");
const nameInput = $("name");
const submitBtn = $("submit");
const boardEl = $("board");

const sounds = new SoundBoard();
let hand = null;
let pose = null;
let tracker = null;

function showError(text) {
  errorBox.textContent = text;
  startBtn.disabled = false;
  startBtn.textContent = "Try again";
}

async function createLandmarkers() {
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
  const create = async (delegate) => {
    const h = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: HAND_MODEL, delegate },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    try {
      const p = await PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: POSE_MODEL, delegate },
        runningMode: "VIDEO",
        numPoses: 1,
      });
      return [h, p];
    } catch (err) {
      h.close();
      throw err;
    }
  };
  try {
    return await create("GPU");
  } catch (err) {
    console.warn("GPU tracking unavailable, using the CPU:", err);
    return create("CPU");
  }
}

const ready = Promise.all([
  createLandmarkers(),
  sounds.load().catch((err) => console.warn("No sound:", err)),
  document.fonts ? document.fonts.load(`80px ${POP_FONT}`).catch(() => null) : null,
]).then(([landmarkers]) => {
  [hand, pose] = landmarkers;
  startBtn.disabled = false;
  startBtn.textContent = videoUrl ? "Play the clip" : "Start camera";
}).catch((err) => {
  console.error(err);
  errorBox.textContent = `Couldn't load the hand and body trackers (${err.message}). Check your connection and reload.`;
  startBtn.textContent = "Couldn't load";
});

function cameraError(err) {
  switch (err && err.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera access was blocked. Allow the camera for this site (the camera icon in the address bar), then press Try again.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera found. Plug one in, then press Try again.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is busy in another app or tab. Close that, then press Try again.";
    default:
      return `Couldn't start the camera (${err && err.message ? err.message : err}).`;
  }
}

async function start() {
  startBtn.disabled = true;
  startBtn.textContent = "Starting…";
  errorBox.textContent = "";
  sounds.resume(); // browsers only allow sound after a click
  await ready;
  if (!hand) {
    startBtn.textContent = "Couldn't load";
    return;
  }
  try {
    if (videoUrl) {
      video.src = videoUrl;
    } else {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw Object.assign(new Error("this page needs to be opened over https to use the camera"), { name: "Insecure" });
      }
      video.srcObject = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
        audio: false,
      });
    }
    await video.play();
  } catch (err) {
    console.error(err);
    showError(videoUrl ? `Couldn't play ${videoUrl} (${err.message}).` : cameraError(err));
    return;
  }

  const W = DISPLAY_WIDTH;
  const H = Math.round((video.videoHeight / video.videoWidth) * W) || 720;
  canvas.width = W;
  canvas.height = H;
  stage.style.setProperty("--ar", `${W} / ${H}`);
  tracker = new DabTracker(sounds, startThreshold, W, H);
  window.dab = tracker; // handy for poking at it from the console
  stage.classList.add("running");
  controls.hidden = false;
  roundBox.hidden = false;
  tracker.onRoundEnd = (count) => {
    playBtn.disabled = false;
    playBtn.textContent = "▶ Play again";
    scoreEl.textContent = `Last: ${count} huss`;
    showResults(count);
  };
  if (videoUrl && params.get("step") === "1") stepThroughClip();
  else requestAnimationFrame(loop);
}

let lastVideoTime = -1;
let lastMs = -1;
let lastT = 0;
let lastWall = 0;
let fps = 0;

function loop() {
  requestAnimationFrame(loop);
  if (video.readyState < 2 || video.currentTime === lastVideoTime) return; // no new frame yet
  lastVideoTime = video.currentTime;
  const wall = performance.now();
  processFrame(videoUrl ? video.currentTime : wall / 1000, wall); // clips run on their own clock
}

// ?video=clip.mp4&step=1 : go through a clip frame by frame instead of playing it,
// so every frame is tracked even on a slow machine or in a background tab
async function stepThroughClip(fps = 30) {
  video.pause();
  for (let i = 0; i / fps < video.duration; i++) {
    const seeked = new Promise((resolve) => video.addEventListener("seeked", resolve, { once: true }));
    video.currentTime = i / fps;
    await seeked;
    processFrame(i / fps, performance.now());
  }
  video.dispatchEvent(new Event("ended"));
}

function processFrame(t, wall) {
  const ms = Math.max(lastMs + 1, Math.round(t * 1000));
  lastMs = ms;

  const W = canvas.width, H = canvas.height;
  try {
    const hands = readHands(hand.detectForVideo(video, ms), W, H, mirror);
    const poseResult = pose.detectForVideo(video, ms);
    const body = readPose(poseResult, W, H, mirror);
    if (poseResult.close) poseResult.close();
    tracker.step(t, hands, body);
  } catch (err) {
    console.error(err);
  }

  ctx.save();
  if (mirror) {
    ctx.translate(W, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(video, 0, 0, W, H);
  ctx.restore();

  const dtWall = Math.max((wall - lastWall) / 1000, 1e-3);
  lastWall = wall;
  fps = fps === 0 ? 1 / dtWall : 0.9 * fps + 0.1 / dtWall;
  tracker.draw(ctx, t, Math.max(t - lastT, 1e-3), fps);
  lastT = t;
}

video.addEventListener("ended", () => {
  if (tracker) console.log(`Done: ${tracker.dabs} dabs, ${tracker.half} half dabs, best ${tracker.best.toFixed(1)} shoulders/s`);
});

// --- controls ------------------------------------------------------------------
function setMuted(muted) {
  sounds.muted = muted;
  muteBtn.textContent = muted ? "Unmute" : "Mute";
  muteBtn.setAttribute("aria-pressed", String(muted));
}
const easier = () => { if (tracker) tracker.threshold = Math.max(0.5, tracker.threshold - 0.25); };
const harder = () => { if (tracker) tracker.threshold += 0.25; };

startBtn.addEventListener("click", start);
muteBtn.addEventListener("click", () => setMuted(!sounds.muted));
$("easier").addEventListener("click", easier);
$("harder").addEventListener("click", harder);
$("reset").addEventListener("click", () => tracker && tracker.reset());
$("skeleton").addEventListener("click", () => { if (tracker) tracker.showLandmarks = !tracker.showLandmarks; });
function play() {
  if (!tracker || tracker.round || tracker.roundPending) return;
  closeResults();
  tracker.startRound();
  playBtn.disabled = true;
  playBtn.textContent = "Playing…";
}
playBtn.addEventListener("click", play);

// --- leaderboard -----------------------------------------------------------------
// Firebase loads on its own, so the game still works if it can't be reached.
const leaderboard = import("./leaderboard.js");
const NAME_OK = /^[A-Za-z0-9_.-][A-Za-z0-9 _.-]{0,11}$/; // same as firestore.rules
const NAME_KEY = "huss-name";
const TOP = 10;
let lastScore = 0;
let resultsShown = 0; // goes up each time the card opens, so a slow answer can't land on a newer one

const timeout = (promise, ms = 10000) => Promise.race([
  promise,
  new Promise((_, reject) => setTimeout(() => reject(new Error("timed out")), ms)),
]);

function note(list, text) {
  const li = document.createElement("li");
  li.className = "note";
  li.textContent = text;
  list.replaceChildren(li);
}

function renderBoard(list, top, youId = null) {
  if (!top.length) return note(list, "No scores yet. Be the first.");
  list.replaceChildren(...top.map((row, i) => {
    const li = document.createElement("li");
    if (row.id === youId) li.className = "you";
    for (const [cls, text] of [["rank", `${i + 1}.`], ["who", row.name], ["pts", row.score]]) {
      const span = document.createElement("span");
      span.className = cls;
      span.textContent = text;
      li.append(span);
    }
    return li;
  }));
}

// Fetch the top 10 and show it in `list`. -> the rows, or null if it can't be reached.
async function loadBoard(list, youId = null) {
  try {
    const top = await timeout(leaderboard.then((lb) => lb.topScores()));
    renderBoard(list, top, youId);
    return top;
  } catch (err) {
    console.warn("Leaderboard unavailable:", err);
    note(list, "Leaderboard unavailable right now.");
    return null;
  }
}

const makesTop = (top, score) => score >= 1 && (top.length < TOP || score > top[top.length - 1].score);

async function showResults(count) {
  const shown = ++resultsShown;
  lastScore = count;
  finalEl.textContent = count;
  submitForm.hidden = true;
  rankMsg.textContent = count > 0 ? "Checking the leaderboard…" : "No husses that time. Swing both arms the same way, side to side.";
  note(boardEl, "Loading…");
  results.hidden = false;
  if (tracker) tracker.paused = true;
  $("again").focus();

  const top = await loadBoard(boardEl);
  if (shown !== resultsShown || results.hidden) return;
  if (count < 1) return;
  if (!top) {
    rankMsg.textContent = "The leaderboard can't be reached right now, so this score can't be saved.";
  } else if (makesTop(top, count)) {
    rankMsg.textContent = "That's a top 10 score! Put your name on the board.";
    nameInput.value = localStorage.getItem(NAME_KEY) || "";
    submitForm.hidden = false;
    if (!matchMedia("(pointer: coarse)").matches) nameInput.focus(); // no surprise keyboard on phones
  } else {
    rankMsg.textContent = `The top 10 starts at ${top[top.length - 1].score}. Get ${top[top.length - 1].score + 1} to make it.`;
  }
}

function closeResults() {
  results.hidden = true;
  resultsShown += 1;
  if (tracker) tracker.paused = false;
}

submitForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = nameInput.value.replace(/\s+/g, " ").trim();
  if (!NAME_OK.test(name)) {
    rankMsg.textContent = "Names are up to 12 letters, numbers, spaces, or _ . -";
    nameInput.focus();
    return;
  }
  const shown = resultsShown;
  const score = lastScore;
  submitBtn.disabled = true;
  submitBtn.textContent = "Saving…";
  try {
    const id = await timeout(leaderboard.then((lb) => lb.submitScore(name, score)));
    try { localStorage.setItem(NAME_KEY, name); } catch { /* private mode */ }
    loadBoard(introBoard, id);
    if (shown !== resultsShown) return;
    submitForm.hidden = true;
    rankMsg.textContent = "Saved!";
    const top = await loadBoard(boardEl, id);
    const rank = top ? top.findIndex((row) => row.id === id) + 1 : 0;
    if (rank && shown === resultsShown) rankMsg.textContent = `Saved! You're #${rank} on the board.`;
  } catch (err) {
    console.error("Couldn't save the score:", err);
    if (shown === resultsShown) rankMsg.textContent = "Couldn't save your score. Check your connection and try again.";
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Submit";
  }
});
$("again").addEventListener("click", play);
$("close").addEventListener("click", closeResults);
loadBoard(introBoard);

addEventListener("keydown", (e) => {
  if (!results.hidden && e.key === "Escape") {
    closeResults();
    e.preventDefault();
    return;
  }
  if (e.target instanceof HTMLInputElement) return; // typing a name
  if (!tracker || e.ctrlKey || e.metaKey || e.altKey) return;
  switch (e.key.toLowerCase()) {
    case "m": setMuted(!sounds.muted); break;
    case "r": tracker.reset(); break;
    case "[": easier(); break;
    case "]": harder(); break;
    case "l": tracker.showLandmarks = !tracker.showLandmarks; break;
    default: return;
  }
  e.preventDefault();
});
