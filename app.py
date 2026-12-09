"""Hand pixelator: the shape between your two thumbs and two index fingers gets an effect.

Open or pinch your fingers to make the shape taller or thinner, and move your
hands apart or together to make it wider or narrower. Pinch both hands shut and
snap them open to shatter the shape and switch to the next effect.

Keys:  1-5 pick effect   space next effect   +/- block size
       v next motion style (shockwave, rain, swarm, still) for effects 1-3
       [ ] less / more solid (translucent)   m Minecraft colors on/off
       r start / stop recording   q quit
"""
import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from recorder import Recorder
from shatter import Debris, SnapDetector

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "hand_landmarker.task")
CLIPS = os.path.join(HERE, "clips")
THUMB_TIP, INDEX_TIP = 4, 8
EMPTY_SECONDS = 0.3  # gap after a shatter before the next effect appears
HOLD_SECONDS = 0.25  # keep the shape this long if a hand drops out, to avoid flicker
DETECT_WIDTH = 640   # hands are tracked on a smaller copy of the frame, for speed

# Approximate average colors (RGB) of common Minecraft blocks.
PALETTE_RGB = np.array([
    (95, 159, 53),    # grass top
    (134, 96, 67),    # dirt
    (125, 125, 125),  # stone
    (84, 84, 84),     # cobblestone
    (194, 178, 128),  # sand
    (162, 130, 78),   # oak planks
    (102, 81, 49),    # log
    (60, 120, 40),    # leaves
    (219, 211, 160),  # sandstone
    (240, 240, 240),  # snow
    (216, 127, 51),   # orange wool
    (178, 76, 216),   # magenta wool
    (102, 153, 216),  # light blue wool
    (229, 229, 51),   # yellow wool
    (127, 204, 25),   # lime wool
    (242, 127, 165),  # pink wool
    (76, 76, 76),     # gray wool
    (153, 153, 153),  # light gray wool
    (76, 127, 153),   # cyan wool
    (127, 63, 178),   # purple wool
    (51, 76, 178),    # blue wool
    (102, 76, 51),    # brown wool
    (102, 127, 51),   # green wool
    (153, 51, 51),    # red wool
    (25, 25, 25),     # black wool / obsidian
    (71, 110, 200),   # water
    (207, 90, 20),    # lava
    (44, 26, 15),     # coal-ish dark
], dtype=np.float32)
PALETTE_BGR = PALETTE_RGB[:, ::-1].copy()


def red_ramp():
    """Lookup table: brightness -> one of 7 reds, near-black to hot pink-white."""
    level = np.round(np.arange(256) / 255 * 6) / 6
    stops = [0, 0.5, 0.8, 1]
    bgr = [np.interp(level, stops, v) for v in
           ([12, 20, 50, 190], [0, 10, 45, 200], [35, 190, 255, 255])]
    return np.stack(bgr, axis=1).astype(np.uint8).reshape(256, 1, 3)


RED = red_ramp()


def snap_to_palette(small_bgr):
    px = small_bgr.reshape(-1, 3).astype(np.float32)
    d = ((px[:, None, :] - PALETTE_BGR[None, :, :]) ** 2).sum(axis=2)
    return PALETTE_BGR[d.argmin(axis=1)].reshape(small_bgr.shape).astype(np.uint8)


def gray3(img):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


class Effects:
    NAMES = ["minecraft", "red pixels", "translucent", "thermal", "glitch"]
    BLOCKY = 3  # the first three are made of blocks, so they can use a motion
    MOTIONS = ["shockwave", "rain", "swarm", "still"]

    def __init__(self):
        self.current = 1
        self.block = 24
        self.snap = True
        self.opacity = 0.75
        self._shade, self._shade_key = None, None
        self.motion = 0
        self.phase = 0.0   # animation clock; runs faster while the hands move
        self.energy = 0.0  # 0 = hands still, 1 = moving fast
        self.center = (0.0, 0.0)
        self._last_pts, self._last_now = None, 0.0
        self.empty_until = 0.0

    def next(self):
        self.current = (self.current + 1) % len(self.NAMES)

    def feel(self, pts, width, now):
        """Speed the animation up with the hands, then let it settle."""
        dt = float(np.clip(now - self._last_now, 0.001, 0.1))
        speed = 0.0
        if self._last_pts is not None:
            speed = float(np.linalg.norm(pts - self._last_pts, axis=2).mean()) / width / dt
        self.energy = max(min(speed / 1.2, 1.0), self.energy * float(np.exp(-dt * 3)))
        self.phase += dt * (1 + 2 * self.energy)
        self.center = tuple(float(v) for v in pts.reshape(-1, 2).mean(axis=0))
        self._last_pts, self._last_now = pts.copy(), now

    def animate(self, x1, y1, cols, rows):
        """Per block: where to sample from (dx, dy), brightness, and size (0..1)."""
        t, e, b = self.phase, self.energy, self.block
        gx, gy = np.meshgrid(np.arange(cols, dtype=np.float32) + x1 // b,
                             np.arange(rows, dtype=np.float32) + y1 // b)
        zero = np.zeros_like(gx)
        name = self.MOTIONS[self.motion]
        if name == "shockwave":  # rings burst out of the middle, shoving blocks outward
            ox, oy = gx + 0.5 - self.center[0] / b, gy + 0.5 - self.center[1] / b
            dist = np.hypot(ox, oy) + 1e-3
            ring = np.maximum(0, np.sin(dist * 0.9 - t * 9)) ** 3
            push = -ring * (1.2 + 2 * e) / dist
            return ox * push, oy * push, 0.75 + 0.85 * ring, 0.62 + 0.38 * ring
        if name == "rain":  # each column streams down at its own speed
            seed = np.abs(np.sin(gx * 12.9898 + 4.1) * 43758.547) % 1
            length = 9 + 8 * seed
            tail = ((t * (14 + 16 * seed) + seed * 50 - gy) % length) / length
            glow = (1 - tail) ** 2
            return zero, -glow * (1 + 2 * e), 0.45 + 1.25 * glow, 0.5 + 0.5 * glow
        # swarm: blocks swirl through each other and pop in size
        reach = 1.3 + 2.5 * e
        dx = np.sin(gy * 0.7 + t * 6) + np.sin((gx + gy) * 0.45 - t * 8)
        dy = np.cos(gx * 0.7 - t * 7) + np.sin((gx - gy) * 0.5 + t * 5)
        pop = 0.5 + 0.5 * np.sin(gx * 2.4 + gy * 3.7 + t * 10)
        return dx * reach, dy * reach, 0.8 + 0.45 * pop, 0.5 + 0.5 * pop

    def resize_blocks(self, big, size):
        """Shrink each block inside its cell, leaving a dark gap around it."""
        b, (rows, cols) = self.block, size.shape
        edge = np.abs((np.arange(b) + 0.5) / b * 2 - 1)
        cell = (np.maximum(edge[:, None], edge[None, :]) * 255).astype(np.uint8)
        limit = cv2.resize((np.clip(size, 0, 1) * 255).astype(np.uint8), (cols * b, rows * b),
                           interpolation=cv2.INTER_NEAREST)
        gaps = cv2.compare(np.tile(cell, (rows, cols)), limit, cv2.CMP_GT)
        cv2.copyTo(cv2.convertScaleAbs(big, alpha=0.22), gaps, big)
        return big

    def shade(self, h, w):
        """Grain and dark block edges, made once per block size and reused."""
        key = (self.block, h, w)
        if key != self._shade_key:
            tex = np.random.default_rng(1).integers(232, 256, (h, w)).astype(np.uint8)
            line = max(1, self.block // 16)
            if self.block >= 8:
                for i in range(line):
                    tex[i::self.block] = 175
                    tex[:, i::self.block] = 175
            self._shade, self._shade_key = cv2.merge([tex] * 3), key
        return self._shade

    def blocks(self, frame, box, recolor):
        """Pixelate a box whose top-left is on the block grid."""
        x1, y1, x2, y2 = box
        b, (h, w) = self.block, (y2 - y1, x2 - x1)
        cols, rows = -(-w // b), -(-h // b)
        src = cv2.copyMakeBorder(frame[y1:y2, x1:x2], 0, rows * b - h, 0, cols * b - w,
                                 cv2.BORDER_REPLICATE)
        small = cv2.resize(src, (cols, rows), interpolation=cv2.INTER_AREA)
        moving = self.MOTIONS[self.motion] != "still"
        if moving:
            dx, dy, light, size = self.animate(x1, y1, cols, rows)
            mx, my = np.meshgrid(np.arange(cols), np.arange(rows))
            small = cv2.remap(small, (mx + dx).astype(np.float32), (my + dy).astype(np.float32),
                              cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
        small = recolor(small)
        if moving:
            small = np.clip(small * light[..., None], 0, 255).astype(np.uint8)
        big = cv2.resize(small, (cols * b, rows * b), interpolation=cv2.INTER_NEAREST)
        if moving:
            big = self.resize_blocks(big, size)
        tex = self.shade(*frame.shape[:2])[y1:y2, x1:x2]
        return cv2.multiply(big[:h, :w], tex, scale=1 / 255)

    def render(self, frame, box, now):
        x1, y1, x2, y2 = box
        region = frame[y1:y2, x1:x2]
        name = self.NAMES[self.current]
        if name == "minecraft":
            return self.blocks(frame, box, snap_to_palette if self.snap else lambda s: s)
        if name == "red pixels":
            return self.blocks(frame, box, lambda s: cv2.LUT(gray3(s), RED))
        if name == "translucent":
            solid = self.blocks(frame, box, lambda s: s)
            return cv2.addWeighted(solid, self.opacity, region, 1 - self.opacity, 0)
        if name == "thermal":
            gray = cv2.GaussianBlur(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), (0, 0), 3)
            return cv2.applyColorMap(cv2.equalizeHist(gray), cv2.COLORMAP_INFERNO)
        # glitch: split the colors apart and jolt random strips sideways
        rng = np.random.default_rng(int(now * 12))
        shift = int(rng.integers(6, 18))
        out = region.copy()
        out[:, :, 2] = np.roll(region[:, :, 2], shift, axis=1)
        out[:, :, 0] = np.roll(region[:, :, 0], -shift, axis=1)
        for _ in range(7):
            y = int(rng.integers(0, len(out)))
            strip = slice(y, y + int(rng.integers(4, 36)))
            out[strip] = np.roll(out[strip], int(rng.integers(-60, 61)), axis=1)
        out[::4] = out[::4] // 2
        return out


class FourPoints:
    """Thumb and index tips of both hands, steadied without adding lag."""

    def __init__(self):
        self.pts, self.seen = None, 0.0  # pts: [hand][thumb, index][x, y]

    def update(self, result, w, h, now):
        if len(result.hand_landmarks) == 2:
            new = np.array([[(lm[i].x * w, lm[i].y * h) for i in (THUMB_TIP, INDEX_TIP)]
                            for lm in result.hand_landmarks], np.float32)
            if self.pts is None:
                self.pts = new
            else:
                # The model may list the hands in either order; keep them matched.
                if np.abs(new[::-1] - self.pts).sum() < np.abs(new - self.pts).sum():
                    new = new[::-1]
                # Slow movement is smoothed; fast movement is followed at once.
                moved = np.linalg.norm(new - self.pts, axis=2, keepdims=True)
                self.pts = self.pts + (new - self.pts) * np.clip(moved / (w * 0.02), 0.35, 1)
            self.seen = now
        elif now - self.seen > HOLD_SECONDS:
            self.pts = None
        return self.pts


def apply_effect(frame, pts, effects, now, debris=None):
    """Draw the effect. Given debris, shatter it and move on to the next effect."""
    h, w = frame.shape[:2]
    effects.feel(pts, w, now)
    corners = np.round(pts.reshape(-1, 2)).astype(np.int32)
    shape = cv2.convexHull(corners)  # stays a clean shape even if a hand is flipped
    x, y, bw, bh = cv2.boundingRect(shape)
    # Start on the block grid so blocks stay put while the shape moves over them.
    b = effects.block
    x1, y1 = max(0, x) // b * b, max(0, y) // b * b
    x2, y2 = min(w, x + bw), min(h, y + bh)
    if x2 - x1 > 1 and y2 - y1 > 1 and (debris or now >= effects.empty_until):
        mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
        cv2.fillConvexPoly(mask, shape - np.array([x1, y1], np.int32), 255)
        image = effects.render(frame, (x1, y1, x2, y2), now)
        if debris:
            debris.burst(image, (x1, y1), shape, b, h)
            effects.next()
            effects.empty_until = now + EMPTY_SECONDS
        else:
            cv2.copyTo(image, mask, frame[y1:y2, x1:x2])
    cv2.polylines(frame, [shape], True, (255, 255, 255), 2, cv2.LINE_AA)
    for p in corners:
        cv2.circle(frame, (int(p[0]), int(p[1])), 7, (0, 255, 255), -1, cv2.LINE_AA)


def draw_status(frame, msg):
    for offset, color in ((1, (0, 0, 0)), (0, (255, 255, 255))):
        cv2.putText(frame, msg, (10 + offset, 24 + offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)


def main():
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL, delegate=BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    ))
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam. Check camera permission for your terminal.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    effects, points = Effects(), FourPoints()
    snap, debris, recorder = SnapDetector(), Debris(), Recorder(CLIPS)
    note, note_until = "", 0.0
    t0, stamp, last, fps = time.monotonic(), -1, 0.0, 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror
            h, w = frame.shape[:2]

            scale = min(1, DETECT_WIDTH / w)
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            now = time.monotonic() - t0
            stamp = max(stamp + 1, int(now * 1000))  # must always increase
            result = landmarker.detect_for_video(image, stamp)
            pts = points.update(result, w, h, now)
            snapped = snap.update(result, now)
            if pts is not None:
                apply_effect(frame, pts, effects, now, debris if snapped else None)
            debris.step(frame, min(now - last, 0.05))
            if recorder.active:
                recorder.add(frame, now)  # before the text, so clips are clean

            fps = fps * 0.9 + 0.1 / max(now - last, 1e-3)
            last = now
            motion = (f" | {effects.MOTIONS[effects.motion]} (v)"
                      if effects.current < effects.BLOCKY else "")
            draw_status(frame, f"{effects.current + 1} {effects.NAMES[effects.current]} (space)"
                               f"{motion} | block {effects.block} | {fps:.0f} fps")
            if recorder.active:
                cv2.circle(frame, (w - 90, 20), 8, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(frame, f"{now - recorder.started:.0f}s", (w - 74, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            elif now < note_until:
                cv2.putText(frame, note, (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("Hand Pixelator", frame)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            elif k == ord(" "):
                effects.next()
            elif ord("1") <= k < ord("1") + len(effects.NAMES):
                effects.current = k - ord("1")
            elif k in (ord("+"), ord("=")):
                effects.block = min(128, effects.block + 4)
            elif k in (ord("-"), ord("_")):
                effects.block = max(4, effects.block - 4)
            elif k == ord("]"):
                effects.opacity = min(1.0, effects.opacity + 0.05)
            elif k == ord("["):
                effects.opacity = max(0.3, effects.opacity - 0.05)
            elif k == ord("r"):
                if recorder.active:
                    note = f"Saved {recorder.stop()}"
                    print(note)
                elif not recorder.start(w, h, now):
                    note = "Could not start recording"
                note_until = now + 4
            elif k == ord("v"):
                effects.motion = (effects.motion + 1) % len(effects.MOTIONS)
            elif k == ord("m"):
                effects.snap = not effects.snap
    finally:
        path = recorder.stop()  # finish the clip even if the app quits mid-recording
        if path:
            print(f"Saved {path}")
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
