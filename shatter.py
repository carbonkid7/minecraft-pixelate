"""Snap both hands open from a pinch and the shape explodes into falling blocks."""
import cv2
import numpy as np

# Thumb-to-index gap as a fraction of palm length
CLOSED, OPEN = 0.35, 0.70
SNAP_SECONDS = 0.45  # must go from closed to open within this, so slow opening is safe
COOLDOWN = 0.8
LIFE = 1.8           # seconds a flying block lasts
GRAVITY = 2.6        # frame heights per second squared


class SnapDetector:
    def __init__(self):
        self.closed_frames, self.closed_at, self.ready_at = 0, None, 0.0

    def update(self, result, now):
        """True on the frame where both hands have just snapped open."""
        if len(result.hand_world_landmarks) != 2:
            return False
        gaps = []
        for lm in result.hand_world_landmarks:
            p = np.array([(lm[i].x, lm[i].y, lm[i].z) for i in (0, 9, 4, 8)])
            gaps.append(np.linalg.norm(p[2] - p[3]) / max(np.linalg.norm(p[0] - p[1]), 1e-6))
        if max(gaps) < CLOSED:
            self.closed_frames += 1
            if self.closed_frames >= 2:
                self.closed_at = now
            return False
        self.closed_frames = 0
        if min(gaps) > OPEN and self.closed_at is not None:
            snapped = now - self.closed_at <= SNAP_SECONDS and now >= self.ready_at
            self.closed_at = None
            if snapped:
                self.ready_at = now + COOLDOWN
            return snapped
        return False


class Debris:
    def __init__(self):
        self.rng = np.random.default_rng()
        self.clear()

    def clear(self):
        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.color = np.zeros((0, 3), np.uint8)
        self.size = np.zeros(0, np.float32)
        self.age = np.zeros(0, np.float32)

    def burst(self, image, origin, shape, block, frame_h):
        """Break image (top-left at origin) into blocks, keeping those inside shape."""
        area = max(cv2.contourArea(shape), 1.0)
        # Aim for 150-600 pieces whatever the shape or block size.
        size = max(6, int(np.clip(block, (area / 600) ** 0.5, (area / 150) ** 0.5)))
        ys, xs = np.mgrid[size // 2:image.shape[0]:size, size // 2:image.shape[1]:size]
        xs, ys = xs.ravel(), ys.ravel()
        pos = np.stack([xs + origin[0], ys + origin[1]], axis=1).astype(np.float32)
        inside = np.array([cv2.pointPolygonTest(shape, (float(x), float(y)), False) >= 0
                           for x, y in pos], bool)
        pos, color = pos[inside], image[ys[inside], xs[inside]]
        n = len(pos)
        if n == 0:
            return
        out = pos - pos.mean(axis=0)
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-3
        vel = out * self.rng.uniform(0.3, 1.3, (n, 1)) + self.rng.normal(0, 0.15, (n, 2))
        vel[:, 1] -= 0.5  # kick upward before falling
        self.pos = np.concatenate([self.pos, pos])
        self.vel = np.concatenate([self.vel, (vel * frame_h).astype(np.float32)])
        self.color = np.concatenate([self.color, color])
        self.size = np.concatenate([self.size, size * self.rng.uniform(0.6, 1.1, n)]).astype(np.float32)
        self.age = np.concatenate([self.age, self.rng.uniform(0, 0.4, n)]).astype(np.float32)

    def step(self, frame, dt):
        """Move every block, bounce it off the floor and walls, and draw it."""
        if len(self.pos) == 0:
            return
        h, w = frame.shape[:2]
        self.age += dt
        self.vel[:, 1] += GRAVITY * h * dt
        self.pos += self.vel * dt
        floor = h - self.size / 2
        hit = (self.pos[:, 1] > floor) & (self.vel[:, 1] > 0)
        self.vel[hit] *= (0.75, -0.55)
        self.pos[:, 1] = np.minimum(self.pos[:, 1], floor)
        side = ((self.pos[:, 0] < 0) & (self.vel[:, 0] < 0)) | ((self.pos[:, 0] > w) & (self.vel[:, 0] > 0))
        self.vel[side, 0] *= -0.6

        alive = self.age < LIFE
        for name in ("pos", "vel", "color", "size", "age"):
            setattr(self, name, getattr(self, name)[alive])
        half = self.size * np.clip((LIFE - self.age) / 0.6, 0, 1) / 2  # shrink away at the end
        a = (self.pos - half[:, None]).astype(int).tolist()
        b = (self.pos + half[:, None]).astype(int).tolist()
        for p, q, c in zip(a, b, self.color.tolist()):
            cv2.rectangle(frame, p, q, c, -1)
            cv2.rectangle(frame, p, q, [v // 2 for v in c], 1)
