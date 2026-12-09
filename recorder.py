"""Saves what the app shows to an .mp4, encoding in the background."""
import os
import queue
import threading
import time

import cv2

FPS = 30


class Recorder:
    def __init__(self, folder):
        self.folder, self.path = folder, None

    @property
    def active(self):
        return self.path is not None

    def start(self, width, height, now):
        """Return True if recording began."""
        os.makedirs(self.folder, exist_ok=True)
        path = os.path.join(self.folder, time.strftime("clip-%Y%m%d-%H%M%S.mp4"))
        for codec in ("avc1", "mp4v"):  # H.264 first: it plays and uploads everywhere
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), FPS, (width, height))
            if writer.isOpened():
                break
        else:
            return False
        self.path, self.started, self.sent = path, now, 0
        self.queue = queue.Queue(maxsize=60)
        self.thread = threading.Thread(target=self._encode, args=(writer, self.queue))
        self.thread.start()
        return True

    @staticmethod
    def _encode(writer, frames):
        while (item := frames.get()) is not None:
            frame, repeat = item
            for _ in range(repeat):
                writer.write(frame)
        writer.release()

    def add(self, frame, now):
        """Repeat or skip frames so the clip plays at real speed at any live fps."""
        due = int((now - self.started) * FPS) + 1 - self.sent
        if not self.active or due <= 0:
            return
        try:
            self.queue.put_nowait((frame.copy(), due))
            self.sent += due
        except queue.Full:
            pass  # the next frame makes up the time

    def stop(self):
        """Finish the file and return its path, or None if not recording."""
        if not self.active:
            return None
        self.queue.put(None)
        self.thread.join()
        path, self.path = self.path, None
        return path
