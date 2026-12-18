# utils/inference.py
"""The inference pass: reader thread -> detection (this thread). No video is written.

Only the frames that are analysed (every `frame_interval`-th) are downscaled and queued; the
frames in between are just skipped with grab(), which saves most of the per-frame work.
"""

import queue
import threading
import time

import cv2

from config import ANALYSIS_FPS, MAX_BAD_READS, EOF_TOLERANCE
from utils.frames import downscale_frame

QUEUE_SIZE = 8              # analysed frames buffered between the reader and detection
END = None                  # no more frames


def run_inference(cap, fps: float, total_frames: int, analyzer):
    frame_interval = max(1, round(fps / ANALYSIS_FPS))
    total_analysed = (total_frames + frame_interval - 1) // frame_interval
    analyzer.start(fps, frame_interval)

    read_queue = queue.Queue(maxsize=QUEUE_SIZE)
    post_queue = queue.Queue(maxsize=2)         # small: each item is a whole batch of frames
    stop = threading.Event()
    errors = []
    stats = {"read": 0, "bad": 0, "analysed": 0, "last_print": 0.0}
    start_time = time.time()

    def put(q, item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def get(q):
        while not stop.is_set():
            try:
                return q.get(timeout=0.1)
            except queue.Empty:
                pass
        return END

    def reader():
        try:
            count = 0
            bad_streak = 0
            have_frame = False
            size = None
            while not stop.is_set():
                wanted = count % frame_interval == 0
                if wanted:
                    ret, frame = cap.read()
                else:
                    ret = cap.grab() if hasattr(cap, "grab") else cap.read()[0]
                    frame = None

                if not ret:
                    if count >= total_frames * EOF_TOLERANCE:
                        break
                    bad_streak += 1
                    if not have_frame or bad_streak > MAX_BAD_READS:
                        print(f"ERROR: decoder gave up at frame {count}/{total_frames}. "
                              f"The input video is probably damaged at this point.")
                        break
                    stats["bad"] += 1
                    count += 1
                    continue

                bad_streak = 0
                have_frame = True
                if wanted:
                    item = downscale_frame(frame)
                    if size is None:
                        size = item.shape[:2]
                        print(f"Processing at {size[1]}x{size[0]}")
                    elif item.shape[:2] != size:
                        item = cv2.resize(item, (size[1], size[0]))
                    if not put(read_queue, (count, item)):
                        return
                count += 1

            stats["read"] = count
            put(read_queue, END)
        except Exception as exc:
            errors.append(exc)
            stop.set()

    def post():
        """CPU stage (tracking, camera motion, court lock). Runs while the GPU detects the next batch."""
        try:
            while True:
                item = get(post_queue)
                if item is END:
                    break
                frames, indices, detections = item
                analyzer.process(frames, indices, detections)
                stats["analysed"] += len(frames)

                now = time.time()
                if now - stats["last_print"] >= 1.0 or stats["analysed"] >= total_analysed:
                    stats["last_print"] = now
                    elapsed = max(now - start_time, 1e-6)
                    speed = stats["analysed"] / elapsed
                    remaining = max(total_analysed - stats["analysed"], 0) / speed
                    print(f"Progress: {min(stats['analysed'] / total_analysed, 1) * 100:.1f}% | "
                          f"Analysed frames: {stats['analysed']}/{total_analysed} | "
                          f"Speed: {speed:.1f} analysed FPS | "
                          f"Elapsed: {elapsed:.0f}s | Remaining: {remaining:.0f}s")
        except Exception as exc:
            errors.append(exc)
            stop.set()

    reader_thread = threading.Thread(target=reader, daemon=True)
    post_thread = threading.Thread(target=post, daemon=True)
    reader_thread.start()
    post_thread.start()

    batch, batch_idx = [], []

    def flush():
        """Detect the collected batch (GPU) and hand it to the CPU stage."""
        if not batch:
            return True
        detections = analyzer.detect(list(batch))
        ok = put(post_queue, (list(batch), list(batch_idx), detections))
        batch.clear()
        batch_idx.clear()
        return ok

    finished = False
    try:
        while True:
            item = get(read_queue)
            if item is END:
                break
            index, frame = item
            batch.append(frame)
            batch_idx.append(index)
            if len(batch) >= analyzer.batch_size and not flush():
                break
        if not stop.is_set():
            flush()                         # the last, possibly smaller, batch
            put(post_queue, END)
        finished = True
    finally:
        if not finished:
            stop.set()                      # detection failed: release the other stages
        reader_thread.join()
        post_thread.join()

    if errors:
        raise errors[0]
    if stats["bad"]:
        print(f"WARNING: {stats['bad']} unreadable frame(s) were skipped.")
    return stats["read"]