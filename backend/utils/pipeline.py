# utils/pipeline.py
"""The three-stage reader -> detection -> writer video pipeline."""

import queue
import threading
import time
from pathlib import Path

import cv2

from utils.backend import batch_size, predict_frames
from config import ANALYSIS_FPS, MAX_BAD_READS, EOF_TOLERANCE
from utils.ffmpeg_utils import FFmpegWriter
from utils.frames import downscale_frame, make_overlay, apply_overlay

QUEUE_SIZE = 8              # frames buffered between stages (limits memory use)
MAX_PENDING_FRAMES = 48     # most frames held back while a detection batch fills up
REPEAT = "repeat"           # "write the previous frame again" (used for unreadable frames)
END = None                  # no more frames


class DetectionAnalyzer:
    """The analyzer used by /analyze: draws the vision.pt detections.

    The pipeline only needs three things from an analyzer, so any object that has them can
    be plugged in (utils.render.ReplayAnalyzer is another one):

        batch_size                   how many frames to collect before each analyze() call
        start(fps, frame_interval)   called once before the first frame
        analyze(frames, indices)     returns one overlay per frame (see frames.make_overlay),
                                     or None for a frame that was already drawn on in place;
                                     indices are the frame numbers within the video

    Optional:
        every_frame = True           call analyze() for EVERY frame, not just every
                                     frame_interval-th one (used when drawing is cheap and
                                     must follow every frame, like the court in an export)
    """

    def __init__(self):
        self.batch_size = batch_size

    def start(self, fps, frame_interval):
        pass

    def analyze(self, frames, indices):
        height, width = frames[0].shape[:2]
        return [make_overlay(result, height, width) for result in predict_frames(frames)]


def run_pipeline(cap, output_path: Path, fps: float, total_frames: int, analyzer=None):
    """Three stages that run at the same time, joined by small queues:

        reader thread -> [queue] -> detection (this thread) -> [queue] -> writer thread
        (uses multithreading)

    On an NVIDIA GPU the detection stage collects `analyzer.batch_size` frames to analyse and
    detects on them in ONE call; frames after the first waiting one are held back (in
    order) until the batch is done. With batch_size 1 (Intel / CPU) every frame is
    passed on immediately, as before.

    Returns the number of frames written."""
    analyzer = analyzer or DetectionAnalyzer()
    detect_batch = analyzer.batch_size
    every_frame = getattr(analyzer, "every_frame", False)

    frame_interval = max(1, round(fps / ANALYSIS_FPS))
    total_detections = (total_frames if every_frame
                        else (total_frames + frame_interval - 1) // frame_interval)
    progress_every = max(1, int(fps))
    analyzer.start(fps, frame_interval)

    # Prepare several frames in advance
    read_queue = queue.Queue(maxsize=QUEUE_SIZE) # retrieve prepared frames
    write_queue = queue.Queue(maxsize=QUEUE_SIZE) # save processed frames while detection continues
    stop = threading.Event()    # set when any stage fails, so no stage waits forever
    errors = []
    stats = {"written": 0, "detections": 0, "bad": 0}
    start_time = time.time()

    # helper methods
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

    # Reader Thread, Resize Video, place frame into read_queue
    def reader():
        try:
            count = 0
            bad_streak = 0
            have_frame = False
            size = None
            while not stop.is_set():
                ret, frame = cap.read()

                if not ret:
                    # cap.read() returns False both at the true end of the video
                    # AND when the decoder hits a bad packet. Tell them apart.
                    if count >= total_frames * EOF_TOLERANCE:
                        break  # genuine end of video

                    bad_streak += 1
                    if not have_frame or bad_streak > MAX_BAD_READS:
                        print(f"ERROR: decoder gave up at frame {count}/{total_frames}. "
                              f"The input video is probably damaged at this point.")
                        break

                    # Repeat the previous frame so the output keeps its duration
                    stats["bad"] += 1
                    item = REPEAT
                else:
                    bad_streak = 0
                    have_frame = True
                    # Downscale BEFORE detection, drawing and writing
                    item = downscale_frame(frame)
                    # ffmpeg needs every raw frame to be the same size
                    if size is None:
                        size = item.shape[:2]
                        print(f"Processing at {size[1]}x{size[0]}")
                    elif item.shape[:2] != size:
                        item = cv2.resize(item, (size[1], size[0]))

                if not put(read_queue, item):
                    return
                count += 1
            put(read_queue, END)
        except Exception as exc:
            errors.append(exc)
            stop.set()

    # Receives frames from write_queue, applies detection overlay and sends them to FFmpeg to create an output video
    def writer():
        out = None
        try:
            last_frame = None
            while True:
                item = get(write_queue)
                if item is END:
                    break

                if item is not REPEAT:
                    frame, overlay = item
                    if overlay is not None:
                        apply_overlay(frame, overlay)
                    last_frame = frame

                if out is None:
                    h, w = last_frame.shape[:2]
                    out = FFmpegWriter(output_path, w, h, fps)
                out.write(last_frame)
                stats["written"] += 1

                done = stats["written"]
                if done % progress_every == 0 or done == total_frames:
                    elapsed = max(time.time() - start_time, 1e-6)
                    speed = done / elapsed
                    remaining = max(total_frames - done, 0) / speed
                    print(
                        f"Progress: {done / total_frames * 100:.1f}% | "
                        f"Detections: {stats['detections']}/{total_detections} | "
                        f"Speed: {speed:.1f} video FPS | "
                        f"Elapsed: {elapsed:.0f}s | Remaining: {remaining:.0f}s"
                    )
        except Exception as exc:
            errors.append(exc)
            stop.set()
        finally:
            if out is not None:
                message = out.close()
                if message:
                    errors.append(RuntimeError(f"ffmpeg failed: {message}"))
                    stop.set()

    threads = [threading.Thread(target=reader, daemon=True),
               threading.Thread(target=writer, daemon=True)]
    for thread in threads:
        thread.start()

    overlay = None      # drawing of the latest detections, reused between detections
    pending = []        # items waiting for a detection batch, kept in order: REPEAT or [frame, needs_detection]
    to_detect = []      # the frames of the current batch that need detection
    to_detect_idx = []  # their frame numbers within the video

    def flush():
        """Analyse the collected batch in ONE call, then pass the waiting items on in order.
        Returns False if the pipeline was stopped."""
        nonlocal overlay
        overlays = iter(())
        if to_detect:
            overlays = iter(analyzer.analyze(list(to_detect), list(to_detect_idx)))
            stats["detections"] += len(to_detect)

        released = list(pending)
        pending.clear()
        to_detect.clear()
        to_detect_idx.clear()

        for entry in released:
            if entry is REPEAT:
                out_item = REPEAT
            else:
                frame, needs_detection = entry
                if needs_detection:
                    overlay = next(overlays)
                out_item = (frame, overlay)
            if not put(write_queue, out_item):
                return False
        return True

    finished = False
    try:
        index = 0
        ok = True

        # Performs the analysis (YOLO predictions) when necessary
        while True:
            item = get(read_queue)
            if item is END:
                break

            if item is REPEAT:
                entry = REPEAT
            else:
                # should this frame be analysed? (every_frame: yes, always)
                needs_detection = every_frame or index % frame_interval == 0
                entry = [item, needs_detection]
                if needs_detection:
                    to_detect.append(item)
                    to_detect_idx.append(index)
            index += 1

            if to_detect:
                # A detection is still waiting: keep everything behind it in order
                pending.append(entry)
                if len(to_detect) >= detect_batch or len(pending) >= MAX_PENDING_FRAMES:
                    ok = flush()
            else:
                # Nothing is waiting: pass the frame straight on with the latest detections
                ok = put(write_queue, REPEAT if entry is REPEAT else (item, overlay))
            if not ok:
                break

        if ok and pending and not stop.is_set():
            flush()     # the last, possibly smaller, batch
        put(write_queue, END)
        finished = True
    finally:
        if not finished:
            stop.set()          # detection failed: release the other two stages
        for thread in threads:
            thread.join()

    if errors:
        # If ffmpeg died, its own message is more useful than "broken pipe"
        raise next((e for e in errors if "ffmpeg failed" in str(e)), errors[0])

    if stats["bad"]:
        print(f"WARNING: {stats['bad']} unreadable frame(s) were replaced "
              f"by the previous frame.")
    return stats["written"]