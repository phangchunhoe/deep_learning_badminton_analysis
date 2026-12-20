# utils/inference.py
"""The inference pass: reader thread -> detection (this thread) -> post thread. No video is written.

Only the frames that are analysed (every `frame_interval`-th) are downscaled and queued; the
frames in between are skipped. A GPU frame source (utils.decoding.GPUReader) never even
delivers them (ffmpeg drops them first); with the OpenCV capture they are skipped with grab().

With debug.profile: true in config.yaml, a timing table at the end shows which stage limits
the speed of the pass.

on_progress(done, total) is an optional callback, called from the post thread after each batch
has been processed. It is used by /analysis to report progress to the web page.
"""

import queue
import threading
import time
from collections import defaultdict

import cv2

from config import ANALYSIS_FPS, MAX_BAD_READS, EOF_TOLERANCE, PROFILE
from utils.frames import downscale_frame

QUEUE_SIZE = 8              # minimum analysed frames buffered between the reader and detection
END = None                  # no more frames


def frame_interval_for(fps: float) -> int:
    """Analyse every N-th frame so that about ANALYSIS_FPS frames per second are analysed."""
    return max(1, round(fps / ANALYSIS_FPS))


def _print_profile(prof, wall, frame_interval, fps, analysed, batch):
    def pct(key):
        return f"{prof[key]:6.2f}s ({prof[key] / wall * 100:4.0f}%)"

    print("")
    print(f"=== Inference pass profile: wall {wall:.1f}s | {analysed} frames analysed "
          f"(every {frame_interval}th of a {fps:.1f} fps video) | batch {batch} ===")
    print(f"  reader thread    decode/grab {pct('reader_decode')} | downscale {pct('reader_resize')} "
          f"| blocked on full queue {pct('reader_blocked')}")
    print(f"  detect thread    waiting for frames {pct('read_wait')} | detect {pct('detect')} "
          f"| blocked on CPU stage {pct('post_blocked')}")
    print(f"  post thread      analyzer.process {pct('process')} | idle, waiting for GPU {pct('post_idle')}")

    main = {"decode / downscale (reader)": prof["read_wait"],
            "detection (model / GPU)": prof["detect"],
            "CPU stage (analyzer.process: tracking, camera motion)": prof["post_blocked"]}
    limiter = max(main, key=main.get)
    print(f"  -> the detect thread spends most of its time on: {limiter}")
    if analysed:
        print(f"  -> {analysed / wall:.1f} analysed fps = {analysed * frame_interval / wall:.1f} video fps")
    print("")


def run_inference(cap, fps: float, total_frames: int, analyzer, on_progress=None):
    frame_interval = frame_interval_for(fps)
    total_analysed = (total_frames + frame_interval - 1) // frame_interval
    print(f"Analysis: every {frame_interval} frame(s) = {fps / frame_interval:.1f} analysed fps "
          f"(analysis_fps={ANALYSIS_FPS}, video {fps:.1f} fps)")
    analyzer.start(fps, frame_interval)

    # How far one read() advances in source-frame numbers: 1 for OpenCV (skipped frames are
    # grabbed), frame_interval for a GPU source that only delivers the wanted frames.
    step = getattr(cap, "frame_step", 1)

    # Big enough that a whole batch (plus the next one being filled) fits
    read_queue = queue.Queue(maxsize=max(QUEUE_SIZE, 2 * analyzer.batch_size))
    post_queue = queue.Queue(maxsize=2)         # small: each item is a whole batch of frames
    stop = threading.Event()
    errors = []
    stats = {"read": 0, "bad": 0, "analysed": 0, "last_print": 0.0}
    prof = defaultdict(float)                   # each key is written by ONE thread only
    perf = time.perf_counter
    start_time = time.time()
    wall_start = perf()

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
                wanted = step > 1 or count % frame_interval == 0
                t = perf()
                if wanted:
                    ret, frame = cap.read()
                else:
                    ret = cap.grab() if hasattr(cap, "grab") else cap.read()[0]
                    frame = None
                prof["reader_decode"] += perf() - t

                if not ret:
                    if count >= total_frames * EOF_TOLERANCE:
                        break
                    bad_streak += 1
                    if not have_frame or bad_streak > MAX_BAD_READS:
                        print(f"ERROR: decoder gave up at frame {count}/{total_frames}. "
                              f"The input video is probably damaged at this point.")
                        break
                    stats["bad"] += 1
                    count += step
                    continue

                bad_streak = 0
                have_frame = True
                if wanted:
                    t = perf()
                    item = downscale_frame(frame)
                    if size is None:
                        size = item.shape[:2]
                        print(f"Processing at {size[1]}x{size[0]}")
                    elif item.shape[:2] != size:
                        item = cv2.resize(item, (size[1], size[0]))
                    prof["reader_resize"] += perf() - t

                    t = perf()
                    queued = put(read_queue, (count, item))
                    prof["reader_blocked"] += perf() - t
                    if not queued:
                        return
                count += step

            stats["read"] = count
            put(read_queue, END)
        except Exception as exc:
            errors.append(exc)
            stop.set()

    def post():
        """CPU stage (tracking, camera motion, calibration hand-off). Runs while the GPU detects the next batch."""
        try:
            while True:
                t = perf()
                item = get(post_queue)
                prof["post_idle"] += perf() - t
                if item is END:
                    break
                frames, indices, detections = item

                t = perf()
                analyzer.process(frames, indices, detections)
                prof["process"] += perf() - t
                stats["analysed"] += len(frames)

                # Progress for the web page: one cheap call per batch
                if on_progress:
                    on_progress(stats["analysed"], total_analysed)

                now = time.time()
                if now - stats["last_print"] >= 1.0 or stats["analysed"] >= total_analysed:
                    stats["last_print"] = now
                    elapsed = max(now - start_time, 1e-6)
                    speed = stats["analysed"] / elapsed
                    remaining = max(total_analysed - stats["analysed"], 0) / speed
                    print(f"Progress: {min(stats['analysed'] / total_analysed, 1) * 100:.1f}% | "
                          f"Analysed frames: {stats['analysed']}/{total_analysed} | "
                          f"Speed: {speed:.1f} analysed FPS ({speed * frame_interval:.0f} video FPS) | "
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
        t = perf()
        detections = analyzer.detect(list(batch))
        prof["detect"] += perf() - t

        t = perf()
        ok = put(post_queue, (list(batch), list(batch_idx), detections))
        prof["post_blocked"] += perf() - t
        batch.clear()
        batch_idx.clear()
        return ok

    finished = False
    try:
        while True:
            t = perf()
            item = get(read_queue)
            prof["read_wait"] += perf() - t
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
    if PROFILE:
        _print_profile(prof, max(perf() - wall_start, 1e-6), frame_interval, fps,
                       stats["analysed"], analyzer.batch_size)
    return stats["read"]