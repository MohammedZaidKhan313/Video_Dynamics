"""Video dynamicness analysis: motion energy + scene cuts."""
import cv2
import numpy as np


def _try_scenedetect_cuts(path, threshold=27.0):
    """Return list of cut times in seconds using PySceneDetect, or None if unavailable."""
    try:
        from scenedetect import VideoManager, SceneManager
        from scenedetect.detectors import ContentDetector
        from scenedetect.video_splitter import split_video_ffmpeg  # noqa (ensures full pkg)
    except Exception:
        try:
            # newer API
            from scenedetect import open_video, SceneManager  # type: ignore
            from scenedetect.detectors import ContentDetector  # type: ignore
            video = open_video(path)
            scene_manager = SceneManager()
            scene_manager.add_detector(ContentDetector(threshold=threshold))
            scene_manager.detect_scenes(video)
            scenes = scene_manager.get_scene_list()
            cuts = []
            for start, end in scenes[1:]:  # each new scene start = a cut
                cuts.append(start.get_seconds())
            return cuts
        except Exception:
            return None
    try:
        video_manager = VideoManager([path])
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=threshold))
        video_manager.set_downscale_factor()
        video_manager.start()
        scene_manager.detect_scenes(frame_source=video_manager)
        scenes = scene_manager.get_scene_list()
        cuts = [s[0].get_seconds() for s in scenes[1:]] if scenes else []
        video_manager.release()
        return cuts
    except Exception:
        return None


def analyze_video(path, sample_fps=5.0, width=160, threshold=27.0):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total / fps) if fps and total else 0.0

    stride = max(1, int(round(fps / sample_fps)))
    prev_small = None
    times, raw = [], []
    idx = 0
    kept = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            h, w = frame.shape[:2]
            scale = width / max(1, w)
            small = cv2.resize(frame, (width, max(1, int(h * scale))))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            if prev_small is not None:
                diff = cv2.absdiff(gray, prev_small)
                score = float(np.mean(diff))  # 0..255
                t = idx / fps if fps else kept / sample_fps
                times.append(round(t, 2))
                raw.append(score)
                kept += 1
            prev_small = gray
        idx += 1
    cap.release()

    if not raw:
        raise ValueError("No frames could be analyzed.")

    arr = np.array(raw, dtype=float)
    # Scale to 0..100 dynamicness: robust normalize via p95
    p95 = float(np.percentile(arr, 95)) or 1.0
    p5 = float(np.percentile(arr, 5))
    norm = np.clip((arr - p5) / max(1e-6, (p95 - p5)) * 85.0 + arr / max(1e-6, p95) * 15.0, 0, 100)
    # Smooth with moving average (window 3)
    if len(norm) >= 3:
        kernel = np.ones(3) / 3.0
        smooth = np.convolve(norm, kernel, mode="same")
    else:
        smooth = norm
    motion = [round(float(x), 1) for x in smooth]

    # Scene cuts via PySceneDetect, fallback to motion peaks
    cuts = _try_scenedetect_cuts(path, threshold=threshold)
    if cuts is None:
        mean, std = float(np.mean(arr)), float(np.std(arr))
        thresh = mean + 1.8 * std
        cuts = [t for t, v in zip(times, raw) if v > thresh]
        # de-duplicate cuts closer than 1s
        dedup = []
        for c in cuts:
            if not dedup or c - dedup[-1] > 1.0:
                dedup.append(round(c, 2))
        cuts = dedup[:200]
    else:
        cuts = [round(float(c), 2) for c in cuts][:1000]

    if not duration and times:
        duration = times[-1]

    return {
        "fps": round(float(fps), 2),
        "duration": round(float(duration), 2),
        "sample_fps": round(len(times) / max(1e-6, duration), 2) if duration else sample_fps,
        "times": times,
        "motion": motion,
        "scenes": cuts,
        "avg_motion": round(float(np.mean(smooth)), 1),
        "peak_motion": round(float(np.max(smooth)), 1),
    }
