import subprocess
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
from .config import get_ffmpeg_binary


def _robust_z(arr: np.ndarray) -> np.ndarray:
    """Median/MAD robust z-score immune to extreme audio explosions or black frames."""
    if arr.size == 0:
        return arr
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    scale = mad if mad > 1e-6 else (float(np.std(arr)) + 1e-6)
    return (arr - med) / scale


def _norm_z_to_unit(z: np.ndarray) -> np.ndarray:
    return np.clip((np.clip(z, -1.0, 4.0) + 1.0) / 5.0, 0.0, 1.0)


def compute_audience_curve(metadata: Optional[dict], duration_sec: int) -> tuple[np.ndarray, bool]:
    """Interpolates YouTube Most Replayed heatmap + positive slope onto 1Hz timeline."""
    curve = np.zeros(duration_sec, dtype=np.float32)
    heatmap = (metadata or {}).get("heatmap")
    if not heatmap or duration_sec <= 0:
        return curve, False

    for p in heatmap:
        t0 = max(0, int(round(float(p.get("start_time", 0)))))
        t1 = min(duration_sec, max(t0 + 1, int(round(float(p.get("end_time", t0 + 1))))))
        curve[t0:t1] = float(p.get("value", 0.0))

    pos_slope = np.maximum(0.0, np.diff(curve, prepend=curve[0]))
    combined = np.clip(0.65 * curve + 0.35 * (pos_slope * 4.0), 0.0, 1.0)
    return combined, bool(np.max(curve) > 0.05)


def compute_vocal_curve(video_path: Path, duration_sec: int) -> np.ndarray:
    """Streams vocal-bandpass (300-3400Hz) 8kHz mono PCM to measure speech & reaction energy."""
    if not video_path.exists() or duration_sec <= 0:
        return np.zeros(max(1, duration_sec), dtype=np.float32)

    ffmpeg_bin = get_ffmpeg_binary()
    cmd = [
        ffmpeg_bin, "-i", str(video_path),
        "-vn", "-af", "highpass=f=300,lowpass=f=3400",
        "-ac", "1", "-ar", "8000", "-f", "s16le", "-"
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
        samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
        sr = 8000
        secs = min(duration_sec, samples.size // sr)
        if secs < 3:
            return np.zeros(duration_sec, dtype=np.float32)

        rms = np.sqrt(np.mean(samples[:secs * sr].reshape(secs, sr) ** 2, axis=1))
        z = _robust_z(rms)
        onset = np.maximum(0.0, np.diff(z, prepend=z[0]))
        score = _norm_z_to_unit(0.75 * z + 0.25 * onset)

        out = np.zeros(duration_sec, dtype=np.float32)
        out[:secs] = score
        return out
    except Exception:
        return np.zeros(duration_sec, dtype=np.float32)


def compute_visual_curve(proxy_path: Path, duration_sec: int) -> np.ndarray:
    """Computes 1Hz visual change / scene-cut energy on the lightweight 2fps 360p proxy."""
    out = np.zeros(max(1, duration_sec), dtype=np.float32)
    if not proxy_path.exists() or duration_sec <= 0:
        return out

    cap = cv2.VideoCapture(str(proxy_path))
    if not cap.isOpened():
        return out

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 2.0
        prev_gray = None
        frame_idx = 0
        per_sec_max = np.zeros(duration_sec, dtype=np.float32)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
            if prev_gray is not None:
                diff = float(np.mean(cv2.absdiff(small, prev_gray)))
                sec = min(duration_sec - 1, int(frame_idx / fps))
                if diff > per_sec_max[sec]:
                    per_sec_max[sec] = diff
            prev_gray = small
            frame_idx += 1

        if np.max(per_sec_max) > 0:
            out = _norm_z_to_unit(_robust_z(per_sec_max))
    finally:
        cap.release()
    return out


def build_fused_timeline(
    proxy_path: Path,
    metadata: Optional[dict] = None,
    duration_sec: Optional[int] = None,
) -> dict:
    """
    Computes the universal 1Hz multi-signal fusion timeline S(t) for any video.
    Automatically renormalizes weights when YouTube heatmap is unavailable.
    """
    dur = int(duration_sec or (metadata or {}).get("duration") or 0)
    if dur <= 0 and proxy_path.exists():
        cap = cv2.VideoCapture(str(proxy_path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 2.0
            dur = max(1, int((cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps))
        finally:
            cap.release()

    dur = max(1, dur)
    audience, has_heatmap = compute_audience_curve(metadata, dur)
    vocal = compute_vocal_curve(proxy_path, dur)
    visual = compute_visual_curve(proxy_path, dur)

    if has_heatmap:
        fused = 0.45 * audience + 0.35 * vocal + 0.20 * visual
    else:
        fused = 0.60 * vocal + 0.40 * visual

    kernel = np.array([0.25, 0.50, 0.25], dtype=np.float32)
    if fused.size >= 3:
        fused = np.convolve(fused, kernel, mode="same")

    return {
        "duration": dur,
        "has_heatmap": has_heatmap,
        "audience": audience,
        "vocal": vocal,
        "visual": visual,
        "fused": fused,
        "chapters": (metadata or {}).get("chapters") or [],
    }


def extract_peaks_in_window(
    timeline: dict,
    win_start: float,
    win_end: float,
    top_k: int = 8,
    min_sep_sec: int = 12,
) -> list[dict]:
    """
    Extracts top multi-signal energy peaks strictly inside [win_start, win_end]
    with tight 12s minimum separation (so back-to-back listicle items are preserved).
    """
    fused = timeline["fused"]
    s0 = max(0, int(win_start))
    s1 = min(len(fused), int(win_end))
    if s1 - s0 < 5:
        return []

    sub = fused[s0:s1]
    med = float(np.median(sub))
    order = np.argsort(sub)[::-1]

    peaks = []
    for rel_idx in order:
        val = float(sub[rel_idx])
        if val < max(0.30, med + 0.08) and len(peaks) >= 3:
            break
        abs_sec = s0 + int(rel_idx)
        if all(abs(abs_sec - p["abs_sec"]) >= min_sep_sec for p in peaks):
            a = float(timeline["audience"][abs_sec])
            v = float(timeline["vocal"][abs_sec])
            m = float(timeline["visual"][abs_sec])
            drivers = []
            if timeline["has_heatmap"] and a >= 0.55:
                drivers.append(f"rewatch={a:.2f}")
            if v >= 0.55:
                drivers.append(f"vocal={v:.2f}")
            if m >= 0.55:
                drivers.append(f"visual={m:.2f}")

            peaks.append({
                "abs_sec": abs_sec,
                "local_sec": round(abs_sec - win_start, 1),
                "strength": round(val, 2),
                "drivers": ", ".join(drivers) or "steady_narrative",
            })
            if len(peaks) >= top_k:
                break

    peaks.sort(key=lambda x: x["abs_sec"])
    return peaks
