import re
import subprocess
import numpy as np
from pathlib import Path
from typing import Optional
from .config import get_ffmpeg_binary

def extract_youtube_heatmap_hotspots(
    info_dict: dict,
    min_duration: float = 16.0,
    max_duration: float = 42.0
) -> list[dict]:
    """
    2026 Retention-Optimized Hotspot Extractor:
    - Detects sharp positive rewatch spikes (high payoff / DM-share moments)
    - Anchors clip start 3-5s BEFORE the slope onset (kills 3s swipe-away)
    - Cuts 2-3s AFTER the peak for high 22-42s completion & replay rates
    """
    heatmap = info_dict.get("heatmap")
    if not heatmap:
        return []

    points = sorted(heatmap, key=lambda x: x["start_time"])
    vals = np.array([float(p["value"]) for p in points], dtype=np.float32)
    if len(vals) < 5:
        return []

    baseline = float(np.percentile(vals, 40))
    diffs = np.diff(vals, prepend=vals[0])

    hotspots = []
    max_boundary = float(points[-1]["end_time"]) if points else 0.0
    for i in range(len(points)):
        prev_val = vals[i - 1] if i > 0 else vals[0]
        next_val = vals[i + 1] if i < len(points) - 1 else vals[-1]
        if vals[i] >= prev_val and vals[i] >= next_val and vals[i] > max(0.35, baseline + 0.15):
            peak_time = float(points[i]["start_time"])
            peak_end = float(points[i]["end_time"])

            onset_idx = i
            while onset_idx > 0 and (peak_time - points[onset_idx]["start_time"]) < 24.0:
                if vals[onset_idx] < vals[i] * 0.45 and diffs[onset_idx] <= 0.02:
                    break
                onset_idx -= 1

            start_t = max(0.0, float(points[onset_idx]["start_time"]) - 3.5)
            end_t = min(max_boundary, peak_end + 3.0)
            dur = end_t - start_t

            if dur < min_duration:
                pad = (min_duration - dur) / 2.0
                start_t = max(0.0, start_t - pad)
                end_t = min(max_boundary, start_t + min_duration)
            elif dur > max_duration:
                start_t = max(0.0, end_t - max_duration)

            prominence = float(vals[i] - baseline)
            slope_bonus = float(np.max(diffs[onset_idx:i + 1]))
            score = int(min(99, max(68, round((vals[i] * 0.50 + prominence * 0.35 + slope_bonus * 0.15) * 115))))

            hotspots.append({
                "start_seconds": round(start_t, 1),
                "end_seconds": round(end_t, 1),
                "score": score,
                "reason": f"Rewatch Spike at {peak_time:.0f}s (Intensity {vals[i]:.2f}, Jump +{prominence:.2f})"
            })

    hotspots.sort(key=lambda x: x["score"], reverse=True)
    selected = []
    for h in hotspots:
        if all(h["end_seconds"] + 15.0 <= s["start_seconds"] or h["start_seconds"] >= s["end_seconds"] + 15.0 for s in selected):
            selected.append(h)
            if len(selected) >= 20:
                break
    return selected

def extract_audio_energy_hotspots(video_path: Path, window_sec: float = 28.0, top_k: int = 10) -> list[dict]:
    """
    Fast local audio-energy peak finder for local files or new YouTube uploads without heatmaps.
    Streams vocal bandpass (300-3400Hz) mono PCM directly from FFmpeg and finds vocal/laughter/action spikes.
    """
    ffmpeg_bin = get_ffmpeg_binary()
    cmd = [
        ffmpeg_bin, "-i", str(video_path),
        "-vn", "-af", "highpass=f=300,lowpass=f=3400",
        "-ac", "1", "-ar", "4000", "-f", "s16le", "-"
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20)
        samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
        if samples.size < 4000 * 15:
            return []

        secs = samples.size // 4000
        rms = np.sqrt(np.mean(samples[:secs * 4000].reshape(secs, 4000) ** 2, axis=1))
        z_scores = (rms - float(np.median(rms))) / (float(np.std(rms)) + 1e-6)

        selected = []
        for p in np.argsort(z_scores)[::-1]:
            if z_scores[p] < 1.2:
                break
            start_t = max(0.0, float(p) - 8.0)
            end_t = min(float(secs), start_t + window_sec)
            if all(end_t + 25 <= s["start_seconds"] or start_t >= s["end_seconds"] + 25 for s in selected):
                selected.append({
                    "start_seconds": round(start_t, 1),
                    "end_seconds": round(end_t, 1),
                    "score": int(min(96, 72 + z_scores[p] * 8)),
                    "reason": f"Vocal/Reaction Energy Spike at {p}s (z={z_scores[p]:.1f})"
                })
                if len(selected) >= top_k:
                    break
        return selected
    except Exception:
        return []

def extract_chapter_hotspots(info_dict: dict) -> list[dict]:
    """
    Extracts high-intent chapters from YouTube metadata.
    """
    chapters = info_dict.get("chapters") or []
    results = []
    
    viral_chapter_keywords = [
        "secret", "truth", "future", "bet", "mistake", "how", "why", 
        "failure", "success", "money", "revolution", "danger", "rule",
        "growth", "advice", "career", "leadership", "founder", "ai", 
        "openai", "contrarian", "mindset", "extraordinary", "price"
    ]

    for ch in chapters:
        title = ch.get("title", "")
        start_t = float(ch.get("start_time", 0))
        end_t = float(ch.get("end_time", 0))
        dur = end_t - start_t
        
        matches = [kw for kw in viral_chapter_keywords if kw in title.lower()]
        score = 80 + min(18, len(matches) * 5)

        if dur >= 22:
            clip_end = min(start_t + 38.0, end_t)
            results.append({
                "start_seconds": round(start_t, 1),
                "end_seconds": round(clip_end, 1),
                "score": score,
                "reason": f"YouTube Chapter: '{title}'"
            })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results
