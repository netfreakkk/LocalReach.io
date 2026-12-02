import re
import math
import wave
from pathlib import Path
from typing import Optional
from collections import Counter
import numpy as np
from .subtitles import get_whisper_model, _WHISPER_LOCK
from .schema import ViralClipSpec, VideoAnalysisResult

# High-velocity viral trigger phrases used by top creators
HOOK_TRIGGERS = [
    r"\b(stop|never|don't|mistake|worst|danger|warning|avoid)\b",
    r"\b(secret|nobody tells you|the truth|the real reason|the lie|exposed)\b",
    r"\b(why|how to|what happens|did you know|have you ever|what if)\b",
    r"\b(insane|crazy|game changer|unbelievable|huge|biggest|shocking)\b",
    r"\b(rule number|step one|here is how|formula|three things|number one)\b",
    r"\b(if you want|if you're trying|most people|everyone thinks)\b",
    r"\b(bhai|arey|dekho|kya hua|oh bhai|wait|khatam|impossible|glitch|scam)\b"
]

def is_true_duplicate(a: dict, b: dict, max_overlap_sec: float = 3.0, max_iou: float = 0.25) -> bool:
    inter = min(a["end_seconds"], b["end_seconds"]) - max(a["start_seconds"], b["start_seconds"])
    if inter <= max_overlap_sec:
        return False
    union = max(a["end_seconds"], b["end_seconds"]) - min(a["start_seconds"], b["start_seconds"])
    return (inter > max_overlap_sec) and ((inter / max(1.0, union)) > max_iou or inter > 8.0)

def extract_transcript_and_segments(audio_path: Path, model_size: str = "medium", language_mode: str = "english") -> tuple[list[dict], str]:
    """Thread-safe offline transcription with automatic CUDA-to-CPU fallback."""
    try:
        with _WHISPER_LOCK:
            model = get_whisper_model(model_size)
            trans_kwargs = {"task": "transcribe", "language": "hi"} if language_mode == "hinglish" else {"task": "transcribe", "language": "en"}
            try:
                seg_gen, _ = model.transcribe(
                    str(audio_path), word_timestamps=True, vad_filter=True, beam_size=1, **trans_kwargs
                )
                segments = list(seg_gen)
            except Exception as cuda_err:
                if any(k in str(cuda_err).lower() for k in ("cublas", "cuda", "cudnn")):
                    cpu_model = get_whisper_model("small", force_cpu=True)
                    seg_gen, _ = cpu_model.transcribe(
                        str(audio_path), word_timestamps=True, vad_filter=True, beam_size=1, **trans_kwargs
                    )
                    segments = list(seg_gen)
                else:
                    raise cuda_err

        clean_segments = []
        full_text_parts = []
        for s in segments:
            text = s.text.strip()
            if text:
                clean_segments.append({
                    "start": s.start,
                    "end": s.end,
                    "text": text,
                    "words": len(text.split())
                })
                full_text_parts.append(text)

        return clean_segments, " ".join(full_text_parts)
    except Exception as e:
        print(f"  [!] Local transcription fallback: {e}")
        return [], ""

def score_segment_window(segments: list[dict], start_idx: int, end_idx: int, content_type: str = "general") -> tuple[float, str]:
    """
    Evaluates a candidate 30-55 second window for viral potential based on speech cadence,
    verbal hooks, emotional polarity, and question density.
    """
    first_seg = segments[start_idx]
    window_segs = segments[start_idx:end_idx + 1]
    
    total_words = sum(s["words"] for s in window_segs)
    duration = window_segs[-1]["end"] - first_seg["start"]
    if duration <= 0:
        return 0.0, "Invalid duration"

    speech_rate = total_words / duration # Target: 2.0 to 4.0 words/sec

    # 1. Opening verbal hook score (Max 40 pts)
    hook_score = 0
    first_text = first_seg["text"].lower()
    matched_hooks = []
    for pattern in HOOK_TRIGGERS:
        m = re.findall(pattern, first_text)
        if m:
            hook_score += 15
            matched_hooks.extend(m)
    if "?" in first_text or "!" in first_text:
        hook_score += 15
        matched_hooks.append("hook_inflection")

    hook_score = min(40, hook_score)

    # 2. Speech cadence & pace (Max 30 pts)
    if 1.8 <= speech_rate <= 4.0:
        cadence_score = 30
    elif 1.4 <= speech_rate <= 4.5:
        cadence_score = 20
    else:
        cadence_score = 15

    # 3. Content density & energy (Max 30 pts)
    all_text = " ".join(s["text"] for s in window_segs)
    questions_count = all_text.count("?")
    exclamation_count = all_text.count("!")
    density_score = min(30, (questions_count * 8) + (exclamation_count * 6) + (len(all_text.split()) // 8))

    total_score = hook_score + cadence_score + density_score
    # Normalize to 68 - 98 range
    final_score = int(68 + (total_score / 100.0) * 30)
    final_score = max(65, min(98, final_score))

    reason = f"Auditory hook ({', '.join(matched_hooks) or 'high scene intensity'}), pace {speech_rate:.1f} w/s"
    return final_score, reason

def extract_keywords_from_text(text: str, top_k: int = 15) -> list[str]:
    """Extracts high-frequency content keywords excluding common stopwords."""
    from .tag_sanitizer import BANNED_TAG_WORDS
    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    filtered = [w for w in words if w not in BANNED_TAG_WORDS]
    counts = Counter(filtered)
    return [w for w, _ in counts.most_common(top_k)]

def analyze_video_locally(
    audio_path: Path,
    video_title: str = "",
    min_duration: float = 14.0,
    max_duration: float = 42.0,
    target_clips: int = 5,
    content_type: str = "general",
    metadata: dict = None,
    timeline: Optional[dict] = None,
    language_mode: str = "english"
) -> VideoAnalysisResult:
    """
    100% LOCAL & FREE Viral Moment Detector (2026 22-42s window).
    Runs faster-whisper to transcribe audio and applies algorithmic hook detection
    plus multi-signal fusion & YouTube audience heatmap bonuses to find top high-retention segments.
    """
    print(f"[*] Running 100% Local AI Analysis [Genre: {content_type.upper()}]...")
    segments, full_text = extract_transcript_and_segments(audio_path, language_mode=language_mode)

    # Extract YouTube heatmap hints if available
    heatmap_hotspots = []
    if metadata:
        try:
            from .hotspots import extract_youtube_heatmap_hotspots
            heatmap_hotspots = extract_youtube_heatmap_hotspots(metadata, min_duration=min_duration, max_duration=max_duration)
        except Exception:
            pass
    
    if not segments:
        # If no speech detected (e.g. music-only gameplay or silent movie scene), create rhythmic time slices
        print("    [!] No spoken dialogue found. Generating dynamic timeline slices...")
        total_dur = 180.0
        try:
            with wave.open(str(audio_path), "rb") as wf:
                total_dur = max(30.0, wf.getnframes() / float(wf.getframerate()))
        except Exception:
            pass
        step = max(24.0, total_dur / max(1, target_clips))
        segments = [{"start": i * step, "end": (i + 1) * step, "text": f"Action Scene {i+1}", "words": 20} for i in range(target_clips)]
        full_text = video_title or "Action Highlight"

    candidates = []
    n = len(segments)
    for i in range(n):
        for j in range(i, n):
            dur = segments[j]["end"] - segments[i]["start"]
            if min_duration <= dur <= max_duration:
                score, reason = score_segment_window(segments, i, j, content_type=content_type)
                start_sec = round(segments[i]["start"], 2)
                end_sec = round(segments[j]["end"], 2)

                # Heatmap bonus if window overlaps with an audience rewatch peak
                for hm in heatmap_hotspots:
                    if not (end_sec < hm["start_seconds"] or start_sec > hm["end_seconds"]):
                        score = min(99, score + 12)
                        reason = f"{reason} + Rewatch Hotspot ({hm.get('reason', '')})"
                        break

                # Fused multi-signal bonus (vocal energy, scene cuts, audience slope)
                if timeline and "fused" in timeline:
                    fused = timeline["fused"]
                    s0 = max(0, int(start_sec))
                    s1 = min(len(fused), int(end_sec))
                    sig_max = float(np.max(fused[s0:s1])) if s1 > s0 else 0.5
                    score = min(99, int(round(score * 0.70 + (sig_max * 100.0) * 0.30)))
                    reason = f"{reason} + Fused Signal Peak ({sig_max:.2f})"

                candidates.append({
                    "start_idx": i,
                    "end_idx": j,
                    "start_seconds": start_sec,
                    "end_seconds": end_sec,
                    "viral_score": score,
                    "reason": reason,
                    "text": " ".join(segments[k]["text"] for k in range(i, j + 1))
                })
            elif dur > max_duration:
                break

    if not candidates:
        first_end = min(segments[-1]["end"], 45.0)
        candidates.append({
            "start_idx": 0,
            "end_idx": n - 1,
            "start_seconds": 0.0,
            "end_seconds": first_end,
            "viral_score": 85,
            "reason": "Primary content highlight",
            "text": " ".join(s["text"] for s in segments)
        })

    candidates.sort(key=lambda x: x["viral_score"], reverse=True)

    # Greedily select non-overlapping top clips using true-overlap NMS
    chosen = []
    for cand in candidates:
        if not any(is_true_duplicate(cand, c, max_overlap_sec=3.0) for c in chosen):
            chosen.append(cand)
            if len(chosen) >= target_clips:
                break

    video_keywords = extract_keywords_from_text(full_text, top_k=20)
    top_theme = (video_keywords[0] if video_keywords else (content_type.capitalize())).capitalize()

    viral_clips = []
    for idx, c in enumerate(chosen):
        clip_keywords = extract_keywords_from_text(c["text"], top_k=10)
        first_sentence = c["text"].split(".")[0].strip()
        
        from .guardrails import censor_unsafe_terms
        from .tag_sanitizer import (
            build_clean_tags, build_clean_title,
            sanitize_hook_banner_v2, extract_primary_subject,
        )

        # Grounded factual hook derived strictly from actual dialogue words
        meaningful_words = [
            w for w in re.findall(r'[A-Za-z]+', first_sentence)
            if len(w) > 2 and w.lower() not in {
                "the", "this", "that", "and", "with", "from", "they",
                "have", "been", "okay", "yeah", "what", "gonna", "actually",
                "basically", "really", "just", "like", "some", "even",
                "them", "than", "certain", "stuff", "come",
            }
        ][:5]
        if len(meaningful_words) >= 2:
            banner_hook = sanitize_hook_banner_v2(" ".join(meaningful_words))
        else:
            kw1 = clip_keywords[0].upper() if clip_keywords else top_theme.upper()
            banner_hook = sanitize_hook_banner_v2(f"HIGHLIGHT {kw1}")

        # Word-safe title (never slices mid-word or mid-apostrophe)
        _subject = extract_primary_subject(video_title)
        title = build_clean_title(
            censor_unsafe_terms(first_sentence),
            subject=_subject,
        )

        ig_hook = censor_unsafe_terms(f"{first_sentence}.\nWatch until the end for the climax.")
        seo_paragraph = (
            f"Watch this peak moment from {video_title or top_theme}. "
            f"Featuring key scenes about {', '.join(clip_keywords[:3]) or top_theme.lower()}. "
            f"Share and save this clip!"
        )

        # Two-layer tag sanitizer (validates LLM or builds from scratch)
        _creator = (metadata or {}).get("channel", "") or ""
        sanitized = build_clean_tags(
            source_title=video_title,
            creator=_creator,
            genre=content_type,
            clip_keywords=clip_keywords[:6],
        )

        v_score = c["viral_score"]
        h_score = min(99, max(68, v_score + 2))
        p_score = min(99, max(65, v_score - 1))
        s_score = min(99, max(65, v_score - 2))
        sat_score = min(99, max(68, v_score))

        viral_clips.append(ViralClipSpec(
            clip_number=idx + 1,
            start_seconds=c["start_seconds"],
            end_seconds=c["end_seconds"],
            on_screen_hook=banner_hook[:40],
            viral_score=v_score,
            hook_score=h_score,
            pacing_score=p_score,
            shareability_score=s_score,
            satisfaction_score=sat_score,
            hook_rationale=c["reason"],
            yt_shorts_title=title,
            ig_caption_hook=ig_hook,
            ig_seo_keyword_paragraph=seo_paragraph,
            niche_hashtags=sanitized["ig_hashtags_list"],
            algo_hijack_hashtags=[],
            yt_studio_tags=sanitized["yt_tags_list"],
        ))

    return VideoAnalysisResult(
        video_summary=f"Analysis of '{video_title or 'Input Video'}' ({content_type.capitalize()}) covering {top_theme}.",
        dominant_theme=content_type.capitalize(),
        clips=viral_clips
    )
