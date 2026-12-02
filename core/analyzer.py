import os
import re
import json
import time
import math
import subprocess
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from .schema import (
    VideoAnalysisResult,
    ViralClipSpec,
    WindowMapResult,
    GlobalReduceResult,
    BatchedMetadataResult,
    RerankDecision,
)
from .config import GEMINI_API_KEY, get_ffmpeg_binary, HAS_NVENC
from .signals import build_fused_timeline, extract_peaks_in_window
from .cancel import JobCancelledError, check_cancelled, run_cancellable_cmd
from .guardrails import sanitize_hook_banner, censor_unsafe_terms, validate_and_clamp_boundaries
from .tag_sanitizer import (
    build_clean_tags,
    build_clean_title,
    sanitize_hook_banner_v2,
    extract_primary_subject,
)
from .local_analyzer import analyze_video_locally, extract_transcript_and_segments


class ClipSelectionItem(BaseModel):
    candidate_id: int = Field(description="Exact integer id from candidate pool")
    final_viral_score: int = Field(ge=1, le=100)
    selection_reason: str = Field(description="1-sentence reason why this item hooks viewers")


class ClipSelectionResult(BaseModel):
    video_summary: str = Field(description="2-3 sentence overview of full video")
    dominant_theme: str = Field(description="Primary content genre (e.g. Gaming, Cinema, Podcast, Tech, Story)")
    selected_clips: list[ClipSelectionItem] = Field(description="Selected winning candidates ordered highest to lowest score")


def _build_windows(total_duration: float, max_windows: int = 16) -> list[tuple[float, float]]:
    """Creates overlapping 6-minute windows (45s overlap) covering 100% of any video."""
    if total_duration <= 480.0:
        return [(0.0, total_duration)]

    overlap = 45.0
    win_len = 360.0
    step = win_len - overlap
    if (total_duration / step) > max_windows:
        step = total_duration / max_windows
        win_len = step + overlap

    windows = []
    cursor = 0.0
    while cursor < total_duration - 15.0:
        end = min(total_duration, cursor + win_len)
        windows.append((round(cursor, 1), round(end, 1)))
        if end >= total_duration:
            break
        cursor += step
    return windows


def is_true_duplicate(a: dict, b: dict, max_overlap_sec: float = 3.0, max_iou: float = 0.25) -> bool:
    """
    True-overlap deduplication: preserves consecutive listicle points touching at boundaries,
    only discarding candidates if they genuinely occupy the same time slice.
    """
    inter = min(a["end_seconds"], b["end_seconds"]) - max(a["start_seconds"], b["start_seconds"])
    if inter <= max_overlap_sec:
        return False
    union = max(a["end_seconds"], b["end_seconds"]) - min(a["start_seconds"], b["start_seconds"])
    return (inter > max_overlap_sec) and ((inter / max(1.0, union)) > max_iou or inter > 8.0)


def _call_gemini_with_fallback(
    client,
    candidate_models: list[str],
    contents,
    response_schema,
    temperature: float = 0.25,
    job_id: str = "",
    max_passes: int = 3,
):
    """Executes a Gemini API call with multi-model fallback and retry backoff."""
    last_err = None
    for attempt_pass in range(1, max_passes + 1):
        for m in candidate_models:
            check_cancelled(job_id)
            try:
                res = client.models.generate_content(
                    model=m,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=temperature,
                    ),
                )
                return res, m
            except Exception as e:
                last_err = e
                backoff = 2 * attempt_pass
                print(f"    [!] Gemini call on model '{m}' (pass {attempt_pass}/{max_passes}) failed ({str(e)[:100]}). Backing off {backoff}s...")
                time.sleep(backoff)
        if attempt_pass < max_passes:
            print(f"    [*] Pass {attempt_pass} completed. Retrying models in 3s...")
            time.sleep(3)
    raise RuntimeError(f"All Gemini models failed after {max_passes} passes. Last error: {last_err}")


def _map_single_window(
    client,
    candidate_models: list[str],
    proxy_path: Path,
    win_idx: int,
    win_start: float,
    win_end: float,
    timeline: dict,
    content_type: str,
    video_title: str,
    per_window_target: int,
    transcript_segments: list[dict] = None,
    job_id: str = "",
) -> tuple[str, list[dict]]:
    """Stage 2 Map Worker: watches ONE 6-minute chunk and extracts all self-contained moments."""
    check_cancelled(job_id)
    win_dur = max(10.0, win_end - win_start)
    ffmpeg_bin = get_ffmpeg_binary()
    chunk_path = proxy_path.parent / f"{proxy_path.stem}_win{win_idx}.mp4"

    use_path = proxy_path
    if win_start > 0.0 or win_end < timeline["duration"] - 2.0:
        vcodec = ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "34"] if HAS_NVENC else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "34"]
        run_cancellable_cmd(
            [
                ffmpeg_bin, "-y", "-ss", str(win_start), "-t", str(win_dur),
                "-i", str(proxy_path), *vcodec, "-g", "4",
                "-c:a", "aac", "-ac", "1", "-b:a", "48k",
                str(chunk_path),
            ],
            job_id=job_id,
        )
        use_path = chunk_path

    local_peaks = extract_peaks_in_window(timeline, win_start, win_end, top_k=8, min_sep_sec=12)
    peak_lines = [
        f"  • local {p['local_sec']}s (strength {p['strength']}, {p['drivers']})"
        for p in local_peaks
    ]
    local_chapters = [
        f"  • local {max(0.0, float(c['start_time']) - win_start):.1f}s-"
        f"{min(win_dur, float(c['end_time']) - win_start):.1f}s: '{c.get('title', '')}'"
        for c in timeline["chapters"]
        if float(c.get("end_time", 0)) > win_start and float(c.get("start_time", 0)) < win_end
    ]

    local_transcript = []
    if transcript_segments:
        for s in transcript_segments:
            s_start = float(s.get("start", 0.0))
            s_end = float(s.get("end", 0.0))
            if s_end > win_start and s_start < win_end:
                ls = round(max(0.0, s_start - win_start), 1)
                le = round(min(win_dur, s_end - win_start), 1)
                text = s.get("text", "").strip()
                if text:
                    local_transcript.append(f"[{ls:.1f}s - {le:.1f}s] {text}")

    check_cancelled(job_id)
    uploaded = client.files.upload(file=str(use_path))
    try:
        t0 = time.time()
        while uploaded.state.name == "PROCESSING":
            check_cancelled(job_id)
            if time.time() - t0 > 240:
                raise TimeoutError(f"Window #{win_idx} processing timed out")
            time.sleep(2)
            uploaded = client.files.get(name=uploaded.name)

        transcript_block = "\n".join(local_transcript) if local_transcript else "  (Visual/soundtrack based)"
        prompt = f"""You are an elite short-form viral editor scanning window #{win_idx + 1} (duration: {win_dur:.1f}s) of "{video_title}" [Genre: {content_type.upper()}].

LOCAL SIGNAL PEAKS (Audience rewatch, vocal intensity, visual scene cuts):
{chr(10).join(peak_lines) or "  (Analyze full audiovisual narrative evenly)"}

CHAPTER BOUNDARIES IN THIS WINDOW (soft structural context):
{chr(10).join(local_chapters) or "  (No chapters in this window)"}

EXACT SPOKEN TRANSCRIPT FOR THIS WINDOW (ANCHOR YOUR TIMESTAMPS DIRECTLY TO THESE SPOKEN MOMENTS):
{transcript_block}

TASK:
Extract up to {per_window_target} distinct, self-contained viral moments inside [0.0s, {win_dur:.1f}s].
STRICT DURATION RULES: Every clip MUST be between 22 and 45 seconds long (target 25-38s). Include the full hook/setup AND the visual reveal/payoff. NEVER output clips under 22 seconds and NEVER bleed into the next item or subscribe outro.

STRICT BOUNDARY & TIMESTAMP ANCHORING RULES:
1. ANCHOR TO TRANSCRIPT: Use the exact spoken transcript lines above to anchor local_start_seconds and local_end_seconds. Copy start/end times directly from where the topic/dialogue begins and ends in this transcript rather than estimating from video frames.
2. If this window contains a numbered list or rapid myths, extract EVERY strong standalone item cleanly.
3. Start strictly AFTER narrator transition filler ("Now my next tip...", "Next myth...", "Moving on...", or leftover words from the previous item). Frame 1 must hit the core hook or visual action immediately.
4. End strictly BEFORE the next tip/myth begins, BEFORE any "Tip #X" title card, and BEFORE any "subscribe / like / check out this video" callout — keeping each standalone clip cleanly between 22 and 45 seconds.
5. Set is_ad_or_intro=true for ANY sponsor read, subscribe plug, channel intro, merch plug, or outro.
6. Set has_active_creator=false if the primary narrator/streamer is silent >50% of the clip.
7. NEVER keep clips with a dead/un-narrated gap longer than 4 seconds in the middle.
8. Output ONLY timestamps RELATIVE to this window (0.0 to {win_dur:.1f}s). Latin A-Z only.
"""
        check_cancelled(job_id)
        res, used_m = _call_gemini_with_fallback(
            client=client,
            candidate_models=candidate_models,
            contents=[uploaded, prompt],
            response_schema=WindowMapResult,
            temperature=0.25,
            job_id=job_id,
        )
        parsed = WindowMapResult.model_validate_json(res.text)
        mapped = []
        fused = timeline["fused"]

        for cand in parsed.candidates:
            if cand.is_ad_or_intro:
                continue
            if content_type == "game" and not cand.has_active_creator:
                continue

            ls = max(0.0, min(win_dur - 22.0, float(cand.local_start_seconds)))
            le = min(win_dur, ls + 45.0, max(ls + 22.0, float(cand.local_end_seconds)))
            abs_s = round(win_start + ls, 2)
            abs_e = round(min(timeline["duration"], win_start + le), 2)
            if abs_e - abs_s < 22.0:
                continue

            seg_slice = fused[max(0, int(abs_s)):min(len(fused), int(abs_e))]
            sig_peak = float(np.max(seg_slice)) if seg_slice.size else 0.5
            blended_prior = int(round(0.72 * cand.raw_virality_score + 0.28 * (sig_peak * 100.0)))

            mapped.append({
                "start_seconds": abs_s,
                "end_seconds": abs_e,
                "hook_draft": cand.hook_draft,
                "summary": cand.summary,
                "topic_tag": cand.topic_tag,
                "raw_score": cand.raw_virality_score,
                "signal_peak": round(sig_peak, 2),
                "prior_score": min(99, blended_prior),
            })
        return parsed.window_summary, mapped
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass
        if chunk_path.exists():
            chunk_path.unlink(missing_ok=True)


def analyze_video_moments(
    proxy_path: Path,
    api_key: str = None,
    model_name: str = "gemini-3.5-flash-lite",
    video_title: str = "",
    force_local: bool = False,
    metadata: dict = None,
    target_clips: int = 5,
    content_type: str = "general",
    language_mode: str = "english",
    job_id: str = "",
) -> VideoAnalysisResult:
    """
    v3.0 Map-Reduce Multi-Signal Analyzer:
    Stage 1: Universal 1Hz continuous multi-signal fusion (Audience + Vocal + Visual).
    Stage 2: Parallel 6-min rolling window mapping (Gemini watches chunks -> exact local timestamps).
    Stage 3: Global reduce, true-overlap NMS (preserves back-to-back listicle points), text rerank, and batched SEO synthesis.
    """
    check_cancelled(job_id)
    key = api_key or GEMINI_API_KEY or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    # Step 1: Universal 1Hz continuous timeline fusion
    print(f"[*] Building 1Hz Multi-Signal Fusion timeline (Audience + Vocal + Visual)...")
    timeline = build_fused_timeline(proxy_path, metadata=metadata)
    total_dur = timeline["duration"]
    print(f"    Timeline ready: {total_dur}s (Heatmap present: {timeline['has_heatmap']})")

    # Fallback to local mode if requested or no API key
    if force_local or not key or key.strip() == "":
        print("\n[⚡] Running Local AI Intelligence Engine with Fused Signals...")
        ffmpeg_bin = get_ffmpeg_binary()
        temp_audio = proxy_path.parent / f"{proxy_path.stem}_audio.wav"
        cmd = [
            ffmpeg_bin, "-y",
            "-i", str(proxy_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            str(temp_audio),
        ]
        run_cancellable_cmd(cmd, job_id=job_id)
        try:
            return analyze_video_locally(
                temp_audio,
                video_title=video_title,
                target_clips=target_clips,
                content_type=content_type,
                metadata=metadata,
                timeline=timeline,
                language_mode=language_mode,
            )
        finally:
            temp_audio.unlink(missing_ok=True)

    client = genai.Client(api_key=key, http_options={"timeout": 120000})
    candidate_models = list(dict.fromkeys([
        model_name,
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-3.1-flash-lite",
    ]))

    try:
        # Step 2: Rolling Window Partitioning & Parallel Mapping
        # Transcript Grounding (v3.2): Transcribe proxy audio once so all window mappers anchor timestamps to exact dialogue
        transcript_cache = proxy_path.parent / "proxy_transcript.json"
        transcript_segments: list[dict] = []
        if transcript_cache.exists():
            try:
                transcript_segments = json.loads(transcript_cache.read_text(encoding="utf-8"))
                print(f"[*] Loaded cached transcript anchors ({len(transcript_segments)} segments).")
            except Exception:
                transcript_segments = []

        if not transcript_segments:
            print(f"[*] Transcribing analysis proxy audio for frame-accurate timestamp grounding...")
            ffmpeg_bin = get_ffmpeg_binary()
            proxy_wav = proxy_path.parent / f"{proxy_path.stem}_asr.wav"
            asr_cmd = [
                ffmpeg_bin, "-y", "-i", str(proxy_path),
                "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                str(proxy_wav),
            ]
            run_cancellable_cmd(asr_cmd, job_id=job_id)
            try:
                transcript_segments, _ = extract_transcript_and_segments(
                    proxy_wav, model_size="large-v3-turbo", language_mode=language_mode
                )
                if transcript_segments:
                    transcript_cache.write_text(json.dumps(transcript_segments), encoding="utf-8")
                    print(f"    Transcript ready: {len(transcript_segments)} spoken segments anchored.")
            finally:
                proxy_wav.unlink(missing_ok=True)

        windows = _build_windows(total_dur, max_windows=16)
        print(f"[*] Video partitioned into {len(windows)} overlapping window(s) (6-min chunks)...")

        # Pull ~2.2x target_clips across the full video so Stage 3 picks the true best K
        # (and never hard-cap below target_clips on short 1-window videos)
        win_cap = max(10, target_clips + 4) if len(windows) == 1 else max(8, int(math.ceil((target_clips * 2.2) / len(windows))))
        per_win_target = max(5, min(win_cap, int(math.ceil((target_clips * 2.2) / max(1, len(windows))))))
        all_candidates: list[dict] = []
        window_summaries: list[str] = []

        max_workers = min(3, len(windows))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_win = {
                executor.submit(
                    _map_single_window,
                    client=client,
                    candidate_models=candidate_models,
                    proxy_path=proxy_path,
                    win_idx=idx,
                    win_start=w[0],
                    win_end=w[1],
                    timeline=timeline,
                    content_type=content_type,
                    video_title=video_title,
                    per_window_target=per_win_target,
                    transcript_segments=transcript_segments,
                    job_id=job_id,
                ): (idx, w)
                for idx, w in enumerate(windows)
            }

            for fut in as_completed(future_to_win):
                check_cancelled(job_id)
                idx, w = future_to_win[fut]
                try:
                    w_sum, w_cands = fut.result()
                    if w_sum:
                        window_summaries.append(w_sum)
                    all_candidates.extend(w_cands)
                    print(f"    Window #{idx + 1} mapped: {len(w_cands)} candidate(s) found.")
                except Exception as e:
                    print(f"    [!] Window #{idx + 1} mapping hit an issue: {e}")

        check_cancelled(job_id)

        # Step 3.1: True-Overlap Deduplication (Fixes back-to-back listicle bug)
        all_candidates.sort(key=lambda x: x["prior_score"], reverse=True)
        deduped_candidates: list[dict] = []
        for cand in all_candidates:
            if any(is_true_duplicate(cand, kept) for kept in deduped_candidates):
                continue
            deduped_candidates.append(cand)

        print(f"[*] Candidate scouting complete: {len(all_candidates)} raw -> {len(deduped_candidates)} deduplicated moments.")

        if not deduped_candidates:
            raise RuntimeError("No candidate moments extracted by Gemini window mapper.")

        # Candidate pool for Stage 3 Global Reduce
        pool = deduped_candidates[:max(target_clips * 2, 24)]
        for idx, c in enumerate(pool, start=1):
            c["id"] = idx

        cand_lines = []
        for c in pool:
            cand_lines.append(
                f"Candidate #{c['id']} [{c['start_seconds']:.1f}s - {c['end_seconds']:.1f}s] "
                f"(Prior: {c['prior_score']}/100, Topic: '{c['topic_tag']}'):\n"
                f"  Hook Draft: {c['hook_draft']}\n"
                f"  Summary: {c['summary']}"
            )
        cand_block = "\n".join(cand_lines)

        check_cancelled(job_id)

        # Step 3.2: Global Reduce, Rerank, and SEO Synthesis
        decisions: list[RerankDecision] = []
        video_summary = f"Curated viral moments from {video_title}."
        dominant_theme = content_type.capitalize()
        global_score_override: dict[int, int] = {}

        if target_clips <= 8:
            print(f"[*] Stage 3 Reduce: Single-pass text rerank and SEO generation for {target_clips} clips...")
            reduce_prompt = f"""You are the lead editor selecting the absolute BEST {target_clips} viral clips from the candidate pool for "{video_title}" [Genre: {content_type.upper()}].

CANDIDATE POOL:
{cand_block}

RANKING CRITERIA (strictly rank BEST to WORST — ignore chronological order):
1. Strongest 3-second hook (loss-aversion warnings, "don't miss" secrets, surprising reveals, or peak comedy/tension).
2. Highest save & DM-share value (useful tips, mind-blowing mechanics, or instant relatable payoff).
3. Zero mid-clip dead air or slow cutscenes; every clip stands 100% on its own.
4. Topic diversity — NEVER pick two clips covering the same point.

RULES:
- Output EXACTLY {min(target_clips, len(pool))} unique candidate_id values (1..{len(pool)}), NO duplicates.
- on_screen_hook: 3-6 words in ALL CAPS, punchy, truthful. NEVER start with BUT, AND, SO, OR, BECAUSE, THEN, LIKE.
- yt_shorts_title: High curiosity title under 60 characters with #Shorts.
- niche_hashtags: EXACTLY 5 hyper-specific topic hashtags (NO generic filler like #viralreels).
- Latin A-Z alphabet only.
"""
            res, _ = _call_gemini_with_fallback(
                client=client,
                candidate_models=candidate_models,
                contents=[reduce_prompt],
                response_schema=GlobalReduceResult,
                temperature=0.25,
                job_id=job_id,
            )
            reduce_res = GlobalReduceResult.model_validate_json(res.text)
            decisions = reduce_res.selected_clips
            video_summary = reduce_res.video_summary
            dominant_theme = reduce_res.dominant_theme

        else:
            print(f"[*] Stage 3 Reduce: Selecting global top {target_clips} candidate IDs...")
            select_prompt = f"""You are an executive editor picking the absolute BEST {target_clips} viral clips from these candidates of "{video_title}" [Genre: {content_type.upper()}].

CANDIDATE POOL:
{cand_block}

RANKING CRITERIA (ignore chronological order — rank strictly BEST to WORST):
1. Strongest 3-second hook (loss-aversion warnings, hidden secrets, urgent reveals, or peak reactions).
2. Highest save & DM-share value with a tight, complete payoff and zero dead air.
3. Topic diversity — NEVER select two candidates about the same point.

Output EXACTLY {min(target_clips, len(pool))} unique candidate_id integers ranked highest to lowest final_viral_score.
"""
            res, _ = _call_gemini_with_fallback(
                client=client,
                candidate_models=candidate_models,
                contents=[select_prompt],
                response_schema=ClipSelectionResult,
                temperature=0.2,
                job_id=job_id,
            )
            selection_res = ClipSelectionResult.model_validate_json(res.text)
            video_summary = selection_res.video_summary
            dominant_theme = selection_res.dominant_theme

            # Deduplicate selected IDs while preserving Gemini's global best-to-worst order
            id_to_pool = {c["id"]: c for c in pool}
            selected_cands = []
            seen_sel = set()
            for item in sorted(selection_res.selected_clips, key=lambda x: x.final_viral_score, reverse=True):
                cid = item.candidate_id
                if cid in id_to_pool and cid not in seen_sel:
                    seen_sel.add(cid)
                    global_score_override[cid] = item.final_viral_score
                    selected_cands.append(id_to_pool[cid])
                    if len(selected_cands) >= target_clips:
                        break

            # Backfill from top prior_score candidates if Gemini returned fewer than target_clips
            if len(selected_cands) < target_clips:
                for c in pool:
                    if c["id"] not in seen_sel:
                        seen_sel.add(c["id"])
                        global_score_override[c["id"]] = c["prior_score"]
                        selected_cands.append(c)
                        if len(selected_cands) >= target_clips:
                            break

            # Stage 3.2: Batched SEO pack synthesis (batches of 6)
            print(f"[*] Stage 3 Reduce: Parallel batched SEO copywriting ({len(selected_cands)} clips in batches of 6)...")
            batch_size = 6
            cand_batches = [selected_cands[i:i + batch_size] for i in range(0, len(selected_cands), batch_size)]

            def _synthesize_batch(batch_items):
                check_cancelled(job_id)
                lines = [
                    f"Candidate #{c['id']} [{c['start_seconds']:.1f}s - {c['end_seconds']:.1f}s]:\n"
                    f"  Hook Draft: {c['hook_draft']}\n  Summary: {c['summary']}"
                    for c in batch_items
                ]
                b_prompt = f"""Synthesize complete short-form SEO metadata for these {len(batch_items)} viral moments of "{video_title}" [Genre: {content_type.upper()}]:

{chr(10).join(lines)}

RULES FOR EACH ITEM:
- candidate_id: Exact integer id from the prompt.
- on_screen_hook: 3-6 words in ALL CAPS, punchy, truthful. NEVER start with mid-sentence conjunctions (BUT, AND, SO, OR, BECAUSE, THEN, LIKE).
- yt_shorts_title: Curiosity title under 60 chars with #Shorts.
- ig_caption_hook: First 2 lines of Instagram caption.
- ig_seo_keyword_paragraph: 3-sentence semantic SEO paragraph for search indexing.
- niche_hashtags: EXACTLY 5 hyper-specific topic hashtags (NO generic filler like #viralreels).
- yt_studio_tags: 12-15 YouTube search tags.
"""
                b_res, _ = _call_gemini_with_fallback(
                    client=client,
                    candidate_models=candidate_models,
                    contents=[b_prompt],
                    response_schema=BatchedMetadataResult,
                    temperature=0.3,
                    job_id=job_id,
                )
                b_parsed = BatchedMetadataResult.model_validate_json(b_res.text)
                return b_parsed.items

            with ThreadPoolExecutor(max_workers=min(3, len(cand_batches))) as batch_executor:
                batch_futures = [batch_executor.submit(_synthesize_batch, b) for b in cand_batches]
                for fut in batch_futures:
                    check_cancelled(job_id)
                    try:
                        items = fut.result()
                        decisions.extend(items)
                    except Exception as e:
                        print(f"    [!] Batch SEO synthesis error: {e}")

        # Map decisions back to pool candidates (unique IDs + locked global ranking)
        id_to_cand = {c["id"]: c for c in pool}
        final_clips: list[ViralClipSpec] = []
        used_cand_ids: set[int] = set()
        _creator = (metadata or {}).get("channel", "") or (metadata or {}).get("uploader", "") or ""
        _subject = extract_primary_subject(video_title)

        for d in decisions:
            if d.candidate_id in used_cand_ids:
                continue
            cand = id_to_cand.get(d.candidate_id)
            if not cand:
                continue
            used_cand_ids.add(d.candidate_id)

            cs, ce = validate_and_clamp_boundaries(
                cand["start_seconds"], cand["end_seconds"], max_video_duration=total_dur, min_duration=22.0, max_duration=45.0
            )
            clean_hook = sanitize_hook_banner_v2(censor_unsafe_terms(d.on_screen_hook or cand["hook_draft"]))
            sanitized = build_clean_tags(
                source_title=video_title,
                creator=_creator,
                genre=content_type,
                llm_ig_hashtags=d.niche_hashtags,
                llm_yt_tags=d.yt_studio_tags,
            )
            raw_title = censor_unsafe_terms(d.yt_shorts_title or cand.get("hook_draft", ""))
            clean_title = build_clean_title(raw_title, subject=_subject)

            # Use Stage 3 global rank score when batched so Batch 2 can't scramble Batch 1
            locked_score = global_score_override.get(d.candidate_id, d.final_viral_score or cand["prior_score"])

            final_clips.append(
                ViralClipSpec(
                    clip_number=len(final_clips) + 1,
                    start_seconds=cs,
                    end_seconds=ce,
                    on_screen_hook=clean_hook,
                    viral_score=locked_score,
                    hook_score=d.hook_score or 85,
                    pacing_score=d.pacing_score or 85,
                    shareability_score=d.shareability_score or 85,
                    satisfaction_score=d.satisfaction_score or 85,
                    hook_rationale=d.hook_rationale or cand["summary"],
                    yt_shorts_title=clean_title,
                    ig_caption_hook=d.ig_caption_hook or clean_title,
                    ig_seo_keyword_paragraph=d.ig_seo_keyword_paragraph or f"Insights and highlights from {video_title}.",
                    niche_hashtags=sanitized["ig_hashtags_list"],
                    algo_hijack_hashtags=[],
                    yt_studio_tags=sanitized["yt_tags_list"],
                )
            )

        # Exact-K Backfill: if Gemini dropped items or a batch errored, fill from next best pool candidates
        if len(final_clips) < target_clips:
            for c in pool:
                if c["id"] in used_cand_ids:
                    continue
                used_cand_ids.add(c["id"])
                cs, ce = validate_and_clamp_boundaries(
                    c["start_seconds"], c["end_seconds"], max_video_duration=total_dur, min_duration=22.0, max_duration=45.0
                )
                fb_tags = build_clean_tags(source_title=video_title, creator=_creator, genre=content_type)
                fb_title = build_clean_title(c["hook_draft"], subject=_subject)
                final_clips.append(
                    ViralClipSpec(
                        clip_number=len(final_clips) + 1,
                        start_seconds=cs,
                        end_seconds=ce,
                        on_screen_hook=sanitize_hook_banner_v2(c["hook_draft"]),
                        viral_score=global_score_override.get(c["id"], c["prior_score"]),
                        hook_score=85,
                        pacing_score=85,
                        shareability_score=85,
                        satisfaction_score=85,
                        hook_rationale=c["summary"],
                        yt_shorts_title=fb_title,
                        ig_caption_hook=c["hook_draft"],
                        ig_seo_keyword_paragraph=f"Best moments and reactions from {video_title}.",
                        niche_hashtags=fb_tags["ig_hashtags_list"],
                        algo_hijack_hashtags=[],
                        yt_studio_tags=fb_tags["yt_tags_list"],
                    )
                )
                if len(final_clips) >= target_clips:
                    break

        # Final sort: Clip #1 is guaranteed to be the highest-scoring best clip
        final_clips.sort(key=lambda x: x.viral_score, reverse=True)
        final_clips = final_clips[:target_clips]
        for idx, c in enumerate(final_clips, start=1):
            c.clip_number = idx

        return VideoAnalysisResult(
            video_summary=video_summary,
            dominant_theme=dominant_theme,
            clips=final_clips,
        )

    except JobCancelledError:
        raise
    except Exception as e:
        print(f"    [!] Gemini Multimodal Map-Reduce failed: {e}. Falling back to Local AI Engine...")
        return analyze_video_moments(
            proxy_path,
            video_title=video_title,
            force_local=True,
            metadata=metadata,
            target_clips=target_clips,
            content_type=content_type,
            language_mode=language_mode,
            job_id=job_id,
        )
