# LocalReach.io — Project Memory & Architecture Reference

> **Purpose:** Persistent engineering memory for **LocalReach.io**, documenting its architecture, modules, pipeline invariants, API surface, hardware acceleration rules, and hard-won bug fixes.

---

## 1. Project Overview

**LocalReach.io** is a local-first, GPU-accelerated short-form video repurposing studio that converts long-form YouTube videos or local media (Gaming, Movies, Podcasts/Talks) into vertical 9:16 Reels/Shorts (1080×1920) or 16:9 exports with burned-in subtitles, top hook banners, cover thumbnails, and platform-compliant SEO metadata.

- **Primary Runtime:** Windows, Python 3.12 (`.venv`), FastAPI + Uvicorn on `http://127.0.0.1:8000`
- **Hardware Acceleration:** NVIDIA RTX NVENC (`h264_nvenc` detected dynamically via `HAS_NVENC` in `core/config.py`) + CUDA `faster-whisper` (`large-v3-turbo` / `medium`) + CPU-offloaded `demucs` (`htdemucs`)
- **Multimodal AI:** Google Gemini (`gemini-3.5-flash-lite` primary with fallback chain `gemini-3.5-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`, `gemini-3.1-flash-lite`) via `google-genai`, plus a 100% offline local fallback engine (`core/local_analyzer.py`)

---

## 2. Repository Structure & Module Map

| Path | Responsibility | Key Entrypoints / Symbols |
|---|---|---|
| `server.py` | FastAPI web server, background job queue, upload handling, SSE/polling status, discovery & history APIs | `app`, `/api/generate`, `/api/queue/*`, `/api/discover/*`, `/api/history` |
| `clip_station.py` | CLI pipeline runner for headless/batch terminal usage | `run_pipeline()`, `main()` |
| `static/index.html` | Single-page Tailwind CSS dark-mode studio UI (Generate, Discover Viral, Brainstorm Studio, Queue Drawer, History) | Web UI frontend |
| `core/config.py` | Path setup (`BASE_DIR`, `TEMP_DIR`, `EXPORTS_DIR`, `DOWNLOADS_DIR`), `.env` loading, WinGet FFmpeg/Deno PATH injection, NVENC probe | `HAS_NVENC`, `get_ffmpeg_binary()`, `get_ffprobe_binary()`, `GEMINI_API_KEY` |
| `core/schema.py` | Pydantic structured output schemas for Gemini window mapping, global reranking, and final clip specs | `ViralClipSpec`, `VideoAnalysisResult`, `WindowCandidate`, `WindowMapResult`, `RerankDecision`, `GlobalReduceResult`, `BatchedMetadataResult` |
| `core/ingest.py` | Persistent disk caching (`downloads/<id>/`), yt-dlp YouTube download, local file transcoding, 2fps 360p proxy generation | `extract_cache_id()`, `download_video()`, `generate_analysis_proxy()` |
| `core/signals.py` | 1Hz multi-signal fusion timeline (`S(t)`) combining YouTube Most Replayed heatmap + bandpass vocal RMS + proxy frame-diff visual cuts | `build_fused_timeline()`, `extract_peaks_in_window()` |
| `core/hotspots.py` | Standalone retention hotspot extractors (YouTube heatmap spikes, audio energy peaks, chapter scoring) | `extract_youtube_heatmap_hotspots()`, `extract_audio_energy_hotspots()`, `extract_chapter_hotspots()` |
| `core/analyzer.py` | 3-stage Map-Reduce video analyzer (1Hz signals → Whisper proxy transcript cache → parallel 6-min window Gemini mapping → NMS dedupe → global reduce & batched metadata) | `analyze_video_moments()`, `_build_windows()`, `_map_single_window()`, `is_true_duplicate()` |
| `core/local_analyzer.py` | 100% offline Whisper + heuristic virality analyzer when `force_local=True` or no API key is present | `extract_transcript_and_segments()`, `analyze_video_locally()` |
| `core/guardrails.py` | Anti-hallucination trope detection, profanity masking, duration bounds clamping (`22.0s–45.0s`), offline hook synthesis | `validate_and_clamp_boundaries()`, `refine_and_ground_clip()`, `ground_post_pack_clip()`, `detect_hallucination()` |
| `core/tag_sanitizer.py` | Subject extraction from titles, banner sanitization (3–7 words, no trailing stopwords/broken contractions), IG 5-tag & YT Studio tag builder | `extract_primary_subject()`, `sanitize_hook_banner_v2()`, `build_clean_title()`, `build_clean_tags()` |
| `core/audio_isolation.py` | Optional `htdemucs` vocal stem isolation for gaming clips; shares `_WHISPER_LOCK` and unloads back to CPU to avoid 6GB VRAM OOM | `isolate_vocals_for_asr()` |
| `core/subtitles.py` | Whisper ASR (`large-v3-turbo` / `medium`), RMS filtering, Hinglish transliteration/Gemini refinement, ASS karaoke script generation, speech boundary snapping | `extract_word_timestamps()`, `snap_speech_boundaries()`, `generate_ass_script()`, `get_whisper_model()` |
| `core/smart_crop.py` | OpenCV Haar Cascade face tracking (`haarcascade_frontalface_default.xml`) & FFmpeg filtergraph builder (`blur`, `square`, `fit`, `split_game`, `split`, `smart`, `center`, `landscape`) | `analyze_faces_in_video()`, `build_reframing_filter()` |
| `core/compositor.py` | Single-pass FFmpeg/NVENC clip renderer (`-14 LUFS` loudnorm, audio fades, ASS burn-in, 9:16 cover `_thumb.jpg` extraction) | `render_vertical_clip()` |
| `core/post_pack.py` | Generates copy-paste ready `POST_PACK.md` and `metadata.json` with fair-use credits and sanitized metadata | `write_post_pack()` |
| `core/discovery.py` | Channel-agnostic YouTube breakout video scouting via Google Trends RSS + Gemini query generation + YouTube protobuf view-velocity sorting | `discover_viral_videos()`, `fetch_viral_candidates()`, `brainstorm_niche_angles()`, `scout_brainstorm_angle()` |
| `core/taste_profile.py` | Thread-safe atomic taste memory (`data/taste_profile.json`) combining pinned vibes, past `exports/`, liked angles, and disliked signals | `load_taste_profile()`, `save_taste_profile()`, `record_feedback()`, `build_taste_prompt_context()` |
| `core/cancel.py` | Cooperative job cancellation & Windows sleep inhibition, terminates active FFmpeg/child `Popen` handles within 1s | `register_job_cancel_token()`, `request_job_cancel()`, `run_cancellable_cmd()`, `prevent_windows_system_sleep()` |

---

## 3. End-to-End Processing Pipeline

1. **Ingestion & Disk Caching (`core/ingest.py`)**
   - Cache key is YouTube 11-char ID or MD5 of local file header+size (`downloads/<cache_id>/`).
   - Stores `master.mp4`, `proxy_360p.mp4` (2 FPS, 360p, **`-g 4` = 2-second keyframe interval**), and `meta.json`.
   - Re-running the same video skips download/transcode entirely.
2. **Stage 1 — Multi-Signal Timeline (`core/signals.py`)**
   - Builds 1Hz curves for `audience` (YouTube heatmap + positive slope), `vocal` (300–3400Hz bandpass RMS + onset), and `visual` (2fps proxy frame diffs).
   - Weighted fusion: `0.45*audience + 0.35*vocal + 0.20*visual` (or `0.60*vocal + 0.40*visual` when no heatmap exists).
3. **Pre-Stage 2 — Transcript Grounding (`core/analyzer.py`)**
   - Runs `extract_transcript_and_segments(..., model_size="large-v3-turbo")` once on the proxy audio and caches to `downloads/<cache_id>/proxy_transcript.json`.
   - Injects `[local_start - local_end]` transcript lines into each 6-minute window prompt so Gemini anchors timestamps directly to spoken words.
4. **Stage 2 — Parallel Rolling Window Mapping (`core/analyzer.py`)**
   - Splits videos > 480s into overlapping 360s windows (45s overlap, up to 16 windows, 3 worker threads).
   - Re-encodes each sliced chunk with `h264_nvenc -g 4` (never `-c copy`) to prevent keyframe snap drift.
   - Enforces **22.0s–45.0s** duration rules in schema, prompt, and window bounds clamping.
5. **Stage 3 — Dedupe, Global Reduce & SEO Synthesis (`core/analyzer.py`, `core/guardrails.py`, `core/tag_sanitizer.py`)**
   - `is_true_duplicate()` rejects genuine time overlap (`inter > 3s` and `IoU > 0.25` or `inter > 8s`) while preserving back-to-back listicle segments.
   - Clamps final timestamps via `validate_and_clamp_boundaries(..., min_duration=22.0, max_duration=45.0)`.
   - Sanitizes banners (`sanitize_hook_banner_v2`), titles (`build_clean_title`), and 5-tag Instagram / YouTube Studio bundles (`build_clean_tags`).
6. **Stage 4 — Single-Pass Render (`core/compositor.py`, `core/subtitles.py`, `core/smart_crop.py`)**
   - Extracts 16kHz mono audio for the candidate window; for `game` content, runs optional Demucs vocal separation (`isolate_vocals_for_asr`).
   - Runs Faster-Whisper word-level alignment + `snap_speech_boundaries()` (head/tail filler trimming guarded by `>= 22.0s` head floor and `>= 20.0s` tail floor).
   - Grounding guardrail (`refine_and_ground_clip`) removes hallucinated tropes and malformed banners.
   - Generates `.ass` karaoke/minimal subtitle overlay + top hook pill.
   - Single-pass seeks directly into `master.mp4` (`-ss ... -t ... -i master.mp4`), applies OpenCV/FFmpeg reframing filter + `-14 LUFS` EBU R128 loudness normalization + fades, encodes via `h264_nvenc` (with `libx264` fallback), and captures a 9:16 `_thumb.jpg`.
7. **Stage 5 — Export Packaging (`core/post_pack.py`)**
   - Saves clips, `.ass`, `.jpg`, `metadata.json`, and `POST_PACK.md` under `exports/YYYY-MM-DD/HH-MM-SS_<Title>/`.

---

## 4. FastAPI Endpoints (`server.py`)

- `GET /` — Serves `static/index.html`
- `POST /api/generate` — Queues a YouTube URL generation job
- `POST /api/upload-and-generate` — Accepts local video upload and queues generation
- `POST /api/queue/add`, `GET /api/queue` — Multi-video batch queue management
- `GET /api/status/{job_id}` — Dual progress (`overall_progress`, `secondary_progress`), logs, and final results
- `POST /api/cancel/{job_id}` — Cancels queued/active job and kills FFmpeg child processes
- `GET /api/discover`, `GET /api/discover/profile`, `POST /api/discover/feedback` — Viral discovery & taste profile updates
- `POST /api/discover/brainstorm`, `POST /api/discover/scout-angle` — Brainstorm Studio (`My Taste`, `Adjacent`, `Wildcard`)
- `GET /api/history` — Lists previously generated export batches from `exports/`

---

## 5. Critical Fixes & Engineering Lessons (History)

### A. Zero Timestamp Drift Fix (v3.2)
- **Bug:** On long videos (>6 min), Windows 1+ drifted by +47s to +146s.
- **Root Cause:**
  1. `generate_analysis_proxy()` encoded at 2 FPS with NVENC's default 250-frame GOP (only 1 keyframe every **125 seconds**).
  2. `_map_single_window()` sliced chunks using `-c copy`, causing video to snap backward to the nearest keyframe while AAC audio cut accurately (causing >60s A/V desync inside the chunk).
  3. Gemini Flash-Lite drifted across raw 6-min video chunks without text timestamp anchors.
- **Fix:**
  - Added `"-g", "4"` (keyframe every 2 seconds at 2 FPS) in `core/ingest.py`.
  - Replaced `-c copy` in `_map_single_window()` with fast GPU re-encoding (`h264_nvenc -preset p1 -cq 34 -g 4`).
  - Cached Whisper transcript (`proxy_transcript.json`) and injected local `[start - end]` dialogue anchors into every window prompt.
- **Note:** Whenever changing proxy GOP settings, delete old `downloads/<id>/proxy_360p.mp4` so it regenerates (keep `master.mp4` to avoid re-downloading).

### B. YouTube HTTP 403 Forbidden (AV1 SABR Block)
- **Bug:** `yt-dlp` failed with `HTTP Error 403: Forbidden` on YouTube AV1 SABR streams.
- **Fix (`core/ingest.py`):** Format selector prioritizes AVC1 (H.264) + M4A (`bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a]/...`) with `'remote_components': ['ejs:github']` and Deno on PATH (`core/config.py`).

### C. Strict 22–45s Duration Enforcement
- **Context:** Earlier adaptive pacing (10–24s) let Gemini target 10–12s micro-clips and allowed `snap_speech_boundaries()` to trim clips down to ~8.5–10s.
- **Current Invariant:**
  - `core/schema.py`, `core/guardrails.py`, and `core/analyzer.py` enforce `min_duration = 22.0` and `max_duration = 45.0` (target 25–38s complete setup-to-payoff stories).
  - `core/subtitles.py` (`snap_speech_boundaries()`) enforces `>= 22.0s` remaining duration on head trimming and `>= 20.0s` remaining duration on tail trimming (`tail_scan_start >= start_offset + 19.5`).

### D. Tag & Subject Sanitization (`core/tag_sanitizer.py`)
- `extract_primary_subject()` parses parenthetical subjects `(GTA 6)`, delimiter prefixes `GTA 6: ...`, and `"in <Subject>"` clauses before falling back to title prefix words.
- **Ellipsis Edge Case Fixed:** Titles like `"EVERY EASTER EGG in GTA 6... 2026"` previously failed the `"in <Subject>"` regex because `.` wasn't in the stop lookahead (`[!?\.(\|\-—]|$`), causing `#EVERYEASTEREGG` to occupy Hashtag #1 instead of `#GTA6`. Fixed in `core/tag_sanitizer.py`.
- `normalize_hashtag()` enforces `3 <= len(compact) <= 28` to block concatenated multi-tag blobs, and `post_pack.py` skips word-splitting `on_screen_hook` when `>= 6` LLM YouTube tags already exist.

### E. VRAM Management (`core/audio_isolation.py` & `core/subtitles.py`)
- RTX 4050 (6 GB VRAM) runs both `faster-whisper` and `htdemucs`. Both share `_WHISPER_LOCK`, and `isolate_vocals_for_asr()` moves `_DEMUCS_MODEL` back to CPU and clears `torch.cuda.empty_cache()` in a `finally` block after each clip.

### F. Windows / PowerShell Operational Notes
- Always activate or invoke Python via `.venv\Scripts\python.exe`.
- In PowerShell 5.1, use `;` (not `&&`) between commands, and avoid unescaped `&` (e.g., `&H0000FFFF&`) or nested double quotes in `-Command` inline strings; pass JSON payloads via Python scripts or single-quoted PowerShell literals carefully.
- `prevent_windows_system_sleep()` keeps Windows awake during long batch renders.

---

## 6. Running & Maintenance Commands

```powershell
# Start Web Studio Dashboard (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe server.py

# Run via CLI
.\.venv\Scripts\python.exe clip_station.py "https://www.youtube.com/watch?v=VIDEO_ID" --content-type game --style blur --subtitles karaoke --language english --clips 8

# Compile-check all modified Python modules
.\.venv\Scripts\python.exe -m py_compile server.py clip_station.py core\*.py
```

---

## 7. Git Hygiene Rules

- **Never commit:** `.env`, `downloads/`, `exports/`, `temp/`, `data/` (`taste_profile.json`), `scratch/`, `repomix-output.xml`, `.venv/`, or media/subtitle artifacts (`*.mp4`, `*.ass`, `*.jpg`, `*.wav`, etc.).
- `core/haarcascade_frontalface_default.xml` is tracked intentionally so face tracking works out-of-the-box offline.
