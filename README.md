# ⚡ LocalReach.io (AI Shorts & Reels Studio v3.0)

A local-first, GPU-accelerated video repurposing engine powered by **Google Gemini 3.5 Flash-Lite**, **OpenCV Haar Cascade Face Tracking**, **Faster-Whisper (CUDA large-v3-turbo / medium)**, and **NVIDIA RTX NVENC**.

Feed it any YouTube URL or local long-form video (Movies, Gameplay recordings, Podcasts, Talks), or scout high-velocity videos directly in the **Discover Viral** tab. LocalReach automatically extracts narrative-complete vertical 9:16 Shorts/Reels with:

- **🧠 Brainstorm Studio & Open Exploration Discovery:**
  - **3 Creative Exploration Modes:**
    - `🎯 My Taste`: Deep-dives into your established preferences, favorite games, and past winning clip angles.
    - `🧭 Adjacent`: Scouts logically adjacent subcultures, emerging creator formats, and crossover niches.
    - `🎲 Wildcard`: Discovers high-virality, unexpected concepts, contrarian takes, and off-beat viral hooks.
  - **Live Google Trends RSS Scout:** Zero-API-key real-time trend ingestion (`trends.google.com/trending/rss`) for India (🇮🇳) and Global (🌍).
  - **Zero Hardcoded Channels:** 100% dynamic, channel-agnostic search query generation via Gemini 3.5 Flash-Lite.
  - **YouTube Breakout Velocity Sorting:** Single-encoded protobuf filters (`sp=CAMSBAgDEAE%3D` / `sp=CAMSBAgEEAE%3D`) forcing YouTube to surface This Week / This Month breakout videos sorted strictly by view count velocity.
  - **1-Video-Per-Channel Diversity Cap:** Guarantees 9 completely distinct creators per discovery grid with refresh rotation.
  - **Custom Topic Exploration:** Enter any custom niche (e.g. `"horror games"`, `"anime ending explained"`, `"AI startups"`) to scout on demand.
  - **💾 Local Taste Profile Memory (`data/taste_profile.json`):** Thread-safe atomic memory that auto-learns from your rendered `exports/` and interactive feedback (**✨ Riff**, **✕ Skip**, **📌 Pin Vibe**), steering Gemini to surface what you love while avoiding what you dislike.
- **🔥 Multi-Video Batch Queue:**
  - One-click **+ Queue** button on discovered candidate cards or custom URLs to process multiple videos sequentially in the background hands-free.
  - Live Queue Drawer with real-time status tracking (`queued`, `running`, `done`, `failed`) and one-click **🎬 View Clips** instant handoff.
- **🎬 Genre-Adaptive Intelligence (Movies, Gaming & Podcasts):**
  - **Movies & Cinema:** Detects iconic confrontation dialogues, emotional climaxes, plot twists, and famous scene quotes with movie-tailored SEO tags and curiosity hooks.
  - **Gaming & Esports:** Extracts 1v4/1v5 clutch moments, insane snipes, hilarious fails, boss fights, and hype gameplay highlights with gaming tags and streamer voice isolation.
  - **Podcasts & Talks:** Finds self-contained questions, mind-opening facts, and thought leadership hooks.
- **📐 16:9 to 9:16 Aspect Ratio Reframing Options:**
  - **🌫️ Blurred Canvas (Recommended for Movies & Games):** Preserves the full 16:9 widescreen frame in the center while dynamically blurring the top and bottom canvas—preventing any chopped gameplay HUD or cinematic framing!
  - **⏹️ Smart Square Frame:** 1:1 square crop dynamically tracking speaker faces with blurred 9:16 canvas.
  - **⬛ Cinematic Fit:** Centers 16:9 video with clean black bars (Letterbox).
  - **🎮 Gaming Split:** Top Facecam Zoom + Bottom 16:9 Gameplay (Streamer layout).
  - **🎯 Face Track Crop:** Auto-centers active faces in vertical 9:16 via OpenCV Haar Cascade.
  - **📐 Direct Center Crop:** Straight 9:16 center slice.
  - **🖥️ Original 16:9 Landscape:** Exports in standard 1920x1080 widescreen for standard YouTube/X posts.
- **✨ Subtitles & Speech Isolation:**
  - **🇮🇳 Colloquial Hinglish & 🌐 English Translation:** Native transcription routing (`large-v3-turbo` for Hinglish, `medium` for English translation) with Pydantic structured refinement (`SegmentFixList`) for 0ms drift.
  - **🎙️ Streamer-Only Voice Isolation:** RMS gating filters out quiet in-game NPC dialogue; optional Demucs vocal separation offloads from CUDA to safeguard RTX VRAM.
  - **🔥 Animated Karaoke (Hormozi):** Active word-by-word pop-scale highlighting with pause-aware chunking and customizable color palette.
  - **💬 Minimal Bottom:** Smaller, sleek bottom captions that don't block game HUDs or movie action.
  - **🚫 Clean Video:** No captions burned in.
- **🎛️ Broadcast Mastering & Visual Assets:**
  - **-14 LUFS EBU R128 Loudness Normalization:** Industry-standard audio mastering preventing platform volume attenuation.
  - **🖼️ Ready-to-Upload 9:16 Cover Thumbnails:** Extracts pristine 1080x1920 vertical cover JPGs with burned-in blurred background and Top Hook Pill.
- **📊 2026 4-Pillar Virality Scorecard:**
  - Precise **22 to 42 second** clip durations for maximum platform completion rate.
  - Quantitative ratings across 4 pillars: **3s Hook**, **Pacing**, **DM Shareability**, and **Payoff/Satisfaction**.
  - Instagram 2026 **5-Hashtag compliance** and full privacy shielding (zero local file paths leaked).
- **📁 Date-Organized Export Management:**
  - Automatically groups rendered clips into clean chronological date folders (`exports/YYYY-MM-DD/HH-MM-SS_<Title>/`) with one-click download buttons.
  - Generates copy-paste ready `POST_PACK.md` and machine-readable `metadata.json`.

---

## 🛠️ Tech Stack & Architecture

- **Multimodal AI:** Gemini 3.5 Flash-Lite (Default, high-speed, structured JSON output) / Gemini 3.8 Flash / 100% Offline Whisper Fallback
- **Audio Processing:** `faster-whisper` (CUDA `int8_float16` with CPU fallback), `demucs` (htdemucs with shared lock and VRAM offload), FFmpeg `-14 LUFS` loudnorm
- **Face Tracking & Reframer:** OpenCV Haar Cascade (Offline, 100% local)
- **Compositor & Encoder:** FFmpeg with **NVIDIA NVENC (`h264_nvenc`)** for rendering 1080x1920 clips in seconds
- **Web Studio Dashboard:** FastAPI + Tailwind CSS dark-mode UI with live dual-progress metrics, Brainstorm Studio, and Batch Queue drawer

---

## 🚀 Quick Start

### 1. Configure Your Gemini API Key
Create a `.env` file in the project root (see `.env.example`):
```env
GEMINI_API_KEY=your_gemini_api_key_here
```
*(You can get a free API key at [Google AI Studio](https://aistudio.google.com/))*

> **Note:** If no API key is provided, the engine seamlessly falls back to 100% offline local transcription and heuristic virality scoring.

---

### 2. Method A: Web Studio Dashboard (Recommended)

Start the local web server:
```powershell
.\.venv\Scripts\python.exe server.py
```
*(Or double-click `start.bat`)*

Then open your browser at **`http://localhost:8000`**.

You can:
1. Select your content genre: **Movies & Cinema**, **Gaming & Esports**, or **Podcasts & Talks**.
2. Explore angles in **Brainstorm Studio** (`My Taste`, `Adjacent`, `Wildcard`) or scout candidate videos in **Discover Viral**.
3. Paste any YouTube URL or drop a local video file.
4. Choose your layout (**Blurred Canvas**, **Square Frame**, **Face Track**, **Cinematic Fit**, **Gaming Split**, **Direct Center**, or **Original 16:9**).
5. Choose subtitle style (**Animated Karaoke**, **Minimal Bottom**, or **Clean Video**) and language (**Hinglish** or **English Translation**).
6. Extract clips individually or add them to the **Batch Queue**.
7. Preview and download clips, 9:16 cover JPGs, and copy SEO captions directly.

---

### 3. Method B: Command Line (CLI)

Run directly on any YouTube video or local movie/game file:
```powershell
.\.venv\Scripts\python.exe clip_station.py "D:\Movies\Movie.mp4" --content-type movie --style blur
```
```powershell
.\.venv\Scripts\python.exe clip_station.py "https://www.youtube.com/watch?v=VIDEO_ID" --content-type game --style square --language hinglish
```

#### Optional CLI Flags:
- `--content-type`: `general` (podcast/talk), `movie` (cinema scenes), `game` (gameplay/clutch).
- `--style`: `blur` (16:9 in 9:16 blurred canvas), `square` (1:1 dynamic face center), `fit` (black bars), `smart` (face tracking), `split_game` (facecam + gameplay), `split` (podcast), `center` (crop), `landscape` (16:9).
- `--subtitles`: `karaoke` (Hormozi pop), `minimal` (clean bottom text), `none` (clean video).
- `--language`: `hinglish` (colloquial Romanized Hindi) or `english` (translated English).
- `--model`: `gemini-3.5-flash-lite` (default).
- `--color`: Subtitle highlight color in ASS hex (e.g. `&H0000FFFF&` for Yellow).
- `--clips`: Number of clips to extract (default: 5).
- `--local`: Force 100% local AI execution (zero external API calls).

---

## 🔒 Security & Privacy

- All video downloads, taste preferences (`data/`), and rendered clips stay on your local machine under `downloads/`, `data/`, and `exports/`.
- Zero local filesystem paths are leaked into public post packs or captions.
- Runs 100% locally with offline fallback support.
