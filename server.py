import os
import sys
import re
import json
import time
import uuid
import shutil
import threading
from queue import Queue
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, BackgroundTasks, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure utf-8 output on Windows console
if sys.stdout:
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from core.config import BASE_DIR, EXPORTS_DIR, TEMP_DIR, GEMINI_API_KEY, HAS_NVENC
from core.ingest import download_video
from core.analyzer import analyze_video_moments
from core.compositor import render_vertical_clip
from core.post_pack import write_post_pack
from core.cancel import (
    JobCancelledError,
    register_job_cancel_token,
    request_job_cancel,
    is_job_cancelled,
    cleanup_job_cancel_token,
    prevent_windows_system_sleep,
    check_cancelled,
)

app = FastAPI(title="LocalReach.io")

# Serve exported videos statically
app.mount("/exports", StaticFiles(directory=str(EXPORTS_DIR)), name="exports")

# Thread-safe in-memory job state tracker
jobs = {}
jobs_lock = threading.Lock()

def record_job(job_id: str, initial_data: dict):
    with jobs_lock:
        if len(jobs) > 50:
            old_keys = list(jobs.keys())[:-40]
            for k in old_keys:
                jobs.pop(k, None)
        jobs[job_id] = initial_data

def set_job_field(job_id: str, **kwargs):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(kwargs)

def get_job_copy(job_id: str):
    with jobs_lock:
        if job_id in jobs:
            return dict(jobs[job_id])
    return None

class GenerationRequest(BaseModel):
    url: str
    content_type: str = "general" # "general", "movie", "game"
    style: str = "blur" # "blur" (16:9 in 9:16 shorts), "fit", "smart", "split_game", "split", "center", "landscape"
    subtitle_style: str = "karaoke" # "karaoke", "minimal", "none"
    subtitle_language: str = "hinglish" # "hinglish" (colloquial Hindi in English alphabet) or "english"
    highlight_color: str = "&H0000FFFF&" # Yellow
    model_name: str = "gemini-3.5-flash-lite"
    gemini_api_key: str = ""
    force_local: bool = False
    clip_count: int = Field(default=5, ge=0, le=25) # 0 = Auto (All Hotspots), 3..25

def process_video_pipeline(
    job_id: str,
    source_input: str, # YouTube URL or local file path
    content_type: str,
    style: str,
    subtitle_style: str,
    highlight_color: str,
    model_name: str,
    gemini_api_key: str,
    force_local: bool,
    clip_count: int = 5,
    subtitle_language: str = "hinglish"
):
    work_dir = TEMP_DIR / job_id
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ==========================================
        # STEP 1: INGESTION (0% - 25% Overall)
        # ==========================================
        set_job_field(
            job_id,
            current_step=1,
            step_name="Step 1/5: Ingestion & Analysis Proxy",
            overall_progress=5,
            secondary_progress=10,
            secondary_message="Preparing video ingestion..."
        )

        def ingest_progress(pct: float, msg: str):
            set_job_field(
                job_id,
                secondary_progress=round(pct, 1),
                secondary_message=msg,
                overall_progress=round(5 + (pct / 100.0) * 20, 1)
            )

        master_mp4, proxy_mp4, meta = download_video(source_input, work_dir, progress_callback=ingest_progress, job_id=job_id)
        
        # Date-organized export structure: exports/YYYY-MM-DD/HH-MM-SS_{clean_title}
        date_str = datetime.now().strftime("%Y-%m-%d")
        time_str = datetime.now().strftime("%H-%M-%S")
        safe_title = re.sub(r'[^a-zA-Z0-9_\- ]', '', meta.get("title", "Video"))[:35].strip().replace(" ", "_")
        folder_name = f"{time_str}_{safe_title}" if safe_title else f"{time_str}_{job_id}"
        export_dir = EXPORTS_DIR / date_str / folder_name
        export_dir.mkdir(parents=True, exist_ok=True)
        rel_url = f"/exports/{date_str}/{folder_name}"

        set_job_field(
            job_id,
            video_title=meta.get("title", "Video"),
            overall_progress=25,
            secondary_progress=100,
            secondary_message=f"Ingestion complete: '{meta.get('title')}' ({meta.get('duration')}s)",
            export_dir=rel_url,
            export_path=str(export_dir),
            date_folder=date_str
        )

        check_cancelled(job_id)

        # ==========================================
        # STEP 2: AI HOOK & RETENTION ANALYSIS (25% - 50% Overall)
        # ==========================================
        api_key = gemini_api_key.strip() or GEMINI_API_KEY
        is_local = force_local or not api_key

        sec_msg = (
            f"Analyzing with Faster-Whisper + {content_type.capitalize()} moment scorer..."
            if is_local else
            f"Watching proxy with {model_name} for {content_type} viral moments..."
        )

        set_job_field(
            job_id,
            current_step=2,
            step_name=f"Step 2/5: AI Viral Hook Detection ({content_type.upper()})",
            overall_progress=30,
            secondary_progress=20,
            secondary_message=sec_msg
        )

        # Determine target clips count (intelligent auto-scaling if 0/auto)
        if clip_count <= 0:
            from core.hotspots import extract_youtube_heatmap_hotspots, extract_chapter_hotspots
            heat = extract_youtube_heatmap_hotspots(meta) if meta else []
            ch = extract_chapter_hotspots(meta) if meta else []
            available_hotspots = max(len(heat), len(ch))
            
            vid_dur = meta.get("duration", 0) if meta else 0
            if available_hotspots >= 10:
                target_clips = min(20, available_hotspots)
            elif available_hotspots >= 5:
                target_clips = available_hotspots
            elif vid_dur >= 3600:
                target_clips = 12
            elif vid_dur >= 1800:
                target_clips = 10
            elif vid_dur >= 600:
                target_clips = 6
            else:
                target_clips = 5
        else:
            target_clips = clip_count

        set_job_field(job_id, secondary_progress=50)
        analysis = analyze_video_moments(
            proxy_mp4,
            api_key=api_key,
            model_name=model_name,
            video_title=meta.get("title", ""),
            force_local=force_local,
            metadata=meta,
            target_clips=target_clips,
            content_type=content_type,
            language_mode=subtitle_language,
            job_id=job_id,
        )
        
        total_clips = len(analysis.clips)
        set_job_field(
            job_id,
            total_clips=total_clips,
            overall_progress=50,
            secondary_progress=100,
            secondary_message=f"Found {total_clips} viral moments! ({content_type.capitalize()}: {analysis.dominant_theme})"
        )

        check_cancelled(job_id)

        # ==========================================
        # STEP 3 & 4: RENDERING (50% - 90% Overall, 2x Parallel)
        # ==========================================
        set_job_field(
            job_id,
            current_step=3,
            step_name=f"Step 3/5: Reframing ({style}) & Subtitle Alignment",
            overall_progress=52,
            secondary_progress=0
        )

        successful_clips = []
        completed_lock = threading.Lock()
        completed_count = 0
        clip_progress = {i: 0.0 for i in range(total_clips)}

        def _render_one_clip(item):
            nonlocal completed_count
            idx, c = item
            clip_num = idx + 1
            
            def clip_render_progress(sub_pct: float, sub_msg: str):
                with completed_lock:
                    clip_progress[idx] = sub_pct
                    avg_secondary = sum(clip_progress.values()) / max(1, total_clips)
                    cur_overall = min(90.0, round(50.0 + (avg_secondary / 100.0) * 40.0, 1))
                    cur_step = 4 if any(p >= 75 for p in clip_progress.values()) else 3
                    set_job_field(
                        job_id,
                        current_step=cur_step,
                        secondary_progress=round(avg_secondary, 1),
                        secondary_message=f"Rendering {completed_count}/{total_clips} done — Clip #{clip_num}: {sub_msg}",
                        overall_progress=cur_overall
                    )

            render_vertical_clip(
                master_video_path=master_mp4,
                clip=c,
                output_dir=export_dir,
                video_title=meta.get("title", ""),
                content_type=content_type,
                api_key=api_key,
                reframing_style=style,
                highlight_color=highlight_color,
                subtitle_style=subtitle_style,
                subtitle_language=subtitle_language,
                progress_callback=clip_render_progress,
                job_id=job_id,
            )
            with completed_lock:
                completed_count += 1
                clip_progress[idx] = 100.0
                avg_secondary = sum(clip_progress.values()) / max(1, total_clips)
                cur_overall = min(90.0, round(50.0 + (avg_secondary / 100.0) * 40.0, 1))
                set_job_field(
                    job_id,
                    secondary_progress=round(avg_secondary, 1),
                    overall_progress=cur_overall,
                    secondary_message=f"Rendered {completed_count}/{total_clips} clips!"
                )
            return c

        clip_items = list(enumerate(analysis.clips))
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_item = {executor.submit(_render_one_clip, item): item for item in clip_items}
            for fut in as_completed(future_to_item):
                orig_idx, orig_c = future_to_item[fut]
                try:
                    res_c = fut.result()
                    successful_clips.append(res_c)
                except JobCancelledError:
                    raise
                except Exception as clip_err:
                    print(f"  [!] Warning: Clip #{orig_idx + 1} failed to render ({clip_err}). Skipping clip.")
                    set_job_field(
                        job_id,
                        secondary_message=f"Clip #{orig_idx + 1}/{total_clips} skipped ({str(clip_err)[:45]})..."
                    )

        if not successful_clips:
            raise RuntimeError("All clip renders failed. Check source video format.")

        successful_clips.sort(key=lambda x: x.clip_number)
        analysis.clips = successful_clips
        set_job_field(job_id, total_clips=len(successful_clips))

        # ==========================================
        # STEP 5: POST PACK & PACKAGING (90% - 100% Overall)
        # ==========================================
        set_job_field(
            job_id,
            current_step=5,
            step_name="Step 5/5: Generating SEO & Algorithm Post Pack",
            overall_progress=92,
            secondary_progress=50,
            secondary_message="Formatting YouTube Shorts tags and Instagram Explore context..."
        )
        
        write_post_pack(
            analysis,
            export_dir,
            source_input,
            video_title=meta.get("title", ""),
            job_id=job_id,
            relative_export_dir=rel_url,
            channel_credit=meta.get("channel", "")
        )

        meta_file = export_dir / "metadata.json"
        results_data = None
        if meta_file.exists():
            try:
                results_data = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        set_job_field(
            job_id,
            status="completed",
            overall_progress=100,
            secondary_progress=100,
            step_name=f"✓ Completed! {len(successful_clips)} Viral Clips Ready",
            secondary_message=f"All {len(successful_clips)} clips rendered and organized in exports/{date_str}/{folder_name}!",
            export_dir=rel_url,
            results=results_data
        )

    except JobCancelledError as e:
        set_job_field(
            job_id,
            status="cancelled",
            step_name="Cancelled",
            secondary_message="Job was cancelled by user."
        )
    except Exception as e:
        set_job_field(
            job_id,
            status="failed",
            step_name="Failed",
            secondary_message=str(e)
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if source_input and Path(source_input).parent == (TEMP_DIR / "uploads"):
            try:
                Path(source_input).unlink(missing_ok=True)
            except Exception:
                pass

_BATCH_QUEUE: Queue = Queue()
_QUEUE_STATE: list[dict] = []
_QUEUE_LOCK = threading.Lock()

def _queue_worker():
    while True:
        item = _BATCH_QUEUE.get()
        job_id = item["meta"]["job_id"]
        try:
            if is_job_cancelled(job_id):
                with _QUEUE_LOCK:
                    item["meta"]["queue_status"] = "cancelled"
                set_job_field(job_id, status="cancelled", step_name="Cancelled", secondary_message="Removed from queue before start.")
                continue

            with _QUEUE_LOCK:
                item["meta"]["queue_status"] = "running"

            with prevent_windows_system_sleep():
                process_video_pipeline(**item["kwargs"])

            final_state = get_job_copy(job_id) or {}
            with _QUEUE_LOCK:
                st = final_state.get("status")
                if st == "cancelled":
                    item["meta"]["queue_status"] = "cancelled"
                elif st == "failed":
                    item["meta"]["queue_status"] = f"failed: {final_state.get('secondary_message', 'error')[:60]}"
                else:
                    item["meta"]["queue_status"] = "done"
                if final_state.get("video_title"):
                    item["meta"]["title"] = final_state["video_title"]
        except Exception as e:
            with _QUEUE_LOCK:
                item["meta"]["queue_status"] = f"failed: {str(e)[:60]}"
        finally:
            cleanup_job_cancel_token(job_id)
            _BATCH_QUEUE.task_done()

threading.Thread(target=_queue_worker, daemon=True).start()

@app.post("/api/cancel/{job_id}")
def api_cancel_job(job_id: str):
    request_job_cancel(job_id)
    set_job_field(
        job_id,
        status="cancelling",
        step_name="Stopping job...",
        secondary_message="Terminating active worker and cleaning up temp files..."
    )
    with _QUEUE_LOCK:
        for item in _QUEUE_STATE:
            if item["job_id"] == job_id and item["queue_status"] == "queued":
                item["queue_status"] = "cancelled"
                set_job_field(job_id, status="cancelled", step_name="Cancelled", secondary_message="Removed from queue.")
    return {"ok": True, "job_id": job_id}

@app.post("/api/queue/add")
def add_to_queue(req: GenerationRequest):
    job_id = f"batch_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    register_job_cancel_token(job_id)
    record_job(job_id, {
        "job_id": job_id, "status": "queued", "current_step": 1, "total_steps": 5,
        "step_name": "Queued in Batch Worker...", "overall_progress": 0,
        "secondary_progress": 0, "secondary_message": "Waiting for active job to finish...",
        "video_title": req.url, "created_at": time.time(), "results": None
    })
    meta = {"job_id": job_id, "url": req.url, "content_type": req.content_type, "queue_status": "queued", "title": req.url}
    with _QUEUE_LOCK:
        _QUEUE_STATE.append(meta)
        pending_pos = sum(1 for x in _QUEUE_STATE if x["queue_status"] in ("queued", "running"))
    _BATCH_QUEUE.put({
        "meta": meta,
        "kwargs": dict(
            job_id=job_id, source_input=req.url, content_type=req.content_type,
            style=req.style, subtitle_style=req.subtitle_style,
            highlight_color=req.highlight_color, model_name=req.model_name,
            gemini_api_key=req.gemini_api_key, force_local=req.force_local,
            clip_count=req.clip_count, subtitle_language=req.subtitle_language
        )
    })
    return {"job_id": job_id, "queue_position": pending_pos}

@app.get("/api/queue")
def get_queue():
    with _QUEUE_LOCK:
        snapshot = [dict(x) for x in _QUEUE_STATE[-15:]]

    active_running_id = None
    for entry in snapshot:
        j = get_job_copy(entry["job_id"])
        if j:
            entry["overall_progress"] = j.get("overall_progress", 0)
            entry["secondary_progress"] = j.get("secondary_progress", 0)
            entry["step_name"] = j.get("step_name", "")
            entry["secondary_message"] = j.get("secondary_message", "")
            entry["current_step"] = j.get("current_step", 1)
            if j.get("video_title"):
                entry["title"] = j["video_title"]
        if entry.get("queue_status") == "running":
            active_running_id = entry["job_id"]
    return {"active_job_id": active_running_id, "items": snapshot}

@app.post("/api/generate")
def start_generation(req: GenerationRequest):
    job_id = f"batch_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    register_job_cancel_token(job_id)
    record_job(job_id, {
        "job_id": job_id,
        "status": "queued",
        "current_step": 1,
        "total_steps": 5,
        "step_name": f"Queued ({req.content_type.capitalize()})...",
        "overall_progress": 0,
        "secondary_progress": 0,
        "secondary_message": "Queued in Unified GPU Worker...",
        "video_title": req.url,
        "created_at": time.time(),
        "results": None
    })
    meta = {"job_id": job_id, "url": req.url, "content_type": req.content_type, "queue_status": "queued", "title": req.url}
    with _QUEUE_LOCK:
        _QUEUE_STATE.append(meta)
    _BATCH_QUEUE.put({
        "meta": meta,
        "kwargs": dict(
            job_id=job_id, source_input=req.url, content_type=req.content_type,
            style=req.style, subtitle_style=req.subtitle_style,
            highlight_color=req.highlight_color, model_name=req.model_name,
            gemini_api_key=req.gemini_api_key, force_local=req.force_local,
            clip_count=req.clip_count, subtitle_language=req.subtitle_language
        )
    })
    return {"job_id": job_id, "status": "queued"}

@app.post("/api/upload-and-generate")
def upload_and_generate(
    video_file: UploadFile = File(...),
    content_type: str = Form("general"),
    style: str = Form("blur"),
    subtitle_style: str = Form("karaoke"),
    subtitle_language: str = Form("hinglish"),
    highlight_color: str = Form("&H0000FFFF&"),
    model_name: str = Form("gemini-3.5-flash-lite"),
    gemini_api_key: str = Form(""),
    force_local: bool = Form(False),
    clip_count: int = Form(5)
):
    job_id = f"batch_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    upload_dir = TEMP_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    file_ext = Path(video_file.filename).suffix or ".mp4"
    saved_file = upload_dir / f"{job_id}{file_ext}"

    # Stream file to disk in worker thread (non-blocking)
    with open(saved_file, "wb") as buffer:
        shutil.copyfileobj(video_file.file, buffer)

    register_job_cancel_token(job_id)
    record_job(job_id, {
        "job_id": job_id,
        "status": "queued",
        "current_step": 1,
        "total_steps": 5,
        "step_name": f"Step 1/5: Upload Complete — Processing {content_type.capitalize()}...",
        "overall_progress": 5,
        "secondary_progress": 100,
        "secondary_message": f"Saved uploaded file: {video_file.filename}",
        "video_title": Path(video_file.filename).stem,
        "created_at": time.time(),
        "results": None
    })
    meta = {"job_id": job_id, "url": video_file.filename, "content_type": content_type, "queue_status": "queued", "title": Path(video_file.filename).stem}
    with _QUEUE_LOCK:
        _QUEUE_STATE.append(meta)
    _BATCH_QUEUE.put({
        "meta": meta,
        "kwargs": dict(
            job_id=job_id, source_input=str(saved_file), content_type=content_type,
            style=style, subtitle_style=subtitle_style,
            highlight_color=highlight_color, model_name=model_name,
            gemini_api_key=gemini_api_key, force_local=force_local,
            clip_count=clip_count, subtitle_language=subtitle_language
        )
    })
    return {"job_id": job_id, "status": "queued"}

def find_export_by_job_id(job_id: str):
    if not EXPORTS_DIR.exists():
        return None, None
    old_path = EXPORTS_DIR / job_id
    if old_path.exists() and (old_path / "metadata.json").exists():
        return old_path, f"/exports/{job_id}"
    
    for meta_file in EXPORTS_DIR.glob("*/*/metadata.json"):
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            if data.get("job_id") == job_id or job_id in meta_file.parent.name:
                rel = meta_file.parent.relative_to(EXPORTS_DIR).as_posix()
                return meta_file.parent, f"/exports/{rel}"
        except Exception:
            continue
    return None, None

@app.get("/api/status/{job_id}")
def get_status(job_id: str):
    active_job = get_job_copy(job_id)
    if active_job:
        if active_job.get("status") == "completed" and active_job.get("export_path"):
            meta_file = Path(active_job["export_path"]) / "metadata.json"
            if meta_file.exists():
                try:
                    active_job["results"] = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return active_job

    folder, rel_url = find_export_by_job_id(job_id)
    if folder:
        meta_file = folder / "metadata.json"
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        return {
            "job_id": job_id,
            "status": "completed",
            "current_step": 5,
            "total_steps": 5,
            "step_name": "✓ Completed",
            "overall_progress": 100,
            "secondary_progress": 100,
            "secondary_message": f"Loaded from {folder.relative_to(EXPORTS_DIR).as_posix()}",
            "video_title": data.get("title", ""),
            "export_dir": rel_url,
            "results": data
        }
    raise HTTPException(status_code=404, detail="Job not found")

class BrainstormRequest(BaseModel):
    seed_thought: str = ""
    region: str = "IN"
    mode: str = "adjacent"    # "for_you" | "adjacent" | "wildcard"
    riff_from: str = ""
    api_key: str = ""

class ScoutAngleRequest(BaseModel):
    niche_title: str
    queries: list[str]
    category: str = "game"
    region: str = "IN"
    timeframe: str = "week"
    min_score: int = 90
    api_key: str = ""

class FeedbackRequest(BaseModel):
    action: str               # "like" | "dislike" | "pin" | "unpin"
    video_id: str = ""
    title: str = ""
    channel: str = ""
    vibe: str = ""

@app.get("/api/discover")
def api_discover(
    region: str = "IN",
    category: str = "game",
    min_score: int = 90,
    timeframe: str = "week",
    topic: str = "",
    refresh: bool = False,
    api_key: str = ""
):
    from core.discovery import discover_viral_videos
    result = discover_viral_videos(
        region=region,
        category=category,
        min_score=min_score,
        timeframe=timeframe,
        custom_topic=topic,
        force_refresh=refresh,
        api_key=api_key,
    )
    return {
        "region": region.upper(),
        "category": category.lower(),
        "timeframe": timeframe.lower(),
        "topic": topic,
        "min_score": min_score,
        "queries_used": result.get("queries_used", []),
        "items": result.get("items", []),
    }

@app.get("/api/discover/profile")
def api_get_taste_profile():
    from core.taste_profile import load_taste_profile, extract_recent_export_history
    return {
        "profile": load_taste_profile(),
        "recent_clips_count": len(extract_recent_export_history(limit=12)),
    }

@app.post("/api/discover/feedback")
def api_discover_feedback(req: FeedbackRequest):
    from core.taste_profile import record_feedback
    updated = record_feedback(
        action=req.action, video_id=req.video_id, title=req.title, channel=req.channel, vibe=req.vibe
    )
    return {"ok": True, "profile": updated}

@app.post("/api/discover/brainstorm")
def api_discover_brainstorm(req: BrainstormRequest):
    from core.discovery import brainstorm_niche_angles
    return brainstorm_niche_angles(
        seed_thought=req.seed_thought,
        region=req.region,
        mode=req.mode,
        riff_from=req.riff_from,
        api_key=req.api_key,
    )

@app.post("/api/discover/scout-angle")
def api_discover_scout_angle(req: ScoutAngleRequest):
    from core.discovery import scout_brainstorm_angle
    return scout_brainstorm_angle(
        queries=req.queries,
        niche_title=req.niche_title,
        category=req.category,
        region=req.region,
        timeframe=req.timeframe,
        min_score=req.min_score,
        api_key=req.api_key,
    )

@app.get("/api/history")
def get_history():
    history = []
    if EXPORTS_DIR.exists():
        meta_files = list(EXPORTS_DIR.glob("*/metadata.json")) + list(EXPORTS_DIR.glob("*/*/metadata.json"))
        meta_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for meta_file in meta_files:
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                folder = meta_file.parent
                rel_path = folder.relative_to(EXPORTS_DIR).as_posix()
                date_label = folder.parent.name if folder.parent != EXPORTS_DIR else "Legacy"
                history.append({
                    "job_id": data.get("job_id", folder.name),
                    "export_dir": f"/exports/{rel_path}",
                    "date": date_label,
                    "folder_name": folder.name,
                    "title": data.get("title", "Video"),
                    "clip_count": len(data.get("clips", [])),
                    "summary": data.get("summary", "")
                })
            except Exception:
                continue
    return history

@app.get("/", response_class=HTMLResponse)
def index():
    html_path = BASE_DIR / "static" / "index.html"
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return "<h1>LocalReach.io Server Running</h1>"

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
