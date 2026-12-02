import os
import re
import json
import shutil
import hashlib
import subprocess
from pathlib import Path
from typing import Callable, Optional
import yt_dlp
import cv2
from .config import get_ffmpeg_binary, HAS_NVENC, DOWNLOADS_DIR
from .cancel import check_cancelled, run_cancellable_cmd

def extract_cache_id(source: str) -> str:
    """Extracts YouTube ID or creates clean hash for caching."""
    yt_patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})"
    ]
    for p in yt_patterns:
        m = re.search(p, source)
        if m:
            return m.group(1)
            
    # For local paths, hash the first 2 MB + file size so re-uploading the same file reuses cache
    try:
        p = Path(source.strip().strip('"').strip("'"))
        if p.exists() and p.is_file():
            st = p.stat()
            with open(p, "rb") as f:
                head = f.read(2 * 1024 * 1024)
            return hashlib.md5(f"{st.st_size}_".encode("utf-8") + head).hexdigest()[:12]
    except Exception:
        pass
    return hashlib.md5(source.encode("utf-8")).hexdigest()[:12]

def generate_analysis_proxy(ffmpeg_bin: str, source_mp4: Path, proxy_mp4: Path, job_id: str = ""):
    """
    Generates a lightweight, highly-compressed 2 FPS 360p analysis proxy with mono 48k audio.
    Reduces proxy upload size by ~80%, speeding up Gemini upload and analysis dramatically.
    """
    base_vf = "fps=2,scale=-2:360"
    nvenc_cmd = [
        ffmpeg_bin, "-y", "-i", str(source_mp4),
        "-vf", base_vf,
        "-c:v", "h264_nvenc", "-preset", "p1", "-cq", "34", "-g", "4",
        "-c:a", "aac", "-ac", "1", "-b:a", "48k",
        str(proxy_mp4),
    ]
    cpu_cmd = [
        ffmpeg_bin, "-y", "-i", str(source_mp4),
        "-vf", base_vf,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "34", "-g", "4",
        "-c:a", "aac", "-ac", "1", "-b:a", "48k",
        str(proxy_mp4),
    ]
    if HAS_NVENC:
        try:
            run_cancellable_cmd(nvenc_cmd, job_id=job_id)
            return
        except subprocess.CalledProcessError:
            pass
    run_cancellable_cmd(cpu_cmd, job_id=job_id)

def download_video(
    source: str,
    work_dir: Path,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    job_id: str = ""
) -> tuple[Path, Path, dict]:
    """
    Ingests source video with PERSISTENT DISK CACHING.
    Returns direct paths to cached master and proxy files (zero redundant multi-GB disk copying).
    """
    ffmpeg_bin = get_ffmpeg_binary()
    cache_id = extract_cache_id(source)
    cache_folder = DOWNLOADS_DIR / cache_id
    cache_folder.mkdir(parents=True, exist_ok=True)

    cached_master = cache_folder / "master.mp4"
    cached_proxy = cache_folder / "proxy_360p.mp4"
    cached_meta_file = cache_folder / "meta.json"

    # ==========================================
    # 1. CHECK CACHE (INSTANT RE-USE)
    # ==========================================
    if cached_master.exists() and cached_master.stat().st_size > 1024 * 1024:
        if progress_callback:
            progress_callback(50.0, f"Found cached video on disk ({cache_id})! Loading instantly...")

        metadata = {}
        if cached_meta_file.exists():
            try:
                metadata = json.loads(cached_meta_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        if not metadata:
            cap = cv2.VideoCapture(str(cached_master))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                duration = int(frame_count / fps) if fps > 0 else 0
            finally:
                cap.release()

            metadata = {
                "title": f"Cached Video ({cache_id})",
                "channel": "Cached Media",
                "duration": duration,
                "id": cache_id
            }

        # Ensure proxy exists
        if not cached_proxy.exists() or cached_proxy.stat().st_size == 0:
            if progress_callback:
                progress_callback(80.0, "Generating 2fps analysis proxy for cached video...")
            generate_analysis_proxy(ffmpeg_bin, cached_master, cached_proxy, job_id=job_id)

        if progress_callback:
            progress_callback(100.0, f"Loaded from cache: '{metadata['title']}' (Download skipped!)")

        # Return cached files directly (no multi-GB shutil.copy2 needed)
        return cached_master, cached_proxy, metadata

    # ==========================================
    # 2. SOURCE IS LOCAL FILE (Movie or Game recording)
    # ==========================================
    clean_source = source.strip().strip('"').strip("'")
    source_path = Path(clean_source).resolve()
    
    if source_path.is_file() and source_path.exists():
        valid_extensions = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv", ".ts", ".wmv"}
        if source_path.suffix.lower() not in valid_extensions:
            raise ValueError(
                f"Unsupported video format: {source_path.suffix}. Must be one of: {', '.join(valid_extensions)}"
            )

        if progress_callback:
            progress_callback(30.0, f"Loading local media file: {source_path.name}...")

        # If already an MP4, symlink or copy to cached master once
        if source_path.suffix.lower() == ".mp4":
            if source_path.resolve() != cached_master.resolve():
                shutil.copy2(source_path, cached_master)
        else:
            # Transcode non-mp4 format to master.mp4 once
            conv_cmd = [
                ffmpeg_bin, "-y", "-i", str(source_path),
                "-c:v", "copy", "-c:a", "aac",
                str(cached_master)
            ]
            run_cancellable_cmd(conv_cmd, job_id=job_id)

        cap = cv2.VideoCapture(str(cached_master))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            duration = int(frame_count / fps) if fps > 0 else 0
        finally:
            cap.release()

        metadata = {
            "title": source_path.stem.replace("_", " ").title(),
            "channel": "Local Video",
            "duration": duration,
            "id": cache_id
        }
    else:
        # ==========================================
        # 3. DOWNLOAD FROM YOUTUBE & PERSIST TO CACHE
        # ==========================================
        locked_total_bytes = None
        def ytdl_hook(d):
            nonlocal locked_total_bytes
            check_cancelled(job_id)
            if d.get('status') == 'downloading':
                total = d.get('total_bytes') or d.get('total_bytes_estimate') or 0
                downloaded = d.get('downloaded_bytes') or 0
                if total > 0:
                    if locked_total_bytes is None or abs(locked_total_bytes - total) > (100 * 1024 * 1024):
                        locked_total_bytes = total
                    use_total = max(locked_total_bytes, downloaded)
                    pct = min(99.9, round((downloaded / use_total) * 100, 1))
                    mb_dl = downloaded / (1024 * 1024)
                    mb_total = use_total / (1024 * 1024)
                    if mb_total >= 1000:
                        msg = f"Downloading stream: {pct}% ({mb_dl/1024:.2f}GB / ~{mb_total/1024:.2f}GB)"
                    else:
                        msg = f"Downloading stream: {pct}% ({mb_dl:.1f}MB / ~{mb_total:.0f}MB)"
                    if progress_callback:
                        progress_callback(pct, msg)
            elif d.get('status') == 'finished':
                if progress_callback:
                    progress_callback(100.0, "Merging streams & saving to permanent downloads cache...")

        temp_download_pattern = str(cache_folder / "temp_master.%(ext)s")
        # Prioritize AVC1 (H.264) + M4A to bypass YouTube's AV1 SABR-token 403 HTTP Forbidden block
        format_spec = 'bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a]/bv*[height<=1080][vcodec^=avc1]+ba/bv*[height<=1080]+ba/best[height<=1080]/best'
        
        ydl_opts = {
            'format': format_spec,
            'outtmpl': temp_download_pattern,
            'merge_output_format': 'mp4',
            'ffmpeg_location': ffmpeg_bin,
            'quiet': True,
            'no_warnings': True,
            'nopart': True,
            'windowsfilenames': True,
            'retries': 5,
            'fragment_retries': 5,
            'file_access_retries': 3,
            'remote_components': ['ejs:github'],
            'progress_hooks': [ytdl_hook]
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(source, download=True)
            # Find merged file regardless of extension
            candidates = [cache_folder / "temp_master.mp4", *cache_folder.glob("temp_master.*")]
            temp_file = next((p for p in candidates if p.exists() and p.stat().st_size > 0), None)
            if temp_file:
                if cached_master.exists():
                    cached_master.unlink()
                temp_file.rename(cached_master)

        metadata = {
            "title": info.get("title", "Unknown Title"),
            "channel": info.get("uploader", "Unknown Channel"),
            "duration": info.get("duration", 0),
            "id": cache_id,
            "heatmap": info.get("heatmap"),
            "chapters": info.get("chapters", [])
        }

    # Save metadata JSON to cache
    cached_meta_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generate 2fps 360p analysis proxy in cache folder
    if progress_callback:
        progress_callback(90.0, "Generating 2fps analysis proxy...")

    generate_analysis_proxy(ffmpeg_bin, cached_master, cached_proxy, job_id=job_id)

    if progress_callback:
        progress_callback(100.0, f"Video ready & saved to disk: '{metadata['title']}'")

    return cached_master, cached_proxy, metadata
