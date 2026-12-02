import subprocess
from pathlib import Path
from typing import Callable, Optional
from .schema import ViralClipSpec
import re
from .config import get_ffmpeg_binary, HAS_NVENC, GEMINI_API_KEY
from .subtitles import extract_word_timestamps, generate_ass_script, snap_speech_boundaries
from .smart_crop import analyze_faces_in_video, build_reframing_filter
from .cancel import JobCancelledError, check_cancelled, run_cancellable_cmd

def render_vertical_clip(
    master_video_path: Path,
    clip: ViralClipSpec,
    output_dir: Path,
    video_title: str = "",
    content_type: str = "general",
    api_key: str = "",
    reframing_style: str = "blur", # "blur", "fit", "smart", "split", "split_game", "center", "landscape"
    highlight_color: str = "&H0000FFFF&", # Yellow
    subtitle_style: str = "karaoke", # "karaoke", "minimal", "none"
    subtitle_language: str = "hinglish", # "hinglish" or "english"
    progress_callback: Optional[Callable[[float, str], None]] = None,
    job_id: str = "",
) -> Path:
    """
    High-Speed Single-Pass Clip Renderer:
    1. Extracts clean audio candidate segment for word-level timestamps.
    2. Performs speech boundary snapping (preserves full action for games/movies).
    3. Analyzes face coordinates directly from master video window if smart/split requested.
    4. Eliminates intermediate temp_slice double-encoding by seeking directly into master_video_path.
    5. Applies audio fade-in (0.08s) and fade-out (0.25s) to eliminate transient audio bleeds.
    6. Encodes final 9:16 vertical MP4 in one pass using RTX NVENC (or CPU fallback).
    """
    ffmpeg_bin = get_ffmpeg_binary()
    master_path_abs = Path(master_video_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    clip_base_name = f"clip_{clip.clip_number}_score{clip.viral_score}"
    temp_audio = output_dir / f"{clip_base_name}_audio.wav"
    ass_path = output_dir / f"{clip_base_name}.ass"
    final_mp4 = output_dir / f"{clip_base_name}.mp4"

    raw_duration = max(1.0, clip.end_seconds - clip.start_seconds)

    try:
        if progress_callback:
            progress_callback(20.0, f"Extracting candidate audio segment #{clip.clip_number}...")

        # Extract clean audio segment first to inspect speech boundaries
        raw_audio_cmd = [
            ffmpeg_bin, "-y",
            "-ss", str(clip.start_seconds),
            "-t", str(raw_duration),
            "-i", str(master_path_abs),
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            str(temp_audio)
        ]
        run_cancellable_cmd(raw_audio_cmd, job_id=job_id)

        if progress_callback:
            progress_callback(40.0, f"Aligning speech boundaries & audio peaks...")

        check_cancelled(job_id)
        # Word-level alignment and natural speech boundary snapping
        words = []
        asr_audio = temp_audio
        if content_type == "game" and temp_audio.exists():
            try:
                from .audio_isolation import isolate_vocals_for_asr
                asr_audio = isolate_vocals_for_asr(temp_audio)
            except Exception:
                asr_audio = temp_audio

        if asr_audio.exists() and asr_audio.stat().st_size > 1000 and subtitle_style != "none":
            words = extract_word_timestamps(
                asr_audio,
                language_mode=subtitle_language,
                api_key=api_key or GEMINI_API_KEY,
                content_type=content_type
            )
            
        start_offset, effective_duration = snap_speech_boundaries(words, raw_duration, content_type=content_type)

        # Actual cut timestamps aligned with speech or action
        actual_start = clip.start_seconds + start_offset
        actual_duration = max(5.0, effective_duration - start_offset)

        # Sync actual cut boundaries back into clip spec for POST_PACK and metadata.json
        clip.start_seconds = round(actual_start, 2)
        clip.end_seconds = round(actual_start + actual_duration, 2)

        # Adjust word timestamps relative to the trimmed start without dropping opening words
        aligned_words = []
        for w in words:
            if w["end"] > start_offset and w["start"] < (start_offset + actual_duration):
                aligned_words.append({
                    "word": w["word"],
                    "start": max(0.0, round(w["start"] - start_offset, 3)),
                    "end": min(actual_duration, round(w["end"] - start_offset, 3))
                })

        if progress_callback:
            progress_callback(60.0, f"Generating hook pill & subtitle overlays...")

        check_cancelled(job_id)
        # Apply factual dialogue-grounding guardrail to eliminate hallucinations
        from .guardrails import refine_and_ground_clip
        clip = refine_and_ground_clip(
            clip, aligned_words or words, 
            video_title=video_title, 
            content_type=content_type,
            api_key=api_key or GEMINI_API_KEY
        )

        generate_ass_script(
            words=aligned_words,
            ass_path=ass_path,
            hook_banner=clip.on_screen_hook,
            highlight_color=highlight_color,
            subtitle_style=subtitle_style
        )

        if progress_callback:
            progress_callback(75.0, f"Building reframing layout ({reframing_style})...")

        check_cancelled(job_id)
        face_meta = {"mode": "center", "primary_x": 0.5, "secondary_x": None, "face_count": 0}
        if reframing_style in ["smart", "split", "split_game", "square"]:
            face_meta = analyze_faces_in_video(
                master_path_abs,
                start_sec=actual_start,
                duration_sec=actual_duration
            )

        vf_filter = build_reframing_filter(face_meta, ass_path, style=reframing_style)

        if progress_callback:
            progress_callback(85.0, f"Encoding with NVENC GPU acceleration...")

        # Broadcast audio loudness (-14 LUFS standard for Reels/Shorts) + 0.08s soft fade-in & 0.25s fade-out
        fade_start = max(0.1, actual_duration - 0.25)
        af_filter = f"loudnorm=I=-14:TP=-1.5:LRA=11,afade=t=in:st=0:d=0.08,afade=t=out:st={fade_start:.2f}:d=0.25"

        vcodec_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21"] if HAS_NVENC else ["-c:v", "libx264", "-preset", "fast", "-crf", "21"]

        # Single-pass fast input seeking directly on master_video_path (eliminates temp_slice CPU re-encode)
        render_cmd = [
            ffmpeg_bin, "-y",
            "-ss", str(actual_start),
            "-t", str(actual_duration),
            "-i", str(master_path_abs),
            "-filter_complex", vf_filter,
            "-map", "[v]",
            "-map", "0:a?",
            "-af", af_filter,
            *vcodec_args,
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-movflags", "+faststart",
            final_mp4.name
        ]

        check_cancelled(job_id)
        try:
            run_cancellable_cmd(
                render_cmd,
                job_id=job_id,
                cwd=str(output_dir),
                capture_output=True
            )
        except subprocess.CalledProcessError as e:
            err_msg = e.stderr[:200] if e.stderr else "unknown error"
            print(f"  [!] NVENC render hit an issue ({err_msg}), falling back to CPU libx264...")
            cpu_render_cmd = [
                ffmpeg_bin, "-y",
                "-ss", str(actual_start),
                "-t", str(actual_duration),
                "-i", str(master_path_abs),
                "-filter_complex", vf_filter,
                "-map", "[v]",
                "-map", "0:a?",
                "-af", af_filter,
                "-c:v", "libx264", "-preset", "fast", "-crf", "22",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-movflags", "+faststart",
                final_mp4.name
            ]
            run_cancellable_cmd(
                cpu_render_cmd,
                job_id=job_id,
                cwd=str(output_dir),
                capture_output=True
            )

        if not final_mp4.exists() or final_mp4.stat().st_size < 5000:
            raise ValueError(
                f"Rendered clip #{clip.clip_number} at {actual_start:.1f}s is empty or invalid. "
                f"File size: {final_mp4.stat().st_size if final_mp4.exists() else 0} bytes."
            )

        # Auto AI Clip Cover Thumbnail (extracts ready-to-upload 9:16 frame with hook pill from final_mp4)
        thumb_path = output_dir / f"{clip_base_name}_thumb.jpg"
        try:
            run_cancellable_cmd(
                [ffmpeg_bin, "-y", "-ss", "0.2", "-t", "4", "-i", str(final_mp4),
                 "-vf", "thumbnail=60", "-frames:v", "1", "-q:v", "2", str(thumb_path)],
                job_id=job_id,
                timeout=10
            )
        except Exception:
            pass

        if progress_callback:
            progress_callback(100.0, f"Clip #{clip.clip_number} successfully rendered!")

        return final_mp4

    except JobCancelledError:
        final_mp4.unlink(missing_ok=True)
        ass_path.unlink(missing_ok=True)
        thumb_path = output_dir / f"{clip_base_name}_thumb.jpg"
        thumb_path.unlink(missing_ok=True)
        raise

    finally:
        # Cleanup audio temp files
        temp_audio.unlink(missing_ok=True)
        if 'asr_audio' in locals() and asr_audio != temp_audio:
            asr_audio.unlink(missing_ok=True)
