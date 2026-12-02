import os
import sys
import re
import time
import shutil
import argparse
from datetime import datetime
from pathlib import Path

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

def run_pipeline(
    video_source: str,
    content_type: str = "general",
    style: str = "blur",
    model: str = "gemini-3.5-flash-lite",
    highlight_color: str = "&H0000FFFF&",
    subtitle_style: str = "karaoke",
    subtitle_language: str = "hinglish",
    force_local: bool = False,
    clip_count: int = 5
):
    print("=" * 65)
    print("🎬 LOCALREACH.IO — SHORT-FORM GENERATION ENGINE")
    print(f"Content Type: {content_type.upper()} | Style: {style.upper()} (16:9 to Shorts)")
    print(f"Subtitles: {subtitle_style.upper()} | Language: {subtitle_language.upper()} | Color: {highlight_color}")
    print(f"Hardware Acceleration (RTX 4050 NVENC): {'ACTIVE' if HAS_NVENC else 'CPU FALLBACK'}")
    print(f"AI Engine: {'100% LOCAL (Zero API Key)' if force_local or not GEMINI_API_KEY else model}")
    print("=" * 65)

    run_id = f"batch_{int(time.time())}"
    work_dir = TEMP_DIR / run_id
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Step 1: Ingestion
        print(f"\n[Step 1/5] Ingesting {content_type} media...")
        master_mp4, proxy_mp4, meta = download_video(video_source, work_dir)
        print(f"  [✓] Source: '{meta['title']}' ({meta['duration']}s)")

        # Date-organized export folder: exports/YYYY-MM-DD/HH-MM-SS_{clean_title}
        date_str = datetime.now().strftime("%Y-%m-%d")
        time_str = datetime.now().strftime("%H-%M-%S")
        safe_title = re.sub(r'[^a-zA-Z0-9_\- ]', '', meta.get("title", "Video"))[:35].strip().replace(" ", "_")
        folder_name = f"{time_str}_{safe_title}" if safe_title else f"{time_str}_{run_id}"
        export_dir = EXPORTS_DIR / date_str / folder_name
        export_dir.mkdir(parents=True, exist_ok=True)

        # Step 2: Virality Analysis (Gemini 3.5 Flash-Lite or 100% Local AI)
        print(f"\n[Step 2/5] Running {content_type.capitalize()} Viral Hook Analysis...")
        analysis = analyze_video_moments(
            proxy_mp4,
            model_name=model,
            video_title=meta['title'],
            force_local=force_local,
            metadata=meta,
            target_clips=clip_count,
            content_type=content_type,
            language_mode=subtitle_language,
        )
        print(f"  [✓] Found {len(analysis.clips)} viral hooks! Theme: {analysis.dominant_theme}")
        for c in analysis.clips:
            print(f"      • Clip #{c.clip_number} [Score {c.viral_score}/100]: '{c.on_screen_hook}' ({c.start_seconds:.1f}s - {c.end_seconds:.1f}s)")

        # Step 3 & 4: Compositor & Smart Reframing
        print(f"\n[Step 3/5] Reframing ({style}) & Rendering Vertical 9:16 Shorts (Parallel 2x Workers)...")
        rendered_files = []
        successful_clips = []

        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _render_one(clip_spec):
            out_file = render_vertical_clip(
                master_video_path=master_mp4,
                clip=clip_spec,
                output_dir=export_dir,
                video_title=meta.get("title", ""),
                content_type=content_type,
                reframing_style=style,
                highlight_color=highlight_color,
                subtitle_style=subtitle_style,
                subtitle_language=subtitle_language
            )
            return clip_spec, out_file

        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_clip = {executor.submit(_render_one, c): c for c in analysis.clips}
            for fut in as_completed(future_to_clip):
                orig_c = future_to_clip[fut]
                try:
                    c_spec, out_file = fut.result()
                    rendered_files.append(out_file)
                    successful_clips.append(c_spec)
                    print(f"  [✓] Rendered Clip #{c_spec.clip_number}: {out_file.name}")
                except Exception as e:
                    print(f"  [!] Warning: Clip #{orig_c.clip_number} failed during render ({e}). Skipping clip.")

        if not successful_clips:
            raise RuntimeError("All clip renders failed. Check source video format.")

        # Sort clips back to sequential clip_number order
        successful_clips.sort(key=lambda x: x.clip_number)
        analysis.clips = successful_clips

        # Step 5: Post Pack Metadata Generation
        print("\n[Step 4/5] Generating Algorithm-Hijack Metadata & POST_PACK.md...")
        post_pack = write_post_pack(
            analysis,
            export_dir,
            video_source,
            video_title=meta.get("title", ""),
            job_id=run_id,
            relative_export_dir=f"/exports/{date_str}/{folder_name}",
            channel_credit=meta.get("channel", "")
        )
        print(f"  [✓] Saved post pack to: {post_pack}")

        print("\n" + "=" * 65)
        print("🎉 SUCCESS! All clips and metadata are packaged and ready.")
        print(f"📁 Output Folder: {export_dir}")
        print("=" * 65)

    finally:
        print("\n[*] Cleaning up temporary render proxy and intermediate files...")
        shutil.rmtree(work_dir, ignore_errors=True)

def main():
    parser = argparse.ArgumentParser(description="LocalReach.io — Video Generation Engine")
    parser.add_argument("source", help="YouTube URL or local video file path (movies/games)")
    parser.add_argument(
        "--content-type",
        choices=["general", "movie", "game"],
        default="general",
        help="Content genre: general (podcast/talk), movie (films/scenes), game (gameplay/clutch)"
    )
    parser.add_argument(
        "--style",
        choices=["blur", "square", "fit", "smart", "split_game", "split", "center", "landscape"],
        default="blur",
        help="Reframing layout: blur (16:9 in 9:16 blurred canvas - best for movies & games), square (1:1 with blur), fit (black bars), smart (face tracking), split_game (facecam + gameplay), split (podcast), center (crop), landscape (16:9)"
    )
    parser.add_argument(
        "--subtitles",
        choices=["karaoke", "minimal", "none"],
        default="karaoke",
        help="Subtitle style: karaoke (smooth word pop), minimal (clean bottom text), none (clean video)"
    )
    parser.add_argument(
        "--language",
        "--lang",
        choices=["hinglish", "english"],
        default="hinglish",
        help="Subtitle language: hinglish (colloquial Hindi in English letters), english (native English transcription)"
    )
    parser.add_argument(
        "--model",
        default="gemini-3.5-flash-lite",
        help="Gemini model version (default: gemini-3.5-flash-lite)"
    )
    parser.add_argument(
        "--color",
        default="&H0000FFFF&",
        help="ASS hex color for active subtitle word (default yellow: &H0000FFFF&, neon green: &H002EFC2E&)"
    )
    parser.add_argument(
        "--clips",
        type=int,
        default=5,
        help="Number of viral clips to extract (default: 5)"
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Force 100% offline local AI analysis (Zero API key needed)"
    )

    args = parser.parse_args()
    run_pipeline(
        video_source=args.source,
        content_type=args.content_type,
        style=args.style,
        model=args.model,
        highlight_color=args.color,
        subtitle_style=args.subtitles,
        subtitle_language=args.language,
        force_local=args.local,
        clip_count=args.clips
    )

if __name__ == "__main__":
    main()
