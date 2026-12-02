import json
from pathlib import Path
from .schema import VideoAnalysisResult

def write_post_pack(
    analysis: VideoAnalysisResult,
    export_dir: Path,
    source_url: str,
    video_title: str = "",
    job_id: str = "",
    relative_export_dir: str = "",
    channel_credit: str = ""
) -> Path:
    """
    Generates a master POST_PACK.md and metadata.json file containing
    copy-paste ready copy, algorithm-optimized search blocks, 4-pillar score breakdown,
    and copyright/attribution disclaimers complying with Instagram's 2026 5-hashtag rule.
    """
    export_dir.mkdir(parents=True, exist_ok=True)
    post_pack_md = export_dir / "POST_PACK.md"
    metadata_json = export_dir / "metadata.json"

    # Privacy filter: never leak internal local upload file paths into public captions/metadata
    clean_url = source_url if (source_url and source_url.startswith(("http://", "https://"))) else ""

    # Determine attribution and fair use notice via guardrails
    from .guardrails import generate_fair_use_notice, ground_post_pack_clip
    from .tag_sanitizer import (
        build_clean_tags,
        build_clean_title,
        sanitize_hook_banner_v2,
        extract_primary_subject,
    )
    fair_use = generate_fair_use_notice(clean_url or "Original Source", video_title=video_title, channel_credit=channel_credit)
    credit_line = fair_use["creator"]
    disclaimer_text = fair_use["disclaimer"]

    source_url_display = clean_url if clean_url else "Direct Video Upload"

    md_lines = [
        "# 🚀 VIRAL SOCIAL MEDIA POST PACK",
        f"- **Source Title:** {video_title or 'Input Video'}",
        f"- **Source URL:** {source_url_display}",
        f"- **Original Creator / Credit:** {credit_line}",
        f"- **Core Premise:** {analysis.video_summary}",
        f"- **Dominant Genre:** {analysis.dominant_theme}\n",
        "## ⚖️ Copyright & Fair Use Notice",
        "> **Attribution Rule:** To prevent Content ID claims and honor platform guidelines, paste the creator credit and fair use note into your description/pinned comment.\n",
        f"```text\n{disclaimer_text}\n```\n",
        "---\n"
    ]

    clips_data = []

    for c in analysis.clips:
        c = ground_post_pack_clip(c, video_title=video_title, content_type=analysis.dominant_theme)
        clip_filename = f"clip_{c.clip_number}_score{c.viral_score}.mp4"
        
        # 1. Sanitize hook banner (strips broken contraction stems and dangling stopwords)
        c.on_screen_hook = sanitize_hook_banner_v2(c.on_screen_hook)

        # 2. Sanitize YouTube title (word-safe, no mid-word cut, no leading junk, proper suffix)
        c.yt_shorts_title = build_clean_title(
            c.yt_shorts_title,
            subject=extract_primary_subject(video_title)
        )

        # 3. Two-layer tag sanitizer: validates LLM tags against BANNED_TAG_WORDS,
        # strips stopwords/contractions, guarantees 5 platform-compliant niche hashtags
        clip_keywords = [] if len(c.yt_studio_tags or []) >= 6 else [c.on_screen_hook]
        tag_bundles = build_clean_tags(
            source_title=video_title or c.yt_shorts_title,
            creator=channel_credit,
            genre=analysis.dominant_theme,
            llm_ig_hashtags=c.niche_hashtags,
            llm_yt_tags=c.yt_studio_tags,
            clip_keywords=clip_keywords,
        )
        c.niche_hashtags = tag_bundles["ig_hashtags_list"]
        c.yt_studio_tags = tag_bundles["yt_tags_list"]

        niche_tags = c.niche_hashtags[:5]
        all_hashtags = " ".join(niche_tags)
        yt_tags_csv = ", ".join(c.yt_studio_tags)

        h_score = getattr(c, "hook_score", 85)
        p_score = getattr(c, "pacing_score", 85)
        s_score = getattr(c, "shareability_score", 85)
        sat_score = getattr(c, "satisfaction_score", 85)

        md_lines.append(f"## 🎬 Clip #{c.clip_number} — Viral Score: {c.viral_score}/100")
        md_lines.append(f"- **Rendered File:** `{clip_filename}`")
        md_lines.append(f"- **Timestamp:** `{c.start_seconds:.1f}s` to `{c.end_seconds:.1f}s` (Duration: {c.end_seconds - c.start_seconds:.1f}s)")
        md_lines.append(f"- **Top Hook Banner:** `{c.on_screen_hook}`")
        md_lines.append(f"- **4-Pillar Score Breakdown:** Hook: {h_score}/100 | Pacing: {p_score}/100 | Shareability: {s_score}/100 | Satisfaction: {sat_score}/100")
        md_lines.append(f"- **Hook Rationale:** {c.hook_rationale}\n")

        md_lines.append("### 1. YouTube Shorts Title (Copy-Paste)")
        md_lines.append(f"```text\n{c.yt_shorts_title}\n```\n")

        md_lines.append("### 2. Instagram & Facebook Reels Caption (2026 5-Hashtag Algorithm)")
        credit_tag = f"[Credits]: {credit_line} | {clean_url}\n" if clean_url else f"[Credits]: {credit_line}\n"
        cta_line = "" if any(k in c.ig_caption_hook.lower() for k in ("save", "share", "send")) else "\n\nSend this to a friend who needs to see it 👇"
        ig_caption = f"{c.ig_caption_hook}{cta_line}\n.\n.\n{credit_tag}[Search Context]: {c.ig_seo_keyword_paragraph}\n.\n.\n{all_hashtags}"
        md_lines.append(f"```text\n{ig_caption}\n```\n")

        md_lines.append("### 3. YouTube Studio Search Tags (Comma-Separated)")
        md_lines.append(f"```text\n{yt_tags_csv}\n```\n")
        md_lines.append("---\n")

        clips_data.append({
            "clip_number": c.clip_number,
            "filename": clip_filename,
            "viral_score": c.viral_score,
            "hook_score": h_score,
            "pacing_score": p_score,
            "shareability_score": s_score,
            "satisfaction_score": sat_score,
            "start_seconds": c.start_seconds,
            "end_seconds": c.end_seconds,
            "hook_banner": c.on_screen_hook,
            "yt_shorts_title": c.yt_shorts_title,
            "ig_caption": ig_caption,
            "credit": credit_line,
            "disclaimer": disclaimer_text,
            "yt_studio_tags": c.yt_studio_tags,
            "hashtags": niche_tags
        })

    post_pack_md.write_text("\n".join(md_lines), encoding="utf-8")
    
    with open(metadata_json, "w", encoding="utf-8") as f:
        json.dump({
            "job_id": job_id,
            "export_dir": relative_export_dir,
            "source_url": clean_url,
            "title": video_title,
            "creator": credit_line,
            "summary": analysis.video_summary,
            "theme": analysis.dominant_theme,
            "disclaimer": disclaimer_text,
            "clips": clips_data
        }, f, indent=2, ensure_ascii=False)

    return post_pack_md
