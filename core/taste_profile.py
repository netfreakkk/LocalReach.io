import json
import time
import threading
from pathlib import Path
from .config import BASE_DIR, EXPORTS_DIR

PROFILE_PATH = BASE_DIR / "data" / "taste_profile.json"
_PROFILE_LOCK = threading.RLock()

DEFAULT_PROFILE = {
    "pinned_vibes": [],         # User-editable tags, e.g. ["dark fantasy", "indie games", "tech stories"]
    "liked_angles": [],         # Angles/videos user clicked "More Like This" or clipped
    "disliked_signals": [],     # Channels/topics user clicked "Not My Vibe"
    "hidden_video_ids": [],     # Never show again
    "updated_at": 0,
}


def load_taste_profile() -> dict:
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _PROFILE_LOCK:
        if PROFILE_PATH.exists():
            try:
                data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
                merged = dict(DEFAULT_PROFILE)
                merged.update(data)
                return merged
            except Exception:
                pass
        return dict(DEFAULT_PROFILE)


def save_taste_profile(profile: dict) -> dict:
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    profile["updated_at"] = int(time.time())
    # Keep lists bounded so prompts stay fast and cheap
    profile["pinned_vibes"] = list(dict.fromkeys([v.strip() for v in profile.get("pinned_vibes", []) if v.strip()]))[:15]
    profile["liked_angles"] = profile.get("liked_angles", [])[-25:]
    profile["disliked_signals"] = profile.get("disliked_signals", [])[-25:]
    profile["hidden_video_ids"] = profile.get("hidden_video_ids", [])[-150:]
    with _PROFILE_LOCK:
        tmp_path = PROFILE_PATH.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(PROFILE_PATH)
    return profile


def extract_recent_export_history(limit: int = 12) -> list[dict]:
    """Reads past clipped videos from exports/ so Discovery automatically knows what you actually clip."""
    if not EXPORTS_DIR.exists():
        return []
    meta_files = list(EXPORTS_DIR.glob("*/metadata.json")) + list(EXPORTS_DIR.glob("*/*/metadata.json"))
    meta_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    recent = []
    for mf in meta_files[:limit]:
        try:
            d = json.loads(mf.read_text(encoding="utf-8"))
            recent.append({
                "title": d.get("title", "")[:80],
                "theme": d.get("theme", ""),
                "creator": d.get("creator", ""),
            })
        except Exception:
            continue
    return recent


def record_feedback(action: str, video_id: str = "", title: str = "", channel: str = "", vibe: str = "") -> dict:
    """
    action:
      - 'like'    -> boosts similar vibes/angles
      - 'dislike' -> hides video and steers future brainstorms away from that topic/channel
      - 'pin'     -> adds a custom niche/vibe tag
      - 'unpin'   -> removes a custom niche/vibe tag
    """
    with _PROFILE_LOCK:
        p = load_taste_profile()
        if action == "like":
            entry = f"{title[:70]} ({channel})" if title else vibe
            if entry and entry not in p["liked_angles"]:
                p["liked_angles"].append(entry)
        elif action == "dislike":
            if video_id and video_id not in p["hidden_video_ids"]:
                p["hidden_video_ids"].append(video_id)
            entry = f"{title[:60]} ({channel})" if title else vibe
            if entry and entry not in p["disliked_signals"]:
                p["disliked_signals"].append(entry)
        elif action == "pin" and vibe.strip():
            if vibe.strip() not in p["pinned_vibes"]:
                p["pinned_vibes"].append(vibe.strip())
        elif action == "unpin" and vibe.strip():
            p["pinned_vibes"] = [v for v in p["pinned_vibes"] if v.lower() != vibe.strip().lower()]
        return save_taste_profile(p)


def build_taste_prompt_context() -> str:
    """Compact summary injected into Gemini 3.5 Flash-Lite brainstorming prompts."""
    p = load_taste_profile()
    clipped = extract_recent_export_history(limit=8)
    parts = []
    if p["pinned_vibes"]:
        parts.append(f"User's Pinned Vibes/Niches: {', '.join(p['pinned_vibes'])}")
    if clipped:
        clipped_str = "; ".join(f"{c['title']} [{c['theme']}]" for c in clipped if c["title"])
        parts.append(f"Videos User Recently Clipped: {clipped_str}")
    if p["liked_angles"]:
        parts.append(f"Recently Liked / Riffed On: {'; '.join(p['liked_angles'][-8:])}")
    if p["disliked_signals"]:
        parts.append(f"AVOID (User Skipped / Disliked): {'; '.join(p['disliked_signals'][-8:])}")
    return "\n".join(parts) if parts else "New user profile — pitch diverse, high-curiosity niches."
