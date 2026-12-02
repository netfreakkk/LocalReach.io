import re
import time
import json
import math
import random
import urllib.request
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus
from concurrent.futures import ThreadPoolExecutor, as_completed
import yt_dlp
from pydantic import BaseModel, Field
from .config import GEMINI_API_KEY
from .taste_profile import load_taste_profile, build_taste_prompt_context

# Cache keyed by (region, category, timeframe, topic_norm, min_score)
_DISCOVERY_CACHE: dict[tuple, tuple[float, dict]] = {}
_SEEN_ON_REFRESH: dict[tuple[str, str], set[str]] = {}
CACHE_TTL_SECONDS = 1800

# YouTube protobuf `sp` filters (single-encoded):
# - week:  This Week  + Videos only + Sorted by View Count
# - month: This Month + Videos only + Sorted by View Count
YT_SP_FILTERS = {
    "week": "CAMSBAgDEAE%3D",
    "month": "CAMSBAgEEAE%3D",
}

# Broad, 100% channel-agnostic exploration seeds (sampled randomly on refresh / offline fallback)
OPEN_EXPLORE_POOL = {
    "IN": {
        "game": [
            "hindi gameplay funny moments",
            "indie horror game hindi gameplay",
            "open world game hindi playthrough",
            "multiplayer trolling hindi gaming",
            "survival game 100 days hindi",
            "story mode game full episode hindi",
            "valorant OR bgmi clutch montage india",
            "simulator game funny hindi",
            "souls boss fight rage hindi gaming",
        ],
        "movie": [
            "movie ending explained hindi",
            "underrated thriller movie explained hindi",
            "sci fi movie breakdown hindi",
            "bollywood movie hidden details review",
            "south indian movie full review hindi",
            "web series ending explained hindi",
            "horror movie story explained hindi",
            "box office movie roast review hindi",
            "anime arc explained hindi",
        ],
        "podcast": [
            "hindi podcast full episode interview",
            "indian entrepreneur story podcast hindi",
            "real life crime mystery podcast hindi",
            "geopolitics defense podcast hindi",
            "psychology mindset podcast india",
            "bollywood actor candid interview podcast",
            "finance career advice podcast hindi",
            "paranormal horror stories podcast hindi",
            "comedy talk show podcast india",
        ],
    },
    "GLOBAL": {
        "game": [
            "funny gaming moments highlights",
            "indie horror game playthrough reaction",
            "100 days survival challenge gameplay",
            "impossible gaming challenge playthrough",
            "multiplayer proximity chat funny moments",
            "rpg boss fight no hit OR rage",
            "fps esports insane clutch highlights",
            "game secrets lore deep dive",
            "co-op chaos funny gameplay",
        ],
        "movie": [
            "movie ending explained breakdown",
            "hidden details you missed movie analysis",
            "underrated thriller movie video essay",
            "vfx breakdown behind the scenes movie",
            "why this movie scene is a masterpiece",
            "sci fi lore explained film analysis",
            "movie pitch roast review",
            "director interview filmmaking breakdown",
            "plot twist explained cinema",
        ],
        "podcast": [
            "full podcast episode viral interview",
            "founder billionaire interview podcast",
            "neuroscience psychology habits podcast",
            "comedy podcast hilarious story clip",
            "tech ai future debate podcast",
            "true crime interrogation podcast",
            "sports athlete candid interview podcast",
            "history conspiracy deep dive podcast",
            "creator economy interview podcast",
        ],
    },
}


class QueryPlan(BaseModel):
    queries: list[str] = Field(
        description="Exactly 4 diverse, channel-agnostic YouTube search queries (3-6 words each). NEVER include creator or channel names."
    )


class RankedPick(BaseModel):
    video_id: str
    clippability_score: int = Field(ge=1, le=100)
    viral_angle: str = Field(description="6-10 word punchy hook explaining why this video makes viral DM-shareable Shorts/Reels")
    suggested_language: str = Field(description="'hinglish' if Indian/Hindi creator, else 'english'")


class DiscoveryRanking(BaseModel):
    picks: list[RankedPick]


class BrainstormAngle(BaseModel):
    angle_id: str = Field(description="Short slug id e.g. 'dark-lore-essays'")
    niche_title: str = Field(description="Catchy 3-5 word rabbit-hole title")
    category: str = Field(description="Closest pipeline genre: 'game', 'movie', or 'podcast'")
    vibe_tag: str = Field(description="One of: 'Matches Your Taste', 'Adjacent Rabbit Hole', 'Wildcard'")
    why_it_works: str = Field(description="1 punchy sentence on why Shorts/Reels from this angle get DM-shared right now")
    sample_hook: str = Field(description="Example 4-6 word ALL CAPS on-screen hook banner for this angle")
    search_queries: list[str] = Field(description="Exactly 3 diverse, channel-agnostic YouTube search queries (3-6 words each, NO YouTuber names)")


class BrainstormBoard(BaseModel):
    board_summary: str = Field(description="1-line creative note about this brainstorm batch")
    angles: list[BrainstormAngle] = Field(description="Exactly 4 distinct niche angles to explore")


def _extract_yt_id(raw_id: str) -> str:
    m = re.search(r"([0-9A-Za-z_-]{11})", str(raw_id or ""))
    return m.group(1) if m else str(raw_id or "").strip()


def _fetch_live_google_trends(region: str = "IN", limit: int = 20) -> list[str]:
    """Fetches real-time surging topics from Google's public Trending RSS (free, no key)."""
    geo = "IN" if region.upper() == "IN" else "US"
    url = f"https://trends.google.com/trending/rss?geo={geo}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        titles = []
        for item in root.findall(".//item/title"):
            if item.text and item.text.strip():
                titles.append(item.text.strip())
                if len(titles) >= limit:
                    break
        return titles
    except Exception:
        return []


def _build_explore_queries(
    region: str,
    category: str,
    custom_topic: str = "",
    api_key: str = "",
    force_refresh: bool = False,
) -> list[str]:
    """
    Generates 4 open, channel-agnostic YouTube queries dynamically:
    - If custom_topic is provided: explores 4 angles around that topic.
    - Otherwise: blends live Google Trends RSS + Gemini 3.5 Flash-Lite niche brainstorming
      with randomized fallback rotation so every Refresh explores new corners of YouTube.
    """
    region_key = "IN" if region.upper() == "IN" else "GLOBAL"
    cat_key = category.lower() if category.lower() in {"game", "movie", "podcast"} else "game"
    topic = custom_topic.strip()

    # Fallback pool (always channel-free & randomized)
    pool = OPEN_EXPLORE_POOL.get(region_key, OPEN_EXPLORE_POOL["IN"]).get(cat_key, OPEN_EXPLORE_POOL["IN"]["game"])
    fallback_queries = random.sample(pool, k=min(4, len(pool)))

    if topic:
        lang_hint = "hindi" if region_key == "IN" else ""
        if cat_key == "game":
            fallback_queries = [
                f"{topic} {lang_hint} gameplay".strip(),
                f"{topic} funny moments".strip(),
                f"{topic} {lang_hint} challenge playthrough".strip(),
                f"{topic} boss OR clutch highlights".strip(),
            ]
        elif cat_key == "movie":
            fallback_queries = [
                f"{topic} ending explained {lang_hint}".strip(),
                f"{topic} review breakdown {lang_hint}".strip(),
                f"{topic} hidden details analysis".strip(),
                f"{topic} scene breakdown".strip(),
            ]
        else:
            fallback_queries = [
                f"{topic} podcast {lang_hint}".strip(),
                f"{topic} interview full episode".strip(),
                f"{topic} debate discussion {lang_hint}".strip(),
                f"{topic} deep dive talk".strip(),
            ]

    key = api_key or GEMINI_API_KEY
    if not key:
        return fallback_queries

    try:
        from google import genai
        from google.genai import types

        trends = [] if topic else _fetch_live_google_trends(region_key, limit=20)
        variety_seed = random.randint(1000, 9999) if force_refresh else 42
        profile = load_taste_profile()
        disliked = profile.get("disliked_signals", [])
        avoid_block = f"\nAVOID (User Disliked / Skipped): {', '.join(disliked[-8:])}" if (disliked and not topic) else ""

        if topic:
            context_block = f"User wants to explore the custom topic: '{topic}' inside category '{cat_key}'."
        else:
            trend_str = ", ".join(trends) if trends else "No live RSS available; use current popular niches"
            context_block = (
                f"Today's live surging Google Trends in {region_key}: [{trend_str}].\n"
                f"Pick any relevant games/movies/people/events from those trends if they fit '{cat_key}', "
                f"and combine with fresh sub-niches currently exploding on YouTube."
            )

        prompt = f"""Generate 4 diverse YouTube search queries to discover NEW, breakout viral long-form videos (4+ mins) for clipping into Shorts/Reels.
Region: {region_key} ({'Indian Hinglish/Hindi creators' if region_key == 'IN' else 'Global English creators'})
Category: {cat_key.upper()}
Exploration Seed: {variety_seed}
{context_block}{avoid_block}

STRICT RULES:
1. NEVER include specific YouTuber or channel names (NO Techno Gamerz, Mythpat, Raj Shamani, Joe Rogan, IShowSpeed, etc.).
2. NEVER use spam words like "viral", "trending", or "2026" in the queries.
3. Each query must target a DIFFERENT sub-niche, format, or surging topic (3-6 words each) so we explore totally different creators.
4. Strictly AVOID any topics, creators, or niches mentioned in the user's AVOID list.
"""
        client = genai.Client(api_key=key, http_options={"timeout": 35000})
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=QueryPlan,
                temperature=0.85 if force_refresh else 0.6,
            ),
        )
        plan = QueryPlan.model_validate_json(res.text)
        clean_q = [q.strip() for q in plan.queries if q and len(q.strip()) >= 3][:4]
        if len(clean_q) >= 2:
            return clean_q
    except Exception as e:
        print(f"  [!] Dynamic query generation fallback: {e}")

    return fallback_queries


def _hydrate_video_stats(video_id: str) -> dict:
    """Fast metadata-only lookup for real upload timestamp, subscriber count, likes, and heatmap flag."""
    ydl_opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
            return {
                "timestamp": info.get("timestamp") or info.get("release_timestamp"),
                "channel_follower_count": info.get("channel_follower_count") or 0,
                "like_count": info.get("like_count") or 0,
                "has_heatmap": bool(info.get("heatmap")),
            }
    except Exception:
        return {}


def _compute_true_breakout_score(
    views: int, age_hours: float, subs: int, likes: int, has_real_ts: bool
) -> tuple[int, float]:
    """True Creator-Normalized Virality Score (65-99)."""
    vph = views / max(2.0, age_hours)
    sub_outlier = round(views / max(5000.0, float(subs)), 2) if subs > 0 else 1.0
    like_rate = likes / max(100.0, float(views))

    outlier_pts = min(38.0, math.log2(max(0.25, sub_outlier) + 1.0) * 14.0)
    vel_pts = min(34.0, math.log10(max(10.0, vph)) * 7.8) if has_real_ts else min(28.0, math.log10(max(1000, views)) * 4.5)
    eng_pts = min(16.0, (like_rate / 0.05) * 12.0)
    scale_pts = min(12.0, math.log10(max(1000, views)) * 1.8)

    score = int(min(99, max(65, round(outlier_pts + vel_pts + eng_pts + scale_pts))))
    return score, sub_outlier


def _compute_baseline_score(views: int, outlier_ratio: float, views_per_hour: float) -> int:
    """Deterministic virality score (65-98) for pre-ranking & offline fallback."""
    view_pts = min(44.0, math.log10(max(1000, views)) * 7.0)
    outlier_pts = min(30.0, math.log2(max(1.0, outlier_ratio) + 1.0) * 9.5)
    vel_pts = min(26.0, math.log10(max(10.0, views_per_hour)) * 6.0)
    return int(min(98, max(65, round(view_pts + outlier_pts + vel_pts))))


def _run_single_search(term: str, sp_token: str, limit: int = 14) -> list[dict]:
    """Queries YouTube sorted by View Count within the chosen recency window."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        "playlistend": limit,
    }
    search_url = f"https://www.youtube.com/results?search_query={quote_plus(term)}&sp={sp_token}"
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            res = ydl.extract_info(search_url, download=False)
            entries = res.get("entries") or []
            if entries:
                return entries
        except Exception:
            pass
        try:
            res = ydl.extract_info(f"ytsearch{limit}:{term}", download=False)
            return res.get("entries") or []
        except Exception:
            return []


def fetch_viral_candidates(
    region: str = "IN",
    category: str = "game",
    timeframe: str = "week",
    custom_topic: str = "",
    api_key: str = "",
    force_refresh: bool = False,
    min_views: int = 25000,
) -> tuple[list[dict], list[str]]:
    region_key = "IN" if region.upper() == "IN" else "GLOBAL"
    cat_key = category.lower() if category.lower() in {"game", "movie", "podcast"} else "game"
    tf_key = "week" if timeframe.lower() == "week" else "month"
    sp_token = YT_SP_FILTERS[tf_key]
    default_age_hours = 84.0 if tf_key == "week" else 336.0

    profile = load_taste_profile()
    hidden_ids = set(profile.get("hidden_video_ids", []))

    queries = _build_explore_queries(
        region=region_key,
        category=cat_key,
        custom_topic=custom_topic,
        api_key=api_key,
        force_refresh=force_refresh,
    )

    all_entries = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_run_single_search, q, sp_token, 14) for q in queries]
        for fut in as_completed(futures):
            try:
                all_entries.extend(fut.result() or [])
            except Exception:
                continue

    seen = {}
    now = time.time()
    skip_ids = _SEEN_ON_REFRESH.get((region_key, cat_key), set()) if force_refresh else set()

    for entry in all_entries:
        vid = entry.get("id")
        dur = entry.get("duration") or 0
        views = entry.get("view_count") or 0
        # Clippable long-form videos only: 4 min to 3.5 hours (excludes Shorts & livestreams)
        if not vid or vid in seen or vid in hidden_ids or dur < 240 or dur > 12600:
            continue
        if vid in skip_ids:
            continue

        ts = entry.get("timestamp") or entry.get("release_timestamp")
        age_hours = max(2.0, (now - ts) / 3600.0) if ts else default_age_hours
        views_per_hour = round(views / age_hours, 1)
        channel = (entry.get("channel") or entry.get("uploader") or "Creator").strip()

        seen[vid] = {
            "video_id": vid,
            "url": f"https://www.youtube.com/watch?v={vid}",
            "title": entry.get("title", "Untitled"),
            "channel": channel,
            "duration": int(dur),
            "views": int(views),
            "views_per_hour": views_per_hour,
            "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
            "category": cat_key,
            "region": region_key,
            "clippability_score": 80,
            "viral_angle": "Fresh high-velocity breakout video ideal for vertical clips",
            "suggested_language": "hinglish" if region_key == "IN" else "english",
        }

    items = list(seen.values())
    if not items:
        return [], queries

    # Keep genuine traction without locking out rising mid-size breakout creators
    high_view = [x for x in items if x["views"] >= min_views]
    candidates_to_hydrate = high_view if len(high_view) >= 8 else [x for x in items if x["views"] >= 5000] or items

    # Sort initially by raw view count and take unique channel candidates up to 16
    candidates_to_hydrate.sort(key=lambda x: x["views"], reverse=True)
    ch_seen = set()
    top_targets = []
    for it in candidates_to_hydrate:
        ch_key = it["channel"].lower()
        if ch_key in ch_seen:
            continue
        ch_seen.add(ch_key)
        top_targets.append(it)
        if len(top_targets) >= 16:
            break

    # Hydrate top candidate stats in parallel (metadata-only, fast ~1.5s total)
    with ThreadPoolExecutor(max_workers=6) as pool:
        future_to_item = {pool.submit(_hydrate_video_stats, it["video_id"]): it for it in top_targets}
        for fut in as_completed(future_to_item):
            it = future_to_item[fut]
            try:
                stats = fut.result()
                real_ts = stats.get("timestamp")
                has_real_ts = bool(real_ts)
                if has_real_ts:
                    it_age = max(2.0, (now - real_ts) / 3600.0)
                    it["views_per_hour"] = round(it["views"] / it_age, 1)
                else:
                    it_age = default_age_hours
                subs = stats.get("channel_follower_count") or 0
                likes = stats.get("like_count") or 0
                has_hm = stats.get("has_heatmap", False)

                score, sub_outlier = _compute_true_breakout_score(it["views"], it_age, subs, likes, has_real_ts)
                it["outlier_ratio"] = sub_outlier
                it["has_heatmap"] = has_hm
                it["clippability_score"] = score
                it["_rank"] = (score * 1000.0) + it["views_per_hour"]
            except Exception:
                it["has_heatmap"] = False
                it["outlier_ratio"] = 1.0
                it["clippability_score"] = _compute_baseline_score(it["views"], 1.0, it["views_per_hour"])
                it["_rank"] = (it["clippability_score"] * 1000.0) + it["views_per_hour"]

    top_targets.sort(key=lambda x: x.get("_rank", 0), reverse=True)
    return top_targets[:14], queries


def _rank_candidates_with_gemini(
    candidates: list[dict],
    region: str,
    category: str,
    angle_context: str = "",
    min_score: int = 90,
    api_key: str = "",
) -> list[dict]:
    """Shared Gemini 3.5 Flash-Lite 90+ ranking with hard 1-per-channel diversity cap."""
    if not candidates:
        return []

    key = api_key or GEMINI_API_KEY
    curated = []
    used_channels: set[str] = set()

    if key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=key, http_options={"timeout": 45000})
            compact = [
                {
                    "video_id": c["video_id"],
                    "title": c["title"],
                    "channel": c["channel"],
                    "views": c["views"],
                    "views_per_hr": c["views_per_hour"],
                    "outlier_x": c["outlier_ratio"],
                    "mins": round(c["duration"] / 60, 1),
                    "has_heatmap": c.get("has_heatmap", False),
                }
                for c in candidates
            ]
            prompt = f"""You are a strict 2026 viral content scout for YouTube Shorts & Instagram Reels.
Region: {region.upper()} | Category: {category.upper()}
Topic / Angle Focus: {angle_context or 'Open Exploration across diverse breakout creators'}

Evaluate the candidates below and return ONLY truly viral, clippable videos earning {min_score} to 99/100.
RULES:
1. Pick at most ONE video per channel so the user explores diverse creators.
2. Reward breakout mid-size creators with strong hooks/outlier ratios just as much as big channels.
3. 95-99: Mega-viral banger (high velocity/outlier, strong story/humor/debate, instant DM-shareability).
4. 90-94: Strong viral contender with multiple 22-42s Shorts hooks.
5. <90: Generic, slow, repetitive compilation, or low-energy — DO NOT INCLUDE.

Return up to 9 picks scoring {min_score}+, sorted highest score first, using the EXACT 11-character video_id.

Candidates:
{json.dumps(compact, ensure_ascii=False)}
"""
            res = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=DiscoveryRanking,
                    temperature=0.25,
                ),
            )
            ranked = DiscoveryRanking.model_validate_json(res.text)
            by_id = {c["video_id"]: c for c in candidates}

            for p in sorted(ranked.picks, key=lambda x: x.clippability_score, reverse=True):
                vid = _extract_yt_id(p.video_id)
                if vid in by_id and p.clippability_score >= min_score:
                    item = dict(by_id[vid])
                    ch_key = item["channel"].lower()
                    if ch_key in used_channels:
                        continue  # Hard 1-video-per-channel exploration cap
                    used_channels.add(ch_key)
                    item.pop("_rank", None)
                    item["clippability_score"] = int(p.clippability_score)
                    item["viral_angle"] = p.viral_angle
                    item["has_heatmap"] = by_id[vid].get("has_heatmap", False)
                    item["suggested_language"] = "hinglish" if p.suggested_language.lower() == "hinglish" else "english"
                    curated.append(item)
                    if len(curated) >= 9:
                        break
        except Exception as e:
            print(f"  [!] Discovery Gemini curation skipped: {e}")

    # Strict 90+ fallback with 1-per-channel diversity cap
    if not curated:
        for c in candidates:
            if c.get("clippability_score", 0) < min_score:
                continue
            ch_key = c["channel"].lower()
            if ch_key in used_channels:
                continue
            used_channels.add(ch_key)
            item = {k: v for k, v in c.items() if k != "_rank"}
            item["has_heatmap"] = c.get("has_heatmap", False)
            curated.append(item)
            if len(curated) >= 9:
                break

    return curated


def discover_viral_videos(
    region: str = "IN",
    category: str = "game",
    min_score: int = 90,
    timeframe: str = "week",
    custom_topic: str = "",
    force_refresh: bool = False,
    api_key: str = "",
) -> dict:
    topic_norm = custom_topic.strip().lower()
    tf_key = "week" if timeframe.lower() == "week" else "month"
    cache_key = (region.upper(), category.lower(), tf_key, topic_norm, int(min_score))
    now = time.time()

    if not force_refresh and cache_key in _DISCOVERY_CACHE:
        ts, cached_payload = _DISCOVERY_CACHE[cache_key]
        if now - ts < CACHE_TTL_SECONDS:
            return cached_payload

    key = api_key or GEMINI_API_KEY
    candidates, queries_used = fetch_viral_candidates(
        region=region,
        category=category,
        timeframe=tf_key,
        custom_topic=custom_topic,
        api_key=key,
        force_refresh=force_refresh,
    )
    if not candidates:
        return {"items": [], "queries_used": queries_used}

    curated = _rank_candidates_with_gemini(
        candidates=candidates,
        region=region,
        category=category,
        angle_context=custom_topic,
        min_score=min_score,
        api_key=key,
    )

    # Track shown IDs so hitting Refresh explores brand-new videos next time (cap history at 60)
    seen_key = (region.upper(), category.lower())
    hist = _SEEN_ON_REFRESH.setdefault(seen_key, set())
    if len(hist) > 60:
        hist.clear()
    hist.update(c["video_id"] for c in curated)

    payload = {"items": curated, "queries_used": queries_used}
    if curated:
        _DISCOVERY_CACHE[cache_key] = (now, payload)
    return payload


def brainstorm_niche_angles(
    seed_thought: str = "",
    region: str = "IN",
    mode: str = "adjacent",   # "for_you" | "adjacent" | "wildcard"
    riff_from: str = "",      # Optional video title/angle to riff off
    api_key: str = "",
) -> dict:
    """
    Creative Director Brainstormer powered by Gemini 3.5 Flash-Lite:
    Generates 4 clickable niche rabbit holes tailored to user's taste profile & exploration mode.
    """
    key = api_key or GEMINI_API_KEY
    region_key = "IN" if region.upper() == "IN" else "GLOBAL"
    taste_context = build_taste_prompt_context()

    mode_rules = {
        "for_you": "Stay 80% aligned with user's pinned vibes and clipped history, surfacing fresh sub-niches they haven't clipped yet.",
        "adjacent": "Cross-pollinate the user's taste with unexpected neighboring niches (e.g. blend two interests into a fresh angle).",
        "wildcard": "Break the user's bubble completely — pitch 4 wildly different, high-retention viral sub-niches outside their usual habits.",
    }.get(mode, "Cross-pollinate user's taste with fresh neighboring niches.")

    if not key:
        return {
            "board_summary": "Offline exploration angles (add GEMINI_API_KEY for personalized brainstorming).",
            "angles": [
                {
                    "angle_id": "indie-chaos",
                    "niche_title": "Chaotic Indie Co-op Fails",
                    "category": "game",
                    "vibe_tag": "Adjacent Rabbit Hole",
                    "why_it_works": "Unscripted panic and proximity-chat betrayals drive massive DM shares.",
                    "sample_hook": "HE BETRAYED THE WHOLE SQUAD",
                    "search_queries": ["indie horror co-op funny moments", "proximity chat trolling gameplay", "unhinged simulator game funny"],
                },
                {
                    "angle_id": "cinema-secrets",
                    "niche_title": "Hidden Movie Foreshadowing",
                    "category": "movie",
                    "vibe_tag": "Matches Your Taste",
                    "why_it_works": "Viewers love re-watching scenes to catch background details they missed.",
                    "sample_hook": "DID YOU NOTICE THIS CLUE",
                    "search_queries": ["movie hidden details you missed", "brilliant foreshadowing in cinema", "ending explained scene breakdown"],
                },
                {
                    "angle_id": "founder-confessions",
                    "niche_title": "Billionaire Startup Regrets",
                    "category": "podcast",
                    "vibe_tag": "Adjacent Rabbit Hole",
                    "why_it_works": "Vulnerable founder stories create intense emotional resonance and saves.",
                    "sample_hook": "THE MISTAKE THAT COST BILLIONS",
                    "search_queries": ["founder biggest regret podcast interview", "startup failure story lessons podcast", "tech billionaire candid advice interview"],
                },
                {
                    "angle_id": "unsolved-anomalies",
                    "niche_title": "Creepy Video Game Mysteries",
                    "category": "game",
                    "vibe_tag": "Wildcard",
                    "why_it_works": "Deep internet rabbit holes spark comment debates and high watch time.",
                    "sample_hook": "NO ONE CAN EXPLAIN THIS",
                    "search_queries": ["disturbing gaming easter eggs explained", "unsolved video game mysteries iceberg", "creepy gaming details explained"],
                },
            ],
        }

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key, http_options={"timeout": 45000})
        seed_block = f"User's Brainstorm Seed / Mood: '{seed_thought}'" if seed_thought.strip() else "No specific seed typed — proactively brainstorm fresh angles."
        riff_block = f"RIFF TARGET: Spin 4 deeper or twisted sub-niches inspired by: '{riff_from}'" if riff_from.strip() else ""

        prompt = f"""You are a viral content strategist brainstorming niche rabbit holes with a creator.
Region: {region_key} ({'Indian Hinglish/Hindi + global English appeal' if region_key == 'IN' else 'Global English'})
Exploration Mode: {mode.upper()} — {mode_rules}

USER TASTE MEMORY:
{taste_context}

{seed_block}
{riff_block}

RULES:
1. Pitch EXACTLY 4 distinct, vivid niche angles — think subcultures, storytelling formats, debates, mysteries, breakdowns, or comedy dynamics (NOT generic labels like "Gaming Videos").
2. Each angle's search_queries MUST be 100% channel-agnostic (NEVER include YouTuber/channel names, NEVER include spam words like "viral" or "2026").
3. Respect the user's AVOID list strictly.
4. Keep every angle optimized for 22-42s high-retention Shorts & Reels.
"""
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=BrainstormBoard,
                temperature=0.85 if mode == "wildcard" else 0.7,
            ),
        )
        board = BrainstormBoard.model_validate_json(res.text)
        return board.model_dump()
    except Exception as e:
        print(f"  [!] Brainstorm generation error: {e}")
        return {
            "board_summary": f"Brainstorm fallback due to connection blip: {e}",
            "angles": [
                {
                    "angle_id": "breakout-gaming",
                    "niche_title": "Surging Indie Gaming Climaxes",
                    "category": "game",
                    "vibe_tag": "Adjacent Rabbit Hole",
                    "why_it_works": "Fresh gameplay with high emotional reactions catches algorithmic testing pools.",
                    "sample_hook": "HOW DID HE SURVIVE THIS",
                    "search_queries": ["indie horror game gameplay", "funny gaming moments playthrough", "100 days survival challenge gameplay"],
                }
            ]
        }


def scout_brainstorm_angle(
    queries: list[str],
    niche_title: str,
    category: str = "game",
    region: str = "IN",
    timeframe: str = "week",
    min_score: int = 90,
    api_key: str = "",
) -> dict:
    """
    Takes the 3 search queries from a clicked Brainstorm Card, scouts live YouTube videos
    in parallel, filters out hidden/disliked videos, enforces 1-video-per-channel diversity,
    and curates 90+ clippable picks via Gemini 3.5 Flash-Lite.
    """
    profile = load_taste_profile()
    hidden_ids = set(profile.get("hidden_video_ids", []))
    sp_token = YT_SP_FILTERS["week"] if timeframe == "week" else YT_SP_FILTERS["month"]
    default_age = 84.0 if timeframe == "week" else 336.0

    all_entries = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(_run_single_search, q, sp_token, 14) for q in queries[:3]]
        for fut in as_completed(futures):
            try:
                all_entries.extend(fut.result() or [])
            except Exception:
                continue

    seen = {}
    now = time.time()
    for entry in all_entries:
        vid = entry.get("id")
        dur = entry.get("duration") or 0
        views = entry.get("view_count") or 0
        if not vid or vid in seen or vid in hidden_ids or dur < 240 or dur > 12600:
            continue
        ts = entry.get("timestamp") or entry.get("release_timestamp")
        age_hours = max(2.0, (now - ts) / 3600.0) if ts else default_age
        channel = (entry.get("channel") or entry.get("uploader") or "Creator").strip()
        seen[vid] = {
            "video_id": vid,
            "url": f"https://www.youtube.com/watch?v={vid}",
            "title": entry.get("title", "Untitled"),
            "channel": channel,
            "duration": int(dur),
            "views": int(views),
            "views_per_hour": round(views / age_hours, 1),
            "thumbnail": f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
            "category": category,
            "region": region.upper(),
            "clippability_score": 80,
            "viral_angle": f"Strong fit for '{niche_title}'",
            "suggested_language": "hinglish" if region.upper() == "IN" else "english",
        }

    items = list(seen.values())
    if not items:
        return {"niche_title": niche_title, "queries_used": queries, "items": []}

    med_views = max(5000.0, sorted(x["views"] for x in items)[len(items) // 2])
    for it in items:
        it["outlier_ratio"] = round(it["views"] / med_views, 2)
        it["clippability_score"] = _compute_baseline_score(it["views"], it["outlier_ratio"], it["views_per_hour"])

    items.sort(key=lambda x: (x["clippability_score"], x["views_per_hour"]), reverse=True)
    candidates = items[:24]

    curated = _rank_candidates_with_gemini(
        candidates=candidates,
        region=region,
        category=category,
        angle_context=niche_title,
        min_score=min_score,
        api_key=api_key,
    )
    return {"niche_title": niche_title, "queries_used": queries, "items": curated}
