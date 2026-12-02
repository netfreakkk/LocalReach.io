import re
from pathlib import Path
from typing import Optional, Tuple, List
from .schema import ViralClipSpec
from .config import GEMINI_API_KEY
from .tag_sanitizer import (
    build_clean_tags,
    build_clean_title,
    sanitize_hook_banner_v2,
    extract_primary_subject,
    BANNED_TAG_WORDS,
)

# -----------------------------------------------------------------------------
# 1. ANTI-HALLUCINATION & TROPE DETECTION PATTERNS
# -----------------------------------------------------------------------------
# Tropes frequently hallucinated by LLMs when analyzing gaming, movies, or podcasts
# based merely on titles rather than true scene content.
SUSPICIOUS_TROPES = [
    # Gaming hallucinations
    r"\b(heist|bank\s*heist|bank\s*robbery|vault\s*heist)\b",
    r"\b(1\s*hp|1v\d|clutch|insane\s*sniper|headshot\s*only|flawless\s*ace)\b",
    r"\b(boat\s*mission|plane\s*crash|secret\s*ending|easter\s*egg\s*found)\b",
    r"\b(broke\s*keyboard|rage\s*quit|unbanned|hacker\s*caught)\b",
    r"\b(lucia\s*dies|jason\s*betrays|final\s*mission)\b",
    # Movie/Cinema hallucinations
    r"\b(deleted\s*scene|alternate\s*ending|actors\s*didn't\s*know|real\s*death)\b",
    # Podcast/Talk hallucinations
    r"\b(secret\s*billionaire|exposed\s*scam|leaked\s*audio|arrested)\b"
]

# Sensitive words that trigger platform community guideline strikes / demonetization
UNSAFE_TERMS = {
    r"\b(fuck|fucking|fucker)\b": "f***",
    r"\b(bitch|bitches)\b": "b****",
    r"\b(shit|shitty)\b": "s***",
    r"\b(asshole|bastard)\b": "a**hole",
    r"\b(kill\s*yourself|suicide)\b": "[blocked]",
}

def detect_hallucination(text: str, dialogue_text: str) -> bool:
    """
    Checks if text contains high-risk trope keywords that do NOT
    appear anywhere in the actual spoken dialogue or scene transcript.
    Returns True if hallucination or unsubstantiated trope is detected.
    """
    if not text:
        return False
        
    combined = text.lower()
    dialogue_lower = (dialogue_text or "").lower()
    
    for pattern in SUSPICIOUS_TROPES:
        match = re.search(pattern, combined)
        if match:
            # Extract root word of matched trope
            matched_phrase = match.group(0).lower()
            keywords = [w for w in matched_phrase.split() if len(w) > 3]
            # If none of the trope keywords exist in creator's dialogue, it is hallucinated
            if not any(kw in dialogue_lower for kw in keywords):
                return True
    return False

def sanitize_hook_banner(hook: str) -> str:
    """
    Cleans up on-screen hook banner via sanitize_hook_banner_v2:
    - ALL CAPS Latin alphabet
    - Strips broken contraction stems (DON, DOESN, SHOULDN)
    - Length clamped to 3-6 words for mobile screens
    - Never ends in a dangling stopword or broken stem.
    """
    return sanitize_hook_banner_v2(hook)

def censor_unsafe_terms(text: str) -> str:
    """
    Mildly masks explicit profanity or policy-sensitive terms to protect creator accounts
    from demonetization, age-restrictions, or algorithmic shadowbans on Shorts & Reels.
    """
    if not text:
        return ""
    censored = text
    for pattern, replacement in UNSAFE_TERMS.items():
        censored = re.sub(pattern, replacement, censored, flags=re.IGNORECASE)
    return censored

def validate_and_clamp_boundaries(
    start_s: float, 
    end_s: float, 
    max_video_duration: float = 0.0,
    min_duration: float = 22.0,
    max_duration: float = 45.0
) -> Tuple[float, float]:
    """
    Enforces platform duration guardrails (YouTube Shorts & IG Reels limit: < 60s).
    Prevents out-of-bounds timestamps and negative offsets.
    """
    start = max(0.0, round(start_s, 2))
    end = round(end_s, 2)
    dur = end - start

    clamped_dur = max(min_duration, min(max_duration, dur))
    end = start + clamped_dur

    if max_video_duration > 0.0:
        if end > max_video_duration:
            end = max_video_duration
            start = max(0.0, end - min(clamped_dur, max_video_duration))

    return round(start, 2), round(end, 2)

def extract_offline_grounded_hook(
    dialogue_text: str,
    content_type: str = "general",
    video_title: str = ""
) -> Tuple[str, str]:
    """
    Offline Anti-Hallucination Fallback:
    Derives an authentic, factual hook strictly from the creator's actual spoken words.
    Guarantees 0% hallucinated clickbait tropes and word-safe title truncation.
    """
    sentences = [s.strip() for s in re.split(r'[\.\?!]', dialogue_text) if len(s.strip()) > 5]
    subj = extract_primary_subject(video_title) if video_title else ""
    if not sentences:
        fallback_title = build_clean_title(f"Must Watch Moment in {subj}" if subj else "Must Watch Moment", subject=subj)
        fallback_hooks = {
            "game": ("INTENSE GAMEPLAY", fallback_title),
            "movie": ("ICONIC SCENE", fallback_title),
            "general": ("KEY MOMENT", fallback_title)
        }
        return fallback_hooks.get(content_type, ("HIGHLIGHT MOMENT", fallback_title))
    
    first = sentences[0]
    meaningful = [
        w for w in re.findall(r'[A-Za-z0-9]+', first) 
        if len(w) > 2 and w.lower() not in BANNED_TAG_WORDS
    ][:4]
    
    if len(meaningful) >= 2:
        hook = sanitize_hook_banner_v2(" ".join(meaningful))
    else:
        hook = sanitize_hook_banner_v2(first)

    clean_first = censor_unsafe_terms(first)
    title = build_clean_title(clean_first, subject=subj)
    return hook, title

def ground_post_pack_clip(
    clip: ViralClipSpec, 
    video_title: str = "", 
    content_type: str = "general"
) -> ViralClipSpec:
    """
    Ensures that Instagram caption hooks, search SEO paragraphs, and tags in the post pack
    match the grounded hook banner and do not retain hallucinated tropes (like 'bank heist' or 'boat mission').
    """
    hook = clip.on_screen_hook
    title = clip.yt_shorts_title
    
    # Check if caption or seo context contains suspicious tropes that don't match the hook
    trope_found = False
    for pat in SUSPICIOUS_TROPES:
        if re.search(pat, f"{clip.ig_caption_hook} {clip.ig_seo_keyword_paragraph}", re.IGNORECASE):
            trope_found = True
            break

    if trope_found:
        # Re-ground the IG caption and SEO paragraph to match the actual hook and title
        clip.ig_caption_hook = f"When this happened in {video_title or 'the game'}: '{hook}'! 🤯🔥"
        clip.ig_seo_keyword_paragraph = (
            f"Watch this real moment featuring '{hook}' from {video_title or 'this session'}. "
            f"Highlighting authentic reactions, gameplay, and storyline moments. "
            f"Follow for more viral {content_type} shorts and daily clips!"
        )
        
        # Clean up tags using build_clean_tags: rejects tropes and transcript filler
        subj_words = [w for w in hook.split() if w.lower() not in BANNED_TAG_WORDS]
        clean_bundles = build_clean_tags(
            source_title=video_title or title,
            creator="",
            genre=content_type,
            llm_ig_hashtags=clip.niche_hashtags,
            llm_yt_tags=clip.yt_studio_tags,
            clip_keywords=subj_words,
        )
        clip.niche_hashtags = clean_bundles["ig_hashtags_list"]
        clip.yt_studio_tags = clean_bundles["yt_tags_list"]

    return clip

def is_malformed_banner(hook: str, dialogue_text: str = "") -> bool:
    """Checks if a banner is syntactically broken, starts with a leading conjunction, ends in an awkward dangling stopword, or has zero grounding."""
    if not hook:
        return True
    words = hook.strip().upper().split()
    if len(words) < 2 or len(words) > 7:
        return True

    leading_fragments = {"BUT", "AND", "SO", "OR", "BECAUSE", "THEN", "HOWEVER", "ALSO", "LIKE"}
    if words[0] in leading_fragments:
        return True

    dangling_stopwords = {
        "THE", "A", "AN", "AND", "OR", "OF", "TO", "IN", "ON", "AT", "BY", 
        "FOR", "WITH", "ABOUT", "AGAINST", "BETWEEN", "INTO", "THROUGH", 
        "DURING", "BEFORE", "AFTER", "ABOVE", "BELOW", "FROM", "UP", "DOWN", 
        "IN", "OUT", "OFF", "OVER", "UNDER", "AGAIN", "FURTHER", "THEN", "ONCE", 
        "HERE", "THERE", "WHEN", "WHERE", "WHY", "HOW", "ALL", "ANY", "BOTH", 
        "EACH", "FEW", "MORE", "MOST", "OTHER", "SOME", "SUCH", "NO", "NOR", 
        "NOT", "ONLY", "OWN", "SAME", "SO", "THAN", "TOO", "VERY", "S", "T", 
        "CAN", "WILL", "JUST", "DON", "SHOULD", "NOW", "YOU", "HE", "SHE", 
        "THEY", "WE", "ME", "HIM", "HER", "US", "THEM", "MY", "YOUR", "HIS", 
        "ITS", "OUR", "THEIR", "MINE", "YOURS", "HERS", "OURS", "THEIRS"
    }
    if words[-1] in dangling_stopwords:
        return True
    return False

def refine_and_ground_clip(
    clip: ViralClipSpec,
    words: list[dict],
    video_title: str = "",
    content_type: str = "general",
    api_key: str = ""
) -> ViralClipSpec:
    """
    CORE FACTUAL GROUNDING GUARDRAIL:
    Ensures on-screen hook banner, YouTube Shorts title, Instagram caption, and SEO
    correspond 100% truthfully to what is ACTUALLY being spoken and displayed.
    Eliminates AI hallucinations and repairs malformed banners.
    """
    # 1. Sanitize text for profanity & safety
    clip.on_screen_hook = censor_unsafe_terms(clip.on_screen_hook)
    clip.yt_shorts_title = censor_unsafe_terms(clip.yt_shorts_title)
    clip.ig_caption_hook = censor_unsafe_terms(clip.ig_caption_hook)

    if not words:
        clip.on_screen_hook = sanitize_hook_banner(clip.on_screen_hook)
        return ground_post_pack_clip(clip, video_title=video_title, content_type=content_type)

    # Extract dialogue text from word timestamps
    dialogue_words = [w.get("word", "").strip() for w in words if w.get("word", "").strip()]
    dialogue_text = " ".join(dialogue_words[:70]).strip()
    
    if len(dialogue_text) < 10:
        clip.on_screen_hook = sanitize_hook_banner(clip.on_screen_hook)
        return ground_post_pack_clip(clip, video_title=video_title, content_type=content_type)

    # 2. Check if existing hook or title contains suspicious ungrounded tropes or is malformed
    is_suspicious = detect_hallucination(f"{clip.on_screen_hook} {clip.yt_shorts_title}", dialogue_text)
    is_malformed = is_malformed_banner(clip.on_screen_hook, dialogue_text)
    needs_refinement = is_suspicious or is_malformed

    active_key = api_key or GEMINI_API_KEY
    # 3. If suspicious/malformed and Gemini API key is present, execute grounding verification
    if needs_refinement and active_key:
        try:
            from google import genai
            client = genai.Client(api_key=active_key, http_options={"timeout": 25000})
            
            prompt = f"""
            You are a short-form video factual grounding and anti-hallucination engine.
            Source Video: "{video_title or 'Video'}" [Genre: {content_type.upper()}]
            
            The creator's ACTUAL spoken dialogue in this exact 22-42s clip is:
            "{dialogue_text}"
            
            Previous draft hook: "{clip.on_screen_hook}"
            Previous draft title: "{clip.yt_shorts_title}"
            
            CRITICAL ANTI-HALLUCINATION & GRAMMAR RULES:
            1. You MUST NEVER invent fake events, heists, shootouts, or actions that do not actually happen.
            2. The hook banner must be 3 to 5 words in ALL CAPS, complete, grammatically punchy, and NEVER end in a dangling preposition, pronoun, or unfinished phrase (e.g. NEVER "ACTUALLY STOLE MOTHER" or "WHY NOT NAME YOU").
            3. Must be strictly in English / Latin alphabet (A-Z).
            
            Output strictly in this format:
            HOOK: <3 to 5 words in ALL CAPS, punchy, complete, and truthful to this dialogue>
            TITLE: <High-CTR YouTube Shorts title under 55 characters matching this actual moment>
            RATIONALE: <1 sentence explaining why this real moment is entertaining>
            IG_HOOK: <1 punchy sentence for Instagram/TikTok caption matching this exact dialogue>
            SEARCH_CONTEXT: <2 sentences describing the real scene for search algorithms>
            """
            
            for m in ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.1-flash-lite"]:
                try:
                    res = client.models.generate_content(model=m, contents=prompt)
                    text = res.text
                    
                    hook_m = re.search(r'HOOK:\s*([^\n\r]+)', text, re.IGNORECASE)
                    title_m = re.search(r'TITLE:\s*([^\n\r]+)', text, re.IGNORECASE)
                    rat_m = re.search(r'RATIONALE:\s*([^\n\r]+)', text, re.IGNORECASE)
                    ig_m = re.search(r'IG_HOOK:\s*([^\n\r]+)', text, re.IGNORECASE)
                    ctx_m = re.search(r'SEARCH_CONTEXT:\s*([^\n\r]+(?:\n[^\n\r]+)?)', text, re.IGNORECASE)
                    
                    if hook_m:
                        new_hook = sanitize_hook_banner_v2(hook_m.group(1))
                        if len(new_hook.split()) >= 2 and not is_malformed_banner(new_hook):
                            clip.on_screen_hook = new_hook
                    if title_m:
                        new_title = censor_unsafe_terms(title_m.group(1).strip())
                        if new_title:
                            clip.yt_shorts_title = build_clean_title(new_title, subject=extract_primary_subject(video_title))
                    if rat_m:
                        clip.hook_rationale = rat_m.group(1).strip()
                    if ig_m:
                        clip.ig_caption_hook = censor_unsafe_terms(ig_m.group(1).strip())
                    if ctx_m:
                        clip.ig_seo_keyword_paragraph = censor_unsafe_terms(ctx_m.group(1).strip().replace("\n", " "))
                    
                    return ground_post_pack_clip(clip, video_title=video_title, content_type=content_type)
                except Exception:
                    continue
        except Exception:
            pass

    # 4. Deterministic offline fallback if suspicious/malformed and API was unreachable
    if needs_refinement:
        offline_hook, offline_title = extract_offline_grounded_hook(dialogue_text, content_type, video_title=video_title)
        clip.on_screen_hook = offline_hook
        clip.yt_shorts_title = offline_title
        clip.hook_rationale = f"Factual dialogue moment extracted from creator's words: '{dialogue_text[:40]}...'"
    else:
        clip.on_screen_hook = sanitize_hook_banner_v2(clip.on_screen_hook)

    return ground_post_pack_clip(clip, video_title=video_title, content_type=content_type)

def generate_fair_use_notice(source_url: str, video_title: str = "", channel_credit: str = "") -> dict:
    """
    Copyright & Platform Policy Guardrail:
    Generates proper creator attribution and Section 107 Fair Use disclaimers
    to protect content from automated copyright strikes and ensure compliance.
    """
    credit = channel_credit.strip() if channel_credit else ""
    if not credit:
        credit = "Original Content Creator"

    disclaimer = (
        f"Original Creator Credit: {credit}\n"
        f"Full Video Source: {source_url}\n"
        "Disclaimer: This short-form clip is created under Fair Use for highlight, commentary, and review purposes. "
        "All copyright and trademarks belong to their respective owners."
    )
    return {
        "creator": credit,
        "source_url": source_url,
        "disclaimer": disclaimer
    }
