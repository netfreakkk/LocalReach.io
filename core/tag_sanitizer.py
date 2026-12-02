"""
core/tag_sanitizer.py — Two-Layer Tag & Title Sanitizer for LocalReach v3.0

Validates LLM-generated hashtags and YouTube tags, strips transcript stopwords,
fixes apostrophe-broken contractions, and guarantees clean SEO output even when
the LLM falls back or truncates.
"""

import re
from typing import Dict, List, Optional

# ─── Comprehensive stopword + spoken-transcript filler blocklist ───
BANNED_TAG_WORDS = {
    # Standard stopwords
    "the", "and", "for", "that", "this", "with", "from", "they", "them", "their",
    "have", "has", "had", "was", "were", "are", "been", "being", "will", "would",
    "could", "should", "might", "must", "can", "into", "onto", "over", "under",
    "about", "after", "before", "until", "while", "where", "when", "which", "what",
    "who", "whom", "whose", "why", "how", "than", "then", "there", "here", "some",
    "such", "only", "very", "just", "more", "most", "much", "many", "even", "also",
    "back", "down", "away", "around", "inside", "outside", "through", "between",
    "because", "since", "though", "although", "unless", "however", "therefore",
    # Spoken-transcript & YouTube filler words
    "gonna", "wanna", "gotta", "kinda", "sorta", "yeah", "okay", "like", "really",
    "actually", "basically", "literally", "definitely", "probably", "maybe", "sure",
    "pretty", "quite", "little", "stuff", "things", "thing", "kind", "type", "sort",
    "part", "make", "made", "take", "took", "come", "came", "going", "went", "gone",
    "want", "need", "know", "think", "look", "seen", "seem", "mean", "said", "says",
    "tell", "told", "wait", "stop", "start", "work", "find", "found", "keep", "kept",
    "right", "wrong", "good", "best", "huge", "small", "great", "nice", "crazy",
    "weird", "useful", "confused", "certain", "sometimes", "suddenly", "always",
    "never", "ever", "still", "already", "almost", "enough", "other", "another",
    # Broken contraction stems (from \w+ or split-on-apostrophe regex)
    "doesn", "don", "didn", "won", "couldn", "shouldn", "wouldn", "isn",
    "aren", "wasn", "weren", "haven", "hasn", "hadn", "youre", "theyre", "thats",
    # Generic filler tags that do nothing for discoverability
    "game", "games", "video", "clips", "shorts", "algorithm", "reels",
    "viral", "trending", "explore", "explorepage", "fyp", "foryoupage",
    "viralreels", "trendingnow", "growthmindset", "reelsvideo", "viralshorts",
    "viralpost", "dailycontent", "contentcreator",
}


# ─── Words that break titles if they appear as the starting or dangling token ───
LEADING_JUNK = re.compile(
    r"^(?:and|but|so|or|because of this|because of that|because of|because|like|well|um|uh|actually|basically|of that|of this|of|that|this|since|then|if)\b[\s,]+",
    re.IGNORECASE,
)

TRAILING_DANGLING_WORDS = {
    "a", "an", "the", "and", "but", "or", "so", "for", "nor", "yet",
    "to", "of", "in", "on", "at", "by", "with", "from", "into", "onto",
    "about", "after", "before", "until", "while", "because", "if", "that",
    "this", "these", "those", "which", "who", "when", "where", "as",
    "is", "are", "was", "were", "be", "been", "they", "he", "she", "we",
    "i", "you", "it", "my", "your", "his", "her", "their", "our",
    "doesn't", "don't", "didn't", "won't", "can't", "they'd", "you'll", "it's",
}


# ─── Helpers ───

def extract_primary_subject(source_title: str) -> str:
    """
    Extracts the main entity from titles like:
    - "GTA 6: 20 MISTAKES YOU SHOULDN'T MAKE" -> "GTA 6"
    - "15 Early Game Mistakes NOBODY Warned Me About (GTA 6)" -> "GTA 6"
    - "Busting 34 MYTHS in GTA 6" -> "GTA 6"
    - "15 Early Mistakes In GTA 6 You Should Avoid" -> "GTA 6"
    """
    cleaned = (source_title or "").strip()
    if not cleaned:
        return ""

    # 1. Parenthetical subject at end, e.g. "(GTA 6)"
    paren = re.search(r"\(([A-Za-z0-9][A-Za-z0-9\s&]{1,28})\)\s*$", cleaned)
    if paren and len(paren.group(1).split()) <= 4:
        return paren.group(1).strip()

    # 2. Delimiter prefix ("GTA 6: ..." or "GTA 6 - ..."), unless it starts like a listicle
    parts = re.split(r"\s*[:|\-—]\s*", cleaned)
    listicle_start = re.compile(r"^(?:\d+|busting|testing|trying|playing|finding|how\s+to|top|why|all)\b", re.IGNORECASE)
    if len(parts) > 1 and not listicle_start.match(parts[0].strip()):
        head = parts[0].strip()
        if 1 <= len(head.split()) <= 4:
            return head

    # 3. Extract subject after "in <Subject>" (stops before trailing clauses like "you/that/before")
    in_match = re.search(
        r"\bin\s+([A-Za-z0-9][A-Za-z0-9\s'\-&]{1,30}?)(?=\s+(?:you|that|before|after|without|for|with|to|so|and|but|on|at)\b|[!?\.(\|\-—]|$)",
        cleaned,
        re.IGNORECASE,
    )
    if in_match:
        cand = in_match.group(1).strip()
        if 1 <= len(cand.split()) <= 4:
            return cand

    # 4. Fallback: strip leading listicle count ("50 GTA 6 Easter Eggs" -> "GTA 6")
    stripped = re.sub(r"^\d+\+?\s+", "", cleaned).strip()
    words = stripped.split()
    return " ".join(words[:3]) if len(words) > 4 else stripped


def normalize_hashtag(raw: str) -> str:
    """Converts 'GTA 6 Tips' -> '#GTA6Tips', rejecting junk/stopwords."""
    # Remove apostrophes inside words first so "shouldn't" doesn't split
    cleaned = raw.strip().lstrip("#").replace("\u2019", "").replace("'", "")
    # Keep only alphanumeric characters
    compact = re.sub(r"[^A-Za-z0-9]", "", cleaned)
    if len(compact) < 3 or len(compact) > 28 or compact.lower() in BANNED_TAG_WORDS:
        return ""
    return f"#{compact}"


def normalize_yt_tag(raw: str) -> str:
    """Cleans a YouTube Studio search phrase while keeping spaces & apostrophes."""
    tag = re.sub(r"\s+", " ", raw.strip().strip("#").strip(","))
    # Reject single-word stopwords or broken contraction stems
    words = [w.lower().strip("'\"") for w in tag.split()]
    if not words or len(tag) < 3:
        return ""
    if len(words) == 1 and words[0] in BANNED_TAG_WORDS:
        return ""
    if all(w in BANNED_TAG_WORDS for w in words):
        return ""
    return tag


def build_clean_tags(
    source_title: str,
    creator: str,
    genre: str,
    llm_ig_hashtags: Optional[List[str]] = None,
    llm_yt_tags: Optional[List[str]] = None,
    clip_keywords: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Validates LLM-generated tags and guarantees clean, high-intent IG + YT tags
    even when the LLM fails or falls back.

    Returns:
        {
            "ig_hashtags": "#Tag1 #Tag2 ...",        # space-separated string
            "ig_hashtags_list": ["#Tag1", "#Tag2"],   # list for schema
            "yt_tags": "tag1, tag2, ...",              # csv string
            "yt_tags_list": ["tag1", "tag2"],          # list for schema
        }
    """
    subject = extract_primary_subject(source_title)
    subject_compact = re.sub(r"[^A-Za-z0-9]", "", subject)
    genre_clean = re.sub(r"[^A-Za-z0-9]", "", genre or "Gaming")
    if genre_clean.lower() in ("game", "games"):
        genre_clean = "Gaming"

    # --- 1. Instagram 5-Hashtag Builder ---
    ig_pool: List[str] = []
    seen_ig = set()

    def add_ig(candidate: str):
        tag = normalize_hashtag(candidate)
        if tag and tag.lower() not in seen_ig:
            seen_ig.add(tag.lower())
            ig_pool.append(tag)

    # Always anchor #1 with the primary subject (e.g., #GTA6)
    add_ig(subject_compact)

    # Add validated LLM hashtags next
    for t in (llm_ig_hashtags or []):
        add_ig(t)

    # Backfill with high-signal niche/discovery tags if fewer than 5 survive
    fallback_ig = [
        f"{subject_compact}Tips" if subject_compact else "",
        f"GrandTheftAuto6" if "gta" in subject.lower() else f"{subject_compact}Gameplay" if subject_compact else "",
        "RockstarGames" if "gta" in subject.lower() else f"{genre_clean}Tips",
        f"{genre_clean}Shorts" if genre_clean else "",
        genre_clean,
    ]
    for fb in fallback_ig:
        if len(ig_pool) >= 5:
            break
        add_ig(fb)

    # --- 2. YouTube Studio Tags Builder (<= 480 chars) ---
    yt_pool: List[str] = []
    seen_yt = set()

    def add_yt(candidate: str):
        tag = normalize_yt_tag(candidate)
        if tag and tag.lower() not in seen_yt:
            seen_yt.add(tag.lower())
            yt_pool.append(tag)

    # Anchors
    add_yt(subject)
    for t in (llm_yt_tags or []):
        add_yt(t)

    # Safe fallback phrases built from subject + clip-specific non-stopword nouns
    for kw in (clip_keywords or []):
        clean_kw = normalize_yt_tag(kw)
        if clean_kw and subject.lower() not in clean_kw.lower():
            add_yt(f"{subject} {clean_kw}")

    fallback_yt = [
        f"{subject} tips",
        f"{subject} guide",
        f"{subject} mistakes to avoid",
        f"{subject} shorts",
        source_title.strip(),  # Full title, never apostrophe-sliced
        creator.strip() if creator else "",
        f"{genre_clean.lower()} tips",
        f"{genre_clean.lower()} shorts",
    ]
    for fb in fallback_yt:
        if len(yt_pool) >= 12:
            break
        add_yt(fb)

    # Enforce YouTube's 500-character total tag limit safely
    selected_yt: List[str] = []
    total_len = 0
    for tag in yt_pool:
        added_len = len(tag) + (2 if selected_yt else 0)
        if total_len + added_len > 480:
            break
        selected_yt.append(tag)
        total_len += added_len

    return {
        "ig_hashtags": " ".join(ig_pool[:5]),
        "ig_hashtags_list": ig_pool[:5],
        "yt_tags": ", ".join(selected_yt),
        "yt_tags_list": selected_yt,
    }


def build_clean_title(
    raw_title: str,
    subject: str = "",
    max_body_chars: int = 55,
    suffix: str = "#Shorts",
) -> str:
    """
    Cleans a raw LLM or fallback transcript title:
    - Removes duplicate #Shorts and leading mid-sentence fillers
    - Cuts strictly on whole-word boundaries (never mid-word)
    - Strips dangling trailing conjunctions/prepositions/pronouns
    - Guarantees proper capitalization and clean ending punctuation
    """
    # 1. Strip any existing #Shorts tag and normalize whitespace
    text = re.sub(r"#shorts\b", "", raw_title or "", flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()

    # 2. Strip leading mid-sentence connectors repeatedly
    while True:
        cleaned = LEADING_JUNK.sub("", text).strip()
        if cleaned == text:
            break
        text = cleaned

    # 3. Prefer the first complete sentence/clause if it's already a solid hook
    first_clause = re.split(r"(?<=[.!?])\s+", text)[0].strip()
    if 18 <= len(first_clause) <= max_body_chars:
        text = first_clause

    # 4. Word-safe truncation (NEVER slice mid-word)
    truncated = False
    if len(text) > max_body_chars:
        truncated = True
        cut = text[:max_body_chars].rsplit(" ", 1)[0].strip()
        text = cut if cut else text[:max_body_chars].strip()

    # 5. Strip trailing punctuation & dangling words
    text = text.rstrip(" ,;:-\u2014\u2026.")
    words = text.split()
    while len(words) > 3 and words[-1].lower().strip(".,!?;:\"'") in TRAILING_DANGLING_WORDS:
        words.pop()
    text = " ".join(words).rstrip(" ,;:-\u2014\u2026.")

    # 6. Fallback guard if the transcript fragment was too mangled
    if len(text) < 12 and subject:
        text = f"Don't Make This Mistake in {subject}"
        truncated = False

    # 7. Capitalize first character without breaking acronyms
    if text:
        text = text[0].upper() + text[1:]

    # 8. Clean ending: avoid ugly "..." unless genuinely truncated without punctuation
    if truncated and text and text[-1] not in ".!?":
        text = f"{text}..."
    elif text.endswith(".") and not text.endswith("..."):
        text = text[:-1]

    return f"{text} {suffix}".strip()


def sanitize_hook_banner_v2(hook: str) -> str:
    """
    Cleans hook banner WITHOUT deleting words from the middle of the sentence:
    - Preserves negations (NOT, NO, NEVER, DON'T) and grammar
    - Strips leading conjunction fragments (BUT, AND, SO, BECAUSE, LIKE)
    - Strips trailing dangling prepositions/articles/broken contraction stems
    - Clamps to 2-7 words in ALL CAPS
    """
    # Keep apostrophes temporarily so DON'T / SHOULDN'T stay intact, then drop apostrophe cleanly
    cleaned = re.sub(r"[^A-Za-z0-9 '\-!?]", "", hook or "").replace("'", "").strip().upper()
    cleaned = re.sub(r"\s+", " ", cleaned)
    words = cleaned.split()

    leading_junk = {"BUT", "AND", "SO", "OR", "BECAUSE", "THEN", "HOWEVER", "ALSO", "LIKE"}
    trailing_junk = {
        "THE", "A", "AN", "AND", "OR", "OF", "TO", "IN", "ON", "AT", "BY",
        "FOR", "WITH", "FROM", "INTO", "ABOUT", "DON", "DOESN", "DIDN",
        "SHOULDN", "WOULDN", "WON", "ISN", "AREN", "WASN", "WEREN",
        "THAT", "THIS", "THESE", "THOSE", "WHAT", "WHICH", "WHO",
        "MY", "YOUR", "HIS", "HER", "THEIR", "OUR", "BUT", "SO", "THEN",
    }

    while len(words) > 2 and words[0] in leading_junk:
        words.pop(0)
    if len(words) > 7:
        words = words[:7]
    while len(words) > 2 and words[-1] in trailing_junk:
        words.pop()

    if len(words) < 2:
        words = (words + ["MOMENT"]) if words else ["HIGHLIGHT", "MOMENT"]

    return " ".join(words)
