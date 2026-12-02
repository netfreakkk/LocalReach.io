import re
import os
import sys
import wave
import json
import threading
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from pydantic import BaseModel
from .guardrails import censor_unsafe_terms

# Add NVIDIA CUDA & cuDNN DLL directories to DLL search path on Windows
if sys.platform == "win32":
    site_packages = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if site_packages.exists():
        for bin_dir in site_packages.glob("*/bin"):
            if bin_dir.is_dir():
                try:
                    os.add_dll_directory(str(bin_dir))
                except Exception:
                    pass
                if str(bin_dir) not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")

# Monkey-patch PyAV open() to ensure compatibility across av library versions
import av
_orig_av_open = av.open
def _safe_av_open(*args, **kwargs):
    kwargs.pop("metadata_errors", None)
    return _orig_av_open(*args, **kwargs)
av.open = _safe_av_open

from faster_whisper import WhisperModel

# -----------------------------------------------------------------------------
# 1. HINDI TO COLLOQUIAL ROMANIZED HINGLISH TRANSLITERATION ENGINE
# -----------------------------------------------------------------------------
COLLOQUIAL_MAP = {
    # Pronouns
    "मैं": "main", "मुझे": "mujhe", "मुझको": "mujhko", "मेरा": "mera", "मेरी": "meri", "मेरे": "mere",
    "हम": "hum", "हमें": "humein", "हमको": "humko", "हमारा": "hamara", "हमारी": "hamari", "हमारे": "hamare",
    "तू": "tu", "तुझे": "tujhe", "तेरा": "tera", "तेरी": "teri", "तेरे": "tere",
    "तुम": "tum", "तुम्हें": "tumhein", "तुम्हारा": "tumhara", "तुम्हारी": "tumhari", "तुम्हारे": "tumhare",
    "आप": "aap", "आपको": "aapko", "आपका": "aapka", "आपकी": "aapki", "आपके": "aapke",
    "यह": "yeh", "ये": "yeh", "इस": "is", "इसको": "isko", "इसका": "iska", "इसकी": "iski", "इसके": "iske", "इसमें": "ismein",
    "वह": "woh", "वो": "woh", "उस": "us", "उसको": "usko", "उसका": "uska", "उसकी": "uski", "उसके": "uske", "उसमें": "usmein",
    "कौन": "kaun", "क्या": "kya", "कोई": "koi", "कुछ": "kuch", "सब": "sab", "सभी": "sabhi", "लोग": "log",
    
    # Questions
    "क्यों": "kyun", "कैसे": "kaise", "कहाँ": "kahan", "कहां": "kahan", "कब": "kab", "कितना": "kitna", "कितने": "kitne", "कितनी": "kitni",
    
    # Helping verbs / copula
    "है": "hai", "हैं": "hain", "हो": "ho", "हूँ": "hoon", "हूं": "hoon",
    "था": "tha", "थी": "thi", "थे": "the",
    "गा": "ga", "गी": "gi", "गे": "ge", "होगा": "hoga", "होगी": "hogi", "होंगे": "honge",
    
    # Common verbs
    "कर": "kar", "करना": "karna", "करने": "karne", "करनी": "karni", "करता": "karta", "करती": "karti", "करते": "karte", "करो": "karo", "कीजिये": "kijiye", "किया": "kiya", "किए": "kiye", "की": "ki",
    "रहा": "raha", "रही": "rahi", "रहे": "rahe",
    "जा": "ja", "जाना": "jaana", "जाने": "jaane", "जाता": "jaata", "जाती": "jaati", "जाते": "jaate", "जाओ": "jao", "जाइए": "jaiye", "गया": "gaya", "गई": "gayi", "गए": "gaye",
    "आ": "aa", "आना": "aana", "आने": "aane", "आता": "aata", "आती": "aati", "आते": "aate", "आओ": "aao", "आइए": "aaiye", "आया": "aaya", "आई": "aayi", "आए": "aaye",
    "देख": "dekh", "देखना": "dekhna", "देखने": "dekhne", "देखो": "dekho", "देखा": "dekha", "देखे": "dekhe",
    "बोल": "bol", "बोलना": "bolna", "बोला": "bola", "बोलो": "bolo",
    "ले": "le", "लेना": "lena", "लेने": "lene", "लेकर": "lekar", "लिया": "liya", "लिये": "liye", "लिए": "liye", "लो": "lo",
    "दे": "de", "देना": "dena", "देने": "dene", "दिया": "diya", "दिए": "diye", "दो": "do",
    "मार": "maar", "मारना": "maarna", "मारा": "maara", "मारो": "maaro",
    "चल": "chal", "चलना": "chalna", "चलो": "chalo", "चला": "chala", "चले": "chale",
    "रुक": "ruk", "रुकना": "rukna", "रुको": "ruko", "रुका": "ruka",
    "भाग": "bhag", "भागो": "bhago", "भागा": "bhaga",
    "उड़ा": "uda", "उड़ाने": "udaane", "उड़ाया": "udaaya", "उड़": "ud",
    
    # Particles / Prepositions / Conjunctions
    "में": "mein", "से": "se", "को": "ko", "का": "ka", "की": "ki", "के": "ke", "पे": "pe", "पर": "par",
    "तो": "toh", "और": "aur", "या": "ya", "नहीं": "nahi", "ना": "na", "भी": "bhi", "ही": "hi",
    "लेकिन": "lekin", "मगर": "magar", "परंतु": "parantu", "क्योंकि": "kyunki", "इसलिए": "isliye",
    "अब": "ab", "तब": "tab", "जब": "jab", "यहाँ": "yahan", "वहाँ": "wahan", "वहां": "wahan",
    "बहुत": "bahut", "ज्यादा": "zyada", "कम": "kam", "थोड़ा": "thoda", "थोड़ी": "thodi",
    "अच्छा": "achha", "अच्छी": "achhi", "अच्छे": "achhe", "बुरा": "bura", "गलत": "galat", "सही": "sahi",
    "पहला": "pehla", "पहली": "pehli", "पहले": "pehle", "दूसरा": "doosra", "तीसरा": "teesra",
    
    # Conversational & Gaming Terms
    "भाई": "bhai", "यार": "yaar", "दोस्त": "dost", "बंदा": "banda", "बंदे": "bande", "डूनी": "Donny", "डोनी": "Donny",
    "गन": "gun", "गनशूट": "gunshoot", "शूट": "shoot", "प्लेन": "plane", "गाड़ी": "gadi", "गाड़ी": "gadi",
    "मिशन": "mission", "काम": "kaam", "पैसा": "paisa", "पैसे": "paise", "लड़ाई": "ladai", "झगड़ा": "jhagda",
    "कार": "car", "पुलिस": "police", "सामने": "saamne",
    "पीछे": "peeche", "अंदर": "andar", "बाहर": "bahar", "ऊपर": "upar", "नीचे": "neeche"
}

DEV_VOWELS = {
    'अ': 'a', 'आ': 'aa', 'इ': 'i', 'ई': 'ee', 'उ': 'u', 'ऊ': 'oo',
    'ऋ': 'ri', 'ए': 'e', 'ऐ': 'ai', 'ओ': 'o', 'औ': 'au', 'अं': 'an', 'अः': 'ah'
}

DEV_MATRAS = {
    'ा': 'a', 'ि': 'i', 'ी': 'i', 'ु': 'u', 'ू': 'u', 'ृ': 'ri',
    'े': 'e', 'ै': 'ai', 'ो': 'o', 'ौ': 'au', 'ं': 'n', 'ँ': 'n', 'ः': 'h'
}

DEV_CONSONANTS = {
    'क': 'k', 'ख': 'kh', 'ग': 'g', 'घ': 'gh', 'ङ': 'ng',
    'च': 'ch', 'छ': 'chh', 'ज': 'j', 'झ': 'jh', 'ञ': 'ny',
    'ट': 't', 'ठ': 'th', 'ड': 'd', 'ढ': 'dh', 'ण': 'n',
    'त': 't', 'थ': 'th', 'द': 'd', 'ध': 'dh', 'न': 'n',
    'प': 'p', 'फ': 'ph', 'ब': 'b', 'भ': 'bh', 'म': 'm',
    'य': 'y', 'र': 'r', 'ल': 'l', 'व': 'v',
    'श': 'sh', 'ष': 'sh', 'स': 's', 'ह': 'h',
    'क़': 'q', 'ख़': 'kh', 'ग़': 'gh', 'ज़': 'z', 'ड़': 'd', 'ढ़': 'dh', 'फ़': 'f'
}

def transliterate_devanagari_word(word: str) -> str:
    """Schwa-aware Hindi-to-Latin phonetic transliterator for out-of-vocabulary words."""
    out = []
    i = 0
    n = len(word)
    while i < n:
        char = word[i]
        
        # Nukta combination
        if i + 1 < n and word[i + 1] == '़':
            comb = char + '़'
            if comb in DEV_CONSONANTS:
                char = comb
                i += 1
                
        if char in DEV_VOWELS:
            out.append(DEV_VOWELS[char])
        elif char in DEV_CONSONANTS:
            cons = DEV_CONSONANTS[char]
            if i + 1 < n:
                next_c = word[i + 1]
                if next_c in DEV_MATRAS:
                    out.append(cons + DEV_MATRAS[next_c])
                    i += 1
                elif next_c == '्':  # Virama (suppress inherent 'a')
                    out.append(cons)
                    i += 1
                elif next_c in DEV_CONSONANTS:
                    # Inherent 'a' between consonants
                    out.append(cons + 'a')
                else:
                    out.append(cons)
            else:
                # Terminal consonant: Hindi schwa deletion (NO trailing 'a')
                out.append(cons)
        elif char in DEV_MATRAS:
            out.append(DEV_MATRAS[char])
        elif char != '्':
            out.append(char)
        i += 1
        
    res = "".join(out)
    res = re.sub(r'a{3,}', 'aa', res)  # Preserves valid 'aa' long vowels like jaana/aana
    return res

def to_colloquial_hinglish(text: str) -> str:
    """Converts mixed Hindi / Devanagari text into natural colloquial Hinglish."""
    if not text:
        return ""
    words = text.split()
    res = []
    for w in words:
        if not re.search(r'[\u0900-\u097F]', w):
            res.append(w)
            continue
            
        prefix = re.match(r'^[^\w\u0900-\u097F]*', w).group(0)
        suffix = re.search(r'[^\w\u0900-\u097F]*$', w).group(0)
        core = w[len(prefix):len(w)-len(suffix)] if (len(w) - len(suffix)) >= len(prefix) else w
        
        if core in COLLOQUIAL_MAP:
            converted = COLLOQUIAL_MAP[core]
        else:
            converted = transliterate_devanagari_word(core)
            
        res.append(f"{prefix}{converted}{suffix}")
    return " ".join(res)

def clean_to_latin(text: str) -> str:
    """Transliterates Devanagari to Hinglish and enforces a strict ASCII whitelist."""
    if not text:
        return ""
    text = to_colloquial_hinglish(text)
    # Strict whitelist kills Chinese, Arabic, Urdu, Cyrillic, and broken glyphs while keeping % and punctuation
    text = re.sub(r"[^A-Za-z0-9\s'\-\.,!\?%]", "", text)
    return re.sub(r"\s+", " ", text).strip()

def format_ass_time(seconds: float) -> str:
    """Converts seconds float to standard ASS timestamp format H:MM:SS.cc with proper rollover."""
    total_centis = int(round(max(0.0, seconds) * 100))
    centis = total_centis % 100
    total_secs = total_centis // 100
    secs = total_secs % 60
    total_mins = total_secs // 60
    mins = total_mins % 60
    hrs = total_mins // 60
    return f"{hrs}:{mins:02d}:{secs:02d}.{centis:02d}"

# -----------------------------------------------------------------------------
# 2. WHISPER SINGLETON & MULTI-LAYER STREAMER VOICE ISOLATION
# -----------------------------------------------------------------------------
_WHISPER_MODEL_CACHE = {}
_WHISPER_LOCK = threading.Lock()

def get_whisper_model(model_size: str = "large-v3-turbo", force_cpu: bool = False) -> WhisperModel:
    """Thread-safe singleton loader (CUDA int8_float16 first, CPU int8 fallback)."""
    cache_key = f"{model_size}_cpu" if force_cpu else model_size
    if cache_key not in _WHISPER_MODEL_CACHE:
        if not force_cpu:
            try:
                _WHISPER_MODEL_CACHE[cache_key] = WhisperModel(
                    model_size, device="cuda", compute_type="int8_float16"
                )
                print(f"  [✓] Loaded Whisper '{model_size}' on CUDA (int8_float16)")
                return _WHISPER_MODEL_CACHE[cache_key]
            except Exception as gpu_err:
                print(f"  [!] Whisper CUDA unavailable for '{model_size}' ({gpu_err}), using CPU int8...")
        try:
            _WHISPER_MODEL_CACHE[cache_key] = WhisperModel(
                model_size, device="cpu", compute_type="int8"
            )
            print(f"  [✓] Loaded Whisper '{model_size}' on CPU (int8)")
        except Exception:
            _WHISPER_MODEL_CACHE[cache_key] = WhisperModel("base", device="cpu", compute_type="int8")
    return _WHISPER_MODEL_CACHE[cache_key]

def group_words_into_segments(words: list[dict], pause_gap: float = 0.45, max_words: int = 9) -> list[dict]:
    """Splits word timestamps into fixed-anchor speech segments so LLM edits can never drift."""
    if not words:
        return []
    segs, curr = [], [words[0]]
    for w in words[1:]:
        prev_raw = curr[-1].get("raw", "")
        gap = w["start"] - curr[-1]["end"]
        if gap > pause_gap or len(curr) >= max_words or prev_raw.endswith((".", "!", "?")):
            segs.append({
                "id": len(segs),
                "start": curr[0]["start"],
                "end": curr[-1]["end"],
                "text": " ".join(x.get("raw", x["word"]) for x in curr),
            })
            curr = [w]
        else:
            curr.append(w)
    segs.append({
        "id": len(segs),
        "start": curr[0]["start"],
        "end": curr[-1]["end"],
        "text": " ".join(x.get("raw", x["word"]) for x in curr),
    })
    return segs

def filter_segments_by_rms(segs: list[dict], audio_path: Path, min_rms_ratio: float = 0.28) -> list[dict]:
    """Layer 1 local gate: drops quiet background/in-game NPC segments below streamer close-mic loudness."""
    if not segs or not audio_path.exists():
        return segs
    try:
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return segs
        rms_vals = []
        for s in segs:
            chunk = samples[max(0, int(s["start"] * sr)):min(samples.size, int(s["end"] * sr))]
            s["_rms"] = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
            rms_vals.append(s["_rms"])
        peak = float(np.percentile(rms_vals, 90))
        if peak < 0.01:
            return segs
        return [s for s in segs if s["_rms"] >= peak * min_rms_ratio]
    except Exception:
        return segs

class SegmentFix(BaseModel):
    id: int
    text: str

class SegmentFixList(BaseModel):
    segments: list[SegmentFix]

def refine_segments_with_gemini_hinglish(
    segs: list[dict], audio_path: Path, api_key: str, content_type: str = "game"
) -> list[dict]:
    """
    Layer 2 Streamer-Only + Hinglish Polish (ZERO DRIFT):
    Gemini edits text strictly inside each fixed [start, end] segment and sets NPC segments to "".
    Words are rebuilt strictly within their segment's original time bounds.
    """
    if not segs:
        return []

    cleaned_map = {s["id"]: clean_to_latin(s["text"]) for s in segs}
    if api_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key, http_options={"timeout": 45000})
            audio_bytes = audio_path.read_bytes()
            compact = [
                {"id": s["id"], "t": f"{s['start']:.2f}-{s['end']:.2f}s", "rough": s["text"]}
                for s in segs
            ]
            prompt = f"""You are an elite Hinglish subtitle editor for Indian {content_type} Shorts & Reels.
Listen to the audio and review each fixed time-window segment below.

STRICT RULES:
1. Keep ONLY speech from the primary Indian creator/streamer (commentator).
2. If a segment is spoken ONLY by an in-game NPC, cutscene character, phone call, or background video, set "text": "".
3. For streamer segments, transcribe EXACTLY what the streamer says inside that exact time window in crisp Romanized Hinglish (Latin A-Z only, e.g. "Yeh ladki apni mom se chura ke lai", "Dono hi chor hain").
4. Keep English words the streamer actually speaks in English ("wait", "police", "problem", "house tour").
5. NEVER move words from one segment's time window into another segment.

Segments:
{json.dumps(compact, ensure_ascii=False)}

Return ONLY JSON matching the SegmentFixList schema.
"""
            res = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"), prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=SegmentFixList,
                    temperature=0.1,
                ),
            )
            parsed = SegmentFixList.model_validate_json(res.text)
            gemini_map = {item.id: clean_to_latin(item.text) for item in parsed.segments}
            non_empty = sum(1 for v in gemini_map.values() if v.strip())
            # Blank-Out Safety Net: if Gemini blanked out >85% of segments on 5+ segments, keep original
            if len(segs) >= 5 and (non_empty / len(segs)) < 0.15:
                print(f"  [!] Blank-out safety net: Gemini blanked {len(segs) - non_empty}/{len(segs)} segments. Falling back to Whisper transliteration.")
            else:
                cleaned_map = gemini_map
        except Exception as e:
            print(f"  [!] Gemini segment Hinglish refinement skipped: {e}")

    anchored_words = []
    for s in segs:
        text = cleaned_map.get(s["id"], "").strip()
        if not text:
            continue
        tokens = text.split()
        total_chars = max(1, sum(len(t) for t in tokens))
        dur = max(0.15, s["end"] - s["start"])
        cursor = s["start"]
        for tok in tokens:
            w_dur = dur * (len(tok) / total_chars)
            end_t = min(s["end"], cursor + w_dur)
            censored = censor_unsafe_terms(tok).upper().strip()
            if censored:
                anchored_words.append({
                    "word": censored,
                    "raw": tok,
                    "start": round(cursor, 3),
                    "end": round(max(cursor + 0.08, end_t), 3),
                })
            cursor = end_t
    return anchored_words

def normalize_word_tokens(words: list[dict]) -> list[dict]:
    """
    Cleans Whisper word tokens before chunking:
    1. Attaches detached symbols (%, ?, !, ., ,) and contractions ('S, N'T) to the previous word
       so '100' and '%' never split across two caption screens.
    2. Collapses accidental immediate word stutters ('SINGLE SINGLE' -> 'SINGLE').
    """
    merged = []
    for w in words:
        token = w["word"].strip()
        if not token:
            continue
        # Attach standalone symbols/contractions to the previous word
        if merged and token in {"%", "!", "?", ".", ",", "'S", "N'T", "'T", "'RE", "'VE", "'LL"}:
            merged[-1]["word"] += token
            merged[-1]["raw"] = (merged[-1].get("raw", "") + token).strip()
            merged[-1]["end"] = max(merged[-1]["end"], w["end"])
            continue
        # Collapse accidental immediate word stutters ("SINGLE SINGLE")
        if merged and merged[-1]["word"] == token and (w["start"] - merged[-1]["end"]) < 0.4:
            merged[-1]["end"] = max(merged[-1]["end"], w["end"])
            continue
        merged.append(dict(w))
    return merged

# -----------------------------------------------------------------------------
# 3. WORD-LEVEL WHISPER EXTRACTION WITH HINGLISH / ENGLISH TOGGLE
# -----------------------------------------------------------------------------
def extract_word_timestamps(
    audio_path: Path,
    model_size: Optional[str] = None,
    language_mode: str = "hinglish",
    api_key: str = "",
    content_type: str = "general"
) -> list[dict]:
    """Thread-safe CUDA Whisper extraction with correct model routing and zero-drift Hinglish refinement."""
    # Both Hinglish and native English run on ultra-fast CUDA large-v3-turbo
    effective_model = model_size or "large-v3-turbo"

    vad_params = {"min_silence_duration_ms": 300, "speech_pad_ms": 250}

    def _run_and_materialize(m: WhisperModel, use_vad: bool = True) -> list:
        transcribe_kwargs = {
            "word_timestamps": True,
            "vad_filter": use_vad,
            "beam_size": 5,
            "condition_on_previous_text": False,
        }
        if use_vad:
            transcribe_kwargs["vad_parameters"] = vad_params
            transcribe_kwargs["no_speech_threshold"] = 0.6
        else:
            transcribe_kwargs["no_speech_threshold"] = 0.85

        if language_mode == "hinglish":
            seg_gen, _ = m.transcribe(
                str(audio_path),
                task="transcribe",
                language="hi",
                initial_prompt="नमस्ते भाई, आज हम गेम खेल रहे हैं। देखो क्या हो रहा है यार।",
                **transcribe_kwargs
            )
        else:
            # Native English transcription (for English speech/commentary, no translation)
            seg_gen, _ = m.transcribe(
                str(audio_path),
                task="transcribe",
                language="en",
                **transcribe_kwargs
            )
        # Materialize lazy generator INSIDE try/except so CUDA errors trigger CPU fallback
        return list(seg_gen)

    def _extract_words_from_segments(
        segs: list,
        max_no_speech: float = 0.65,
        min_avg_logprob: float = -1.25,
        min_word_prob: float = 0.25
    ) -> list[dict]:
        collected = []
        for seg in segs:
            if seg.no_speech_prob > max_no_speech or seg.avg_logprob < min_avg_logprob:
                continue
            if seg.words:
                for w in seg.words:
                    if getattr(w, "probability", 1.0) < min_word_prob:
                        continue
                    cleaned = clean_to_latin(w.word.strip())
                    censored = censor_unsafe_terms(cleaned).upper().strip()
                    if censored:
                        start_s = max(0.0, float(w.start))
                        end_s = min(start_s + 1.5, max(start_s + 0.08, float(w.end)))
                        collected.append({"word": censored, "raw": cleaned, "start": start_s, "end": end_s})
        return collected

    try:
        with _WHISPER_LOCK:
            model = get_whisper_model(effective_model)
            try:
                segments = _run_and_materialize(model, use_vad=True)
            except Exception as trans_err:
                if "cublas" in str(trans_err).lower() or "cuda" in str(trans_err).lower() or "cudnn" in str(trans_err).lower():
                    print(f"  [!] Whisper CUDA runtime error ({trans_err}), falling back to CPU int8...")
                    cpu_model = get_whisper_model("small", force_cpu=True)
                    segments = _run_and_materialize(cpu_model, use_vad=True)
                else:
                    raise trans_err

            raw_words = _extract_words_from_segments(segments, max_no_speech=0.65, min_avg_logprob=-1.25, min_word_prob=0.25)

            # Fallback 1: Relax thresholds on existing segments if background music/synths lowered confidence
            if not raw_words and segments:
                raw_words = _extract_words_from_segments(segments, max_no_speech=0.85, min_avg_logprob=-1.8, min_word_prob=0.15)

            # Fallback 2: If Silero VAD completely suppressed singing/vocals, re-run without VAD filter
            if not raw_words:
                print("  [!] Whisper returned 0 words with VAD; re-running without VAD filter for music/singing track...")
                try:
                    novad_segments = _run_and_materialize(model, use_vad=False)
                except Exception as trans_err:
                    if "cublas" in str(trans_err).lower() or "cuda" in str(trans_err).lower() or "cudnn" in str(trans_err).lower():
                        cpu_model = get_whisper_model("small", force_cpu=True)
                        novad_segments = _run_and_materialize(cpu_model, use_vad=False)
                    else:
                        novad_segments = []
                raw_words = _extract_words_from_segments(novad_segments, max_no_speech=0.85, min_avg_logprob=-2.0, min_word_prob=0.15)

        if language_mode == "hinglish":
            segs = group_words_into_segments(raw_words, pause_gap=0.45)
            if content_type == "game":
                segs = filter_segments_by_rms(segs, audio_path, min_rms_ratio=0.28)
            words = refine_segments_with_gemini_hinglish(segs, audio_path, api_key=api_key, content_type=content_type)
        else:
            if content_type == "game" and raw_words:
                segs = group_words_into_segments(raw_words, pause_gap=0.45)
                kept_segs = filter_segments_by_rms(segs, audio_path, min_rms_ratio=0.28)
                # Keep original Whisper word timestamps that fall inside loud streamer segments
                words = [
                    w for w in raw_words
                    if any(s["start"] - 0.02 <= w["start"] <= s["end"] + 0.02 for s in kept_segs)
                ]
            else:
                words = raw_words

        return normalize_word_tokens(words)
    except Exception as e:
        print(f"  [!] Whisper transcription failed: {e}")
        return []

def _find_phrase_index(norm_words: list[str], phrases: list[tuple[str, ...]], start_idx: int = 0, end_idx: Optional[int] = None) -> tuple[int, int]:
    """Returns (match_start_idx, match_end_idx_exclusive) for the earliest matching phrase, or (-1, -1)."""
    limit = len(norm_words) if end_idx is None else min(len(norm_words), end_idx)
    best_start, best_end = -1, -1
    for phrase in phrases:
        plen = len(phrase)
        if plen == 0 or limit - start_idx < plen:
            continue
        for i in range(start_idx, limit - plen + 1):
            if tuple(norm_words[i:i + plen]) == phrase:
                if best_start == -1 or i < best_start:
                    best_start, best_end = i, i + plen
                break
    return best_start, best_end


def snap_speech_boundaries(
    words: list[dict], max_duration: float, content_type: str = "general"
) -> tuple[float, float]:
    """
    v3.1 Precision Boundary Snapper (supports fast 12-24s MythBusters & 18-38s Tips):
    1. Strips opening transition filler ("Next myth", "Now my next tip...", leftover fragments).
    2. Hard-cuts trailing YouTube subscribe plugs & next-item bleed on ALL content types.
    3. Snaps cleanly after MythBuster payoffs ("myth confirmed" / "myth busted").
    4. Never forces a fast 12-14s clip to pad back out to max_duration.
    """
    if not words:
        return 0.0, round(max_duration, 2)

    norm_words = [
        re.sub(r"[^a-z0-9]", "", w.get("raw", w.get("word", "")).lower())
        for w in words
    ]

    # ------------------------------------------------------------------
    # 1. HEAD TRIMMER: Strip dangling fragments & narrator intro filler
    # ------------------------------------------------------------------
    start_offset = 0.0

    # A) Short rapid-fire prefixes (e.g., "Next myth, can you..." -> start right on "can you...")
    # Includes "next mid" because Whisper occasionally hears "myth" as "mid" in fast speech.
    short_head_prefixes = [
        ("okay", "next", "myth"), ("alright", "next", "myth"),
        ("next", "myth"), ("next", "mid"), ("next", "up"),
        ("number", "one"), ("number", "two"), ("number", "three"),
    ]
    # B) Slow listicle preambles (e.g., "Now my next tip for GTA 6 is...")
    long_head_preambles = [
        ("now", "my", "next", "tip"), ("my", "next", "tip"),
        ("now", "my", "last", "tip"), ("our", "next", "tip"),
        ("this", "next", "tip"), ("another", "huge", "tip"),
        ("moving", "on", "to"), ("speaking", "of"),
    ]

    head_scan_end = next((i for i, w in enumerate(words) if w["start"] > 6.5), len(words))

    # First handle dangling sentence fragments in first 3.5s (e.g., "...big map. Now my next...")
    for i in range(min(6, len(words) - 1)):
        w = words[i]
        raw = w.get("raw", w.get("word", ""))
        next_w = words[i + 1]
        next_raw = next_w.get("raw", next_w.get("word", ""))
        gap = next_w["start"] - w["end"]
        is_cap_break = (
            i >= 1 and gap >= 0.25 and next_raw and next_raw[0].isupper()
            and next_raw not in {"I", "I'M", "I'VE", "I'LL", "I'D", "A"}
        )
        if (raw.endswith((".", "!", "?")) or is_cap_break) and w["end"] <= 3.5:
            cand_offset = max(w["end"] + 0.02, next_w["start"] - 0.04)
            if max_duration - cand_offset >= 22.0:
                start_offset = cand_offset
            break

    # Advance past short prefix ("Next myth...") if it appears near the new start
    scan_from = next((i for i, w in enumerate(words) if w["start"] >= start_offset - 0.05), 0)
    ms, me = _find_phrase_index(norm_words, short_head_prefixes, start_idx=scan_from, end_idx=head_scan_end)
    if ms != -1 and me < len(words) and words[ms]["start"] <= start_offset + 2.5:
        cand_offset = max(words[me - 1]["end"] + 0.02, words[me]["start"] - 0.04)
        if max_duration - cand_offset >= 22.0:
            start_offset = cand_offset
    else:
        # Advance past slow preamble ("Now my next tip for GTA 6 is...") up to "is"/"that"/pause
        ms, me = _find_phrase_index(norm_words, long_head_preambles, start_idx=scan_from, end_idx=head_scan_end)
        if ms != -1 and words[ms]["start"] <= start_offset + 2.5:
            jump_idx = me
            for j in range(me, min(len(words) - 1, me + 10)):
                if norm_words[j] in {"is", "that"} and j + 1 < len(words):
                    jump_idx = j + 1
                    break
                if words[j + 1]["start"] - words[j]["end"] >= 0.30:
                    jump_idx = j + 1
                    break
            if jump_idx < len(words):
                cand_offset = max(words[jump_idx - 1]["end"] + 0.02, words[jump_idx]["start"] - 0.04)
                if max_duration - cand_offset >= 22.0 and cand_offset <= 7.0:
                    start_offset = cand_offset

    if start_offset == 0.0:
        start_offset = min(2.5, max(0.0, words[0]["start"] - 0.04))

    # ------------------------------------------------------------------
    # 2. TAIL TRIMMER: Hard-cut subscribe plugs & next-item bleed (ALL genres)
    # ------------------------------------------------------------------
    effective_end = max_duration
    tail_scan_start = next((i for i, w in enumerate(words) if w["start"] >= start_offset + 19.5), len(words))

    tail_cut_phrases = [
        # YouTube subscribe / like / outro plugs
        ("make", "sure", "to", "subscribe"), ("make", "sure", "you", "subscribe"),
        ("dont", "forget", "to", "subscribe"), ("subscribe", "to", "the", "channel"),
        ("subscribe", "with", "notifications"), ("smash", "that", "like"),
        ("smash", "like"), ("hit", "the", "like"), ("check", "out", "this", "video"),
        ("watch", "this", "video"), ("leave", "your", "myths"),
        ("let", "me", "know", "in", "the", "comments"),
        # Next-tip / next-myth / next-mistake bleed
        ("now", "my", "next"), ("my", "next", "tip"), ("now", "my", "last", "tip"),
        ("our", "next", "tip"), ("this", "next", "tip"), ("another", "huge", "tip"),
        ("next", "myth"), ("next", "mid"), ("next", "up"), ("moving", "on", "to"),
        ("mistake", "number"), ("tip", "number"), ("speaking", "of"),
    ]

    ts, _ = _find_phrase_index(norm_words, tail_cut_phrases, start_idx=tail_scan_start)
    if ts != -1 and ts > 0:
        cut_t = min(max_duration, words[ts - 1]["end"] + 0.25)
        if cut_t - start_offset >= 20.0:
            effective_end = cut_t

    # Fast-paced MythBuster payoff lock: snap cleanly ~0.9s after "myth confirmed/busted"
    # if there is a trailing ramble or silence gap afterward.
    payoff_phrases = [("myth", "confirmed"), ("myth", "busted"), ("thats", "confirmed"), ("thats", "busted")]
    ps, pe = _find_phrase_index(norm_words, payoff_phrases, start_idx=tail_scan_start)
    if ps != -1 and pe <= len(words):
        payoff_end = min(effective_end, words[pe - 1]["end"] + 0.90)
        if payoff_end - start_offset >= 20.0 and (effective_end - payoff_end) >= 2.0:
            effective_end = payoff_end

    # For games/movies without detected bleed, preserve full visual action
    if content_type in ("game", "movie"):
        return round(start_offset, 2), round(effective_end, 2)

    # For podcasts/talks, trim trailing silence cleanly without re-padding fast clips
    last_word_end = words[-1]["end"]
    if (effective_end - last_word_end) <= 6.0:
        cand_end = min(effective_end, last_word_end + 0.35)
        if cand_end - start_offset >= 20.0:
            effective_end = cand_end

    return round(start_offset, 2), round(effective_end, 2)

# -----------------------------------------------------------------------------
# 4. SMOOTH, NON-JITTERY, NON-OVERLAPPING SUBTITLE SCRIPT GENERATION
# -----------------------------------------------------------------------------
def generate_ass_script(
    words: list[dict],
    ass_path: Path,
    hook_banner: str = "",
    highlight_color: str = "&H0000FFFF&", # Bright Yellow in BGR hex (&H0000FFFF&)
    font_name: str = "Impact",
    chunk_size: int = 3,
    subtitle_style: str = "karaoke" # "karaoke", "minimal", "none"
) -> Path:
    """
    Builds a professional, rock-solid .ass subtitle script:
    - Smooth Karaoke: Highlights the active word with vibrant Yellow on solid White text.
      CRITICAL FIX: Strictly non-overlapping timestamps prevent stacked/doubled subtitles.
      Eliminates font scaling (fscx/fscy) which caused line-width jitter/shaking!
    - Minimal: Smaller cinematic subtitle at the bottom.
    - None: Clean video without subtitles.
    """
    if subtitle_style == "minimal":
        caption_style = f"Style: PopCaption,Arial,48,&H00FFFFFF,{highlight_color},&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,3.5,1.5,2,40,40,160,1"
    else:
        # Fontsize 72, bold, thick outline, alignment 2 (Bottom Center), marginV 340 (Above Reels UI)
        caption_style = f"Style: PopCaption,Arial Black,72,&H00FFFFFF,{highlight_color},&H00000000,&H80000000,-1,0,0,0,100,100,1.5,0,1,5.0,2.0,2,50,50,340,1"

    ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{caption_style}
Style: TopHookPill,{font_name},52,&H00FFFFFF,&H0000FFFF,&H00000000,&HC0111115,-1,0,0,0,100,100,2,0,3,16,0,8,60,60,195,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [ass_header]

    # Persistent Top Hook Pill
    if hook_banner:
        clean_hook = re.sub(r'[\r\n\\]', ' ', hook_banner).replace("{", "").replace("}", "").upper().strip()
        lines.append(f"Dialogue: 0,0:00:00.00,0:01:30.00,TopHookPill,,0,0,0,,  {{\\c{highlight_color}}}● {{\\c&H00FFFFFF&}}{clean_hook}  ")

    if subtitle_style == "none" or not words:
        ass_path.write_text("\n".join(lines), encoding="utf-8")
        return ass_path

    # Smart phrase-aware chunk builder (kills cross-pause caption bleed)
    chunks = []
    curr_chunk = []
    for w in words:
        if curr_chunk:
            gap = w["start"] - curr_chunk[-1]["end"]
            prev_raw = curr_chunk[-1].get("raw", curr_chunk[-1]["word"])
            projected_chars = sum(len(x["word"]) for x in curr_chunk) + len(w["word"]) + len(curr_chunk)
            if gap > 0.55 or len(curr_chunk) >= chunk_size or projected_chars > 22 or prev_raw.endswith((".", "!", "?")):
                chunks.append(curr_chunk)
                curr_chunk = []
        curr_chunk.append(w)
    if curr_chunk:
        chunks.append(curr_chunk)

    for c_idx, chunk in enumerate(chunks):
        next_chunk_start = chunks[c_idx + 1][0]["start"] if (c_idx + 1) < len(chunks) else None

        for active_idx, active_word in enumerate(chunk):
            start_sec = float(active_word["start"])

            if active_idx + 1 < len(chunk):
                # Hard-cap end at the exact start of the next word in the chunk
                end_sec = float(chunk[active_idx + 1]["start"])
            else:
                end_sec = float(active_word["end"])
                if next_chunk_start is not None:
                    end_sec = min(end_sec, float(next_chunk_start))

            # Cap stuck trailing display & skip zero/negative duration overlaps
            end_sec = min(end_sec, start_sec + 1.5)
            if end_sec <= start_sec + 0.02:
                continue

            start_t = format_ass_time(start_sec)
            end_t = format_ass_time(end_sec)

            formatted_words = []
            for idx, w in enumerate(chunk):
                raw_w = re.sub(r'[\r\n\\]', '', w["word"]).replace("{", "").replace("}", "")
                if idx == active_idx and subtitle_style in ("karaoke", "minimal"):
                    formatted_words.append(f"{{\\c{highlight_color}}}{raw_w}{{\\c&H00FFFFFF&}}")
                else:
                    formatted_words.append(raw_w)

            lines.append(f"Dialogue: 1,{start_t},{end_t},PopCaption,,0,0,0,,{' '.join(formatted_words)}")

    ass_path.write_text("\n".join(lines), encoding="utf-8")
    return ass_path
