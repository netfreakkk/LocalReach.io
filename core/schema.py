from pydantic import BaseModel, Field

class ViralClipSpec(BaseModel):
    clip_number: int = Field(description="Sequential clip number starting from 1")
    start_seconds: float = Field(description="Precise start timestamp in seconds (e.g. 142.5)")
    end_seconds: float = Field(description="Precise end timestamp in seconds (strictly 22-45s complete setup-to-payoff story; never under 22s and never bleed into the next topic)")
    on_screen_hook: str = Field(description="4-6 words punchy top banner text in ALL CAPS, no emojis")
    viral_score: int = Field(description="Predicted retention and virality score from 1 to 100")
    hook_score: int = Field(default=85, description="3-second hook strength and swipe-stop probability (1-100)")
    pacing_score: int = Field(default=85, description="Narrative pacing, cadence and 22-42s completion likelihood (1-100)")
    shareability_score: int = Field(default=85, description="Sends-per-reach and DM shareability factor (1-100)")
    satisfaction_score: int = Field(default=85, description="Audience satisfaction and replay/loop rate without clickbait mismatch (1-100)")
    hook_rationale: str = Field(description="Brief 1-sentence breakdown of why this visual/verbal moment hooks viewers")
    yt_shorts_title: str = Field(description="High-CTR curiosity-gap title under 60 chars including #Shorts")
    ig_caption_hook: str = Field(description="First 2 lines of Instagram caption designed to stop scrolling and prompt saves")
    ig_seo_keyword_paragraph: str = Field(
        description="3-sentence semantic SEO paragraph loaded with high-search-volume keywords "
        "that Instagram/Meta AI and TikTok search algorithms index for Explore recommendations"
    )
    niche_hashtags: list[str] = Field(description="Exactly 5 hyper-specific topic classification hashtags (2026 Instagram 5-tag max)")
    algo_hijack_hashtags: list[str] = Field(
        default_factory=list,
        description="Optional legacy field; leave empty [] to comply with 2026 5-hashtag cap"
    )
    yt_studio_tags: list[str] = Field(
        description="15 high-volume YouTube search phrases (comma-separated ready) for Shorts shelf ranking"
    )

class VideoAnalysisResult(BaseModel):
    video_summary: str = Field(description="Concise 2-3 sentence overview of the video's core premise")
    dominant_theme: str = Field(description="Primary content genre (e.g. Business, Tech, Self-Improvement, Gaming, Story)")
    clips: list[ViralClipSpec] = Field(description="List of viral clip candidates matching the requested target count, ordered from highest to lowest viral_score")


class WindowCandidate(BaseModel):
    local_start_seconds: float = Field(description="Start time RELATIVE to this video window (0.0 to window duration)")
    local_end_seconds: float = Field(description="End time RELATIVE to this video window (strictly 22 to 45 seconds, covering full setup + reveal/payoff)")
    hook_draft: str = Field(description="3-6 word ALL CAPS punchy hook describing what literally happens here")
    summary: str = Field(description="1-2 sentence factual summary of the setup, reveal, or payoff in this moment")
    topic_tag: str = Field(description="Short 2-3 word topic label to detect duplicates (e.g. 'Secret #4 Boat', 'Prison Dialogue')")
    raw_virality_score: int = Field(ge=1, le=100, description="Standalone Shorts/Reels retention potential (1-100)")
    is_ad_or_intro: bool = Field(description="True if this is a sponsor read, channel intro, merch plug, recap, or outro")
    has_active_creator: bool = Field(description="True if the primary narrator/creator actively speaks for >=50% of the clip")


class WindowMapResult(BaseModel):
    window_summary: str = Field(description="1-sentence summary of what occurs in this time window")
    candidates: list[WindowCandidate] = Field(description="All distinct self-contained viral moments found in this window (3 to 8 items)")


class RerankDecision(BaseModel):
    candidate_id: int = Field(description="Exact integer id from the input candidate list")
    final_viral_score: int = Field(ge=1, le=100)
    hook_score: int = Field(default=85, ge=1, le=100)
    pacing_score: int = Field(default=85, ge=1, le=100)
    shareability_score: int = Field(default=85, ge=1, le=100)
    satisfaction_score: int = Field(default=85, ge=1, le=100)
    on_screen_hook: str = Field(description="3-6 word punchy ALL CAPS top banner (no emojis, never ends in dangling stopword)")
    hook_rationale: str = Field(description="1-sentence explanation of why this moment hooks viewers")
    yt_shorts_title: str = Field(description="High-CTR title under 60 chars including #Shorts")
    ig_caption_hook: str = Field(description="First 2 lines of Instagram caption designed to stop scrolling and prompt saves/DM shares")
    ig_seo_keyword_paragraph: str = Field(description="3-sentence semantic SEO paragraph for Meta AI / TikTok search indexing")
    niche_hashtags: list[str] = Field(description="Exactly 5 hyper-specific topic hashtags (NO generic filler like #viralreels)")
    yt_studio_tags: list[str] = Field(description="12-15 high-volume YouTube search phrases")


class GlobalReduceResult(BaseModel):
    video_summary: str = Field(description="Concise 2-3 sentence overview of the full video")
    dominant_theme: str = Field(description="Primary genre label (e.g. Gaming, Cinema, Podcast, Tech, Story)")
    selected_clips: list[RerankDecision] = Field(description="Top K non-duplicate clips ranked highest to lowest final_viral_score")


class BatchedMetadataResult(BaseModel):
    items: list[RerankDecision] = Field(description="List of finalized clips with full SEO and algorithm metadata")
