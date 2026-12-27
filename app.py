import re
import json
from typing import Optional, List, Dict, Any

import streamlit as st
import requests
from openai import OpenAI

YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
OPENAI_MODEL = "glm5.3-flash"
SARVAM_BASE_URL = "https://api.sarvam.ai/v2"

TONE_OPTIONS = ["Clickbait", "Professional", "Educational", "Storytelling"]
MAX_FREE_VIDEOS = 3

if "video_count" not in st.session_state:
    st.session_state.video_count = 0


def extract_video_id(url: str) -> Optional[str]:
    patterns = [
        r"(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/|youtube\.com/v/|youtube\.com/shorts/)([a-zA-Z0-9_-]{11})",
        r"^([a-zA-Z0-9_-]{11})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, url.strip())
        if match:
            return match.group(1)
    return None


def fetch_youtube_video_details(video_id: str, api_key: str) -> Dict[str, Any]:
    params = {"part": "snippet,statistics,contentDetails", "id": video_id, "key": api_key}
    resp = requests.get(f"{YOUTUBE_API_BASE}/videos", params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if not data.get("items"):
        raise ValueError(f"Video not found: {video_id}")
    item = data["items"][0]
    snippet = item["snippet"]
    stats = item.get("statistics", {})
    return {
        "video_id": video_id,
        "title": snippet.get("title", ""),
        "description": snippet.get("description", ""),
        "channel_title": snippet.get("channelTitle", ""),
        "tags": snippet.get("tags", []),
        "published_at": snippet.get("publishedAt", ""),
        "view_count": stats.get("viewCount", "0"),
        "like_count": stats.get("likeCount", "0"),
        "comment_count": stats.get("commentCount", "0"),
    }


def fetch_transcript(video_id: str) -> Optional[str]:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        transcript = None
        for t in transcript_list:
            if t.language_code == "en" and not t.is_generated:
                transcript = t
                break
        if transcript is None:
            for t in transcript_list:
                if t.language_code == "en":
                    transcript = t
                    break
        if transcript is None:
            transcript = next(iter(transcript_list), None)
        if transcript is None:
            return None
        entries = transcript.fetch()
        return " ".join(entry["text"] for entry in entries)[:12000]
    except Exception:
        return None


def search_similar_videos(query: str, api_key: str, max_results: int = 8) -> List[Dict[str, Any]]:
    params = {"part": "snippet", "q": query, "type": "video", "order": "viewCount", "maxResults": max_results, "key": api_key}
    resp = requests.get(f"{YOUTUBE_API_BASE}/search", params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    video_ids = [item["id"]["videoId"] for item in data.get("items", []) if "videoId" in item.get("id", {})]
    if not video_ids:
        return []
    stats_params = {"part": "statistics,snippet", "id": ",".join(video_ids), "key": api_key}
    stats_resp = requests.get(f"{YOUTUBE_API_BASE}/videos", params=stats_params, timeout=15)
    stats_resp.raise_for_status()
    stats_data = stats_resp.json()
    results = []
    for item in stats_data.get("items", []):
        stats = item.get("statistics", {})
        snippet = item.get("snippet", {})
        results.append({
            "video_id": item["id"],
            "title": snippet.get("title", ""),
            "channel": snippet.get("channelTitle", ""),
            "views": int(stats.get("viewCount", 0)),
            "likes": int(stats.get("likeCount", 0)),
        })
    results.sort(key=lambda x: x["views"], reverse=True)
    return results[:max_results]


def build_ai_prompt(video_details, transcript, similar_videos, tone):
    title = video_details["title"]
    description = video_details["description"][:2000] if video_details["description"] else "(no description)"
    channel = video_details["channel_title"]
    views = video_details["view_count"]
    transcript_section = f"VIDEO TRANSCRIPT (excerpt):\n{transcript[:6000]}" if transcript else "VIDEO TRANSCRIPT: Not available."
    if similar_videos:
        lines = [f'- "{v["title"]}" by {v["channel"]} ({v["views"]:,} views)' for v in similar_videos[:6]]
        competitors_section = "TOP PERFORMING SIMILAR VIDEOS:\n" + "\n".join(lines)
    else:
        competitors_section = "No competitor data available."
    prompt = f"""You are an elite YouTube growth strategist and SEO copywriter.

=== VIDEO BEING ANALYZED ===
Title: {title}
Channel: {channel}
Current Views: {views}
Description (excerpt): {description}

{transcript_section}

{competitors_section}

=== TONE REQUESTED: {tone} ===

=== OUTPUT REQUIRED (valid JSON only) ===
{{
  "titles": ["Title 1", "Title 2", "Title 3", "Title 4", "Title 5", "Title 6", "Title 7"],
  "description": "Complete YouTube description with timestamps, hashtags, link placeholders, CTA. 200-400 words.",
  "tags": ["tag1", "tag2", "... up to 20 tags, no # symbol"],
  "analysis": "3-5 sentences explaining WHY these titles and description will outperform the original."
}}

CRITICAL RULES:
- Titles MUST be under 70 characters.
- Titles must NOT be misleading.
- Tags must be actual search terms.
- Description must include timestamps.
- Output ONLY valid JSON. No markdown, no extra text.
"""
    return prompt


def call_openai(prompt: str, api_key: str) -> Dict[str, Any]:
    client = OpenAI(api_key=api_key, base_url=SARVAM_BASE_URL)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You are a YouTube SEO expert. You always respond with valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.8,
        max_tokens=2500,
    )
    content = (response.choices[0].message.content or "").strip()
    if not content:
        raise ValueError("AI returned empty response")
    content = re.sub(r"^```json\s*", "", content)
    content = re.sub(r"^```\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}\n{content[:500]}")


st.set_page_config(page_title="ViralTube Optimizer", page_icon="🚀", layout="wide")

youtube_api_key = st.secrets.get("YOUTUBE_API_KEY", "")
openai_api_key = st.secrets.get("SARVAM_API_KEY", "")

with st.sidebar:
    st.header("🔑 API Keys")
    if youtube_api_key and openai_api_key:
        st.success("✅ Keys configured securely")
    else:
        st.error("❌ Admin: Add keys in Streamlit Secrets")
    st.caption("No need to enter keys — just paste a link and analyze!")
    st.divider()
    st.metric("Videos analyzed this session", f"{st.session_state.video_count} / {MAX_FREE_VIDEOS}")

st.title("🚀 ViralTube Optimizer")
st.markdown("Paste a YouTube link. Get viral titles, an optimized description, tags, and a strategic analysis.")

col1, col2 = st.columns([3, 1])
with col1:
    video_url = st.text_input("YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...", label_visibility="collapsed")
with col2:
    tone = st.selectbox("Tone", TONE_OPTIONS, label_visibility="collapsed")

analyze_clicked = st.button("🔍 Analyze & Generate", type="primary", use_container_width=True)

if analyze_clicked:
    if st.session_state.video_count >= MAX_FREE_VIDEOS:
        st.error(f"❌ Daily limit reached ({MAX_FREE_VIDEOS} videos).")
        st.stop()
    if not youtube_api_key:
        st.error("❌ YouTube API key missing in Streamlit Secrets.")
        st.stop()
    if not openai_api_key:
        st.error("❌ Sarvam API key missing in Streamlit Secrets.")
        st.stop()
    if not video_url.strip():
        st.error("❌ Please enter a YouTube URL.")
        st.stop()
    video_id = extract_video_id(video_url)
    if not video_id:
        st.error("❌ Could not extract valid video ID.")
        st.stop()

    with st.status("Fetching video details...", expanded=True) as status:
        try:
            video_details = fetch_youtube_video_details(video_id, youtube_api_key)
            st.write(f"✅ Found: **{video_details['title']}** by {video_details['channel_title']}")
        except Exception as e:
            status.update(label="Failed to fetch video", state="error")
            st.error(f"❌ YouTube API error: {e}")
            st.stop()
        st.write("📝 Fetching transcript...")
        transcript = fetch_transcript(video_id)
        st.write(f"✅ Transcript available ({len(transcript):,} chars)" if transcript else "⚠️ No transcript available")
        st.write("🔎 Searching similar videos...")
        try:
            similar_videos = search_similar_videos(video_details["title"], youtube_api_key)
            st.write(f"✅ Found {len(similar_videos)} competitors" if similar_videos else "⚠️ No competitors found")
        except Exception as e:
            similar_videos = []
            st.write(f"⚠️ Competitor search failed: {e}")
        status.update(label="Video data collected", state="complete")

    with st.status("Generating viral content with AI...", expanded=True) as status:
        try:
            prompt = build_ai_prompt(video_details, transcript, similar_videos, tone)
            st.write("🧠 Analyzing content and crafting titles...")
            result = call_openai(prompt, openai_api_key)
            st.write("✅ Generation complete")
            status.update(label="Generation complete", state="complete")
        except Exception as e:
            status.update(label="AI generation failed", state="error")
            st.error(f"❌ AI error: {e}")
            st.stop()

    st.session_state.video_count += 1
    st.success("✅ Analysis complete!")

    with st.expander("📌 Viral Titles", expanded=True):
        for i, title in enumerate(result.get("titles", []), 1):
            col_a, col_b = st.columns([5, 1])
            with col_a:
                st.markdown(f"**{i}.** {title}")
            with col_b:
                st.code(title, language=None)

    with st.expander("📝 Optimized Description", expanded=True):
        st.code(result.get("description", ""), language=None)

    with st.expander("🏷️ Tags", expanded=True):
        tags = result.get("tags", [])
        st.code(", ".join(tags), language=None)
        st.caption(f"📊 {len(tags)} tags generated.")

    with st.expander("📊 Why This Will Perform Better", expanded=True):
        st.markdown(result.get("analysis", ""))

    if similar_videos:
        with st.expander("🔎 Competitor Videos", expanded=False):
            for v in similar_videos:
                st.markdown(f"- **{v['title']}** — {v['channel']} ({v['views']:,} views)")

st.divider()
st.caption("ViralTube Optimizer • Review AI-generated metadata before publishing.")
