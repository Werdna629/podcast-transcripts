#!/usr/bin/env python3
"""CLI tool to fetch podcast transcripts from various sources."""

import argparse
import os
import re
import sys
import tempfile
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
}

WHISPER_MODEL_NAME = "medium"
_whisper_model = None


class TranscriptError(Exception):
    """Raised when transcript extraction fails."""


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def sanitize_slug(slug: str) -> str:
    """Sanitize a slug for use as a filename."""
    slug = re.sub(r"[^\w\-]", "_", slug)
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug[:80] or "transcript"


def extract_slug(url: str) -> str:
    """Extract a human-readable slug or ID from a URL."""
    parsed = urlparse(url)
    netloc = parsed.netloc.lower()

    # YouTube: use video ID
    if "youtu.be" in netloc:
        return sanitize_slug(parsed.path.strip("/"))
    if "youtube.com" in netloc:
        video_id = parse_qs(parsed.query).get("v", [None])[0]
        if video_id:
            return sanitize_slug(video_id)

    # General: last non-empty path segment
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if parts:
        slug = parts[-1]
        slug = re.sub(r"\.\w+$", "", slug)  # strip file extensions
        return sanitize_slug(slug)

    return sanitize_slug(parsed.netloc.replace(".", "_"))


def ensure_transcript_param(url: str) -> str:
    """Ensure showTranscript=true is present in the URL query string."""
    parsed = urlparse(url)
    params = parse_qs(parsed.query, keep_blank_values=True)
    params["showTranscript"] = ["true"]
    new_query = urlencode(params, doseq=True)
    return urlunparse(parsed._replace(query=new_query))


def load_whisper_model():
    """Lazy-load the Whisper model (singleton)."""
    global _whisper_model
    if _whisper_model is None:
        import whisper  # noqa: delayed import

        print(f"Loading Whisper {WHISPER_MODEL_NAME} model...", file=sys.stderr)
        _whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
    return _whisper_model


def transcribe_audio_from_url(url: str, slug: str) -> str:
    """Download audio with yt-dlp and transcribe with Whisper."""
    import yt_dlp  # noqa: delayed import

    tmp_dir = tempfile.gettempdir()
    outtmpl = os.path.join(tmp_dir, f"{slug}.%(ext)s")
    final_audio = os.path.join(tmp_dir, f"{slug}.mp3")

    ydl_opts = {
        "format": "bestaudio/best",
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "outtmpl": outtmpl,
        "quiet": True,
    }

    try:
        print("Downloading audio...", file=sys.stderr)
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.extract_info(url, download=True)

        if not os.path.exists(final_audio):
            # yt-dlp may produce a slightly different filename; glob for it
            import glob

            candidates = glob.glob(os.path.join(tmp_dir, f"{slug}.*"))
            audio_files = [f for f in candidates if not f.endswith(".part")]
            if audio_files:
                final_audio = audio_files[0]
            else:
                raise TranscriptError("Audio download succeeded but output file not found.")

        print("Transcribing audio...", file=sys.stderr)
        model = load_whisper_model()
        result = model.transcribe(final_audio)
        return result["text"].strip()

    except Exception as e:
        if isinstance(e, TranscriptError):
            raise
        raise TranscriptError(f"Audio transcription failed: {e}") from e
    finally:
        # Clean up any audio files for this slug in the temp dir
        import glob

        for f in glob.glob(os.path.join(tmp_dir, f"{slug}.*")):
            try:
                os.remove(f)
            except OSError:
                pass


def scrape_text_from_element(element) -> str:
    """Extract clean text from a BeautifulSoup element."""
    # Remove noise tags
    for tag in element.find_all(["style", "script", "button", "svg", "nav"]):
        tag.decompose()

    paragraphs = element.find_all("p")
    if paragraphs:
        texts = [p.get_text(separator=" ", strip=True) for p in paragraphs]
        return "\n\n".join(t for t in texts if t)

    return element.get_text(separator="\n", strip=True)


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


def handle_substack(url: str) -> str:
    """Fetch transcript from a Substack (Lenny's Newsletter) podcast page."""
    url = ensure_transcript_param(url)

    try:
        resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise TranscriptError(f"Failed to fetch Substack page: {e}") from e

    soup = BeautifulSoup(resp.text, "html.parser")

    # Find the content container
    content = soup.select_one("div.available-content")
    if content is None:
        content = soup.find("article")
    if content is None:
        raise TranscriptError(
            "Could not find transcript content on page. "
            "The page may be paywalled or the HTML structure may have changed."
        )

    transcript = scrape_text_from_element(content)
    if not transcript or len(transcript.strip()) < 100:
        raise TranscriptError("Transcript content appears empty or too short.")

    return transcript


def handle_youtube(url: str) -> str:
    """Download YouTube audio and transcribe with Whisper."""
    slug = extract_slug(url)
    return transcribe_audio_from_url(url, slug)


def handle_generic(url: str) -> str:
    """Try scraping for a transcript, then fall back to yt-dlp + Whisper."""
    # Phase 1: attempt scrape
    try:
        resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=30)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Look for elements with "transcript" in id or class
        def has_transcript_attr(tag):
            for attr in ("id", "class"):
                val = tag.get(attr, "")
                if isinstance(val, list):
                    val = " ".join(val)
                if "transcript" in val.lower():
                    return True
            return False

        transcript_el = soup.find(has_transcript_attr)
        if transcript_el:
            text = scrape_text_from_element(transcript_el)
            if len(text.strip()) > 200:
                return text

        # Try <article> tag
        article = soup.find("article")
        if article:
            text = scrape_text_from_element(article)
            if len(text.strip()) > 200:
                return text

    except requests.RequestException:
        pass  # Fall through to Phase 2

    # Phase 2: yt-dlp + Whisper fallback
    print(
        "No transcript found in page HTML. "
        "Attempting audio download and transcription...",
        file=sys.stderr,
    )
    slug = extract_slug(url)
    return transcribe_audio_from_url(url, slug)


# ---------------------------------------------------------------------------
# Handler registry
# ---------------------------------------------------------------------------

HANDLERS = [
    (re.compile(r"(^|\.)lennysnewsletter\.com$"), handle_substack),
    (re.compile(r"(^|\.)(youtube\.com|youtu\.be)$"), handle_youtube),
]
DEFAULT_HANDLER = handle_generic


def get_handler(url: str):
    """Return the appropriate handler function for the given URL."""
    domain = urlparse(url).netloc.lower()
    # Strip port if present
    domain = domain.split(":")[0]
    for pattern, handler in HANDLERS:
        if pattern.search(domain):
            return handler
    return DEFAULT_HANDLER


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Download and transcribe podcast episodes to plain text.",
    )
    parser.add_argument("url", help="URL of the podcast episode or video")
    parser.add_argument(
        "-o",
        "--output",
        help="Output file path (default: auto-generated from URL slug)",
        default=None,
    )
    parser.add_argument(
        "--whisper-model",
        help="Whisper model size (default: medium)",
        default="medium",
        choices=["tiny", "base", "small", "medium", "large"],
    )
    args = parser.parse_args()

    global WHISPER_MODEL_NAME
    WHISPER_MODEL_NAME = args.whisper_model

    try:
        handler = get_handler(args.url)
        transcript = handler(args.url)
    except TranscriptError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)

    slug = extract_slug(args.url)
    output_path = args.output or f"{slug}.txt"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    print(output_path)


if __name__ == "__main__":
    main()
