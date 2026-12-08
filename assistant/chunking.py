"""Utilities for splitting the HR handbook into searchable chunks.

The primary strategy is section-based chunking: each Markdown level-3
heading (for example, '4.2 Earned leave') starts one chunk. The heading and
all content beneath it stay together until the next section or chapter.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class HandbookChunk:
    """A piece of handbook text with the metadata needed for retrieval."""

    text: str
    section: str
    title: str
    status: str = "current"


def section_chunks(handbook: str) -> list[HandbookChunk]:
    """Split Markdown into numbered sections while preserving tables/paragraphs.

    Appendix A is explicitly marked superseded in the source handbook. Its
    chunks are retained for audit/context, but retrieval must filter them out.
    """
    chunks: list[HandbookChunk] = []
    current_heading: str | None = None
    current_body: list[str] = []
    appendix_a = False

    def save_current() -> None:
        if not current_heading:
            return
        match = re.match(r"([A-Z]?\.?\d+(?:\.\d+)?)\s+(.+)", current_heading)
        if not match:
            return
        section_number, title = match.group(1), match.group(2).strip()
        text = "\n".join([f"### {current_heading}", *current_body]).strip()
        status = "superseded" if appendix_a or "superseded" in title.lower() else "current"
        chunks.append(HandbookChunk(text=text, section=section_number, title=title, status=status))

    for line in handbook.splitlines():
        chapter_match = re.match(r"^##\s+(.+?)\s*$", line)
        if chapter_match:
            save_current()
            current_heading = None
            current_body = []
            chapter_title = chapter_match.group(1).strip().lower()
            appendix_a = chapter_title.startswith("appendix a:") or chapter_title.startswith("appendix a ")
            continue

        section_match = re.match(r"^###\s+(.+?)\s*$", line)
        if section_match:
            save_current()
            current_heading = section_match.group(1).strip()
            current_body = []
        elif current_heading is not None:
            current_body.append(line)

    save_current()
    return chunks


def fixed_size_chunks(handbook: str, words_per_chunk: int = 180, overlap: int = 30) -> list[str]:
    """Alternative strategy for the chunking experiment: fixed words + overlap."""
    if words_per_chunk <= 0:
        raise ValueError("words_per_chunk must be positive")
    if overlap < 0 or overlap >= words_per_chunk:
        raise ValueError("overlap must be between 0 and words_per_chunk - 1")

    words = handbook.split()
    chunks: list[str] = []
    step = words_per_chunk - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + words_per_chunk])
        if chunk:
            chunks.append(chunk)
    return chunks


def paragraph_chunks(handbook: str) -> list[str]:
    """Alternative strategy for the chunking experiment: one chunk per paragraph."""
    return [part.strip() for part in re.split(r"\n\s*\n", handbook) if part.strip()]
