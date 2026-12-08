"""Section-aware Markdown chunker for the employee handbook."""
from __future__ import annotations

import re
from dataclasses import dataclass

CHAPTER_RE = re.compile(r"^##\s+(?:(\d+)\.\s+)?(.+?)\s*$")
SECTION_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+?)\s*$")
ABBREV_RE = re.compile(r"^-\s+([A-Z&]+):\s+(.+?)(?:\s*\([^)]+\))?\.?\s*$")


@dataclass(frozen=True)
class SectionChunk:
    """One numbered handbook section along with its parent chapter metadata."""

    section_id: str
    title: str
    chapter_id: str
    chapter_title: str
    chapter_intro: str
    body: str
    is_superseded: bool = False

    @property
    def full_section_name(self) -> str:
        return f"{self.section_id} {self.title}"

    @property
    def search_text(self) -> str:
        parts = [self.chapter_title, self.title, self.body]
        if self.chapter_intro:
            parts.append(self.chapter_intro)
        return "\n".join(parts)

    def format_for_prompt(self) -> str:
        header = f"[Section {self.full_section_name} | Chapter: {self.chapter_title}]"
        if self.chapter_intro and "|" in self.chapter_intro:
            return f"{header}\nChapter summary:\n{self.chapter_intro}\n\n{self.body}"
        return f"{header}\n{self.body}"


def parse_handbook(markdown_text: str) -> tuple[list[SectionChunk], dict[str, str]]:
    """Parse handbook Markdown into SectionChunk items and Appendix B abbreviations.

    Skips the table of contents (`## Contents`) and flags Appendix A sections as superseded.
    """
    chunks: list[SectionChunk] = []
    abbreviations: dict[str, str] = {}

    chapter_id = ""
    chapter_title = ""
    chapter_intro_lines: list[str] = []
    in_contents = False
    in_section = False

    cur_sec_id = ""
    cur_sec_title = ""
    cur_sec_lines: list[str] = []

    def flush_section() -> None:
        if not cur_sec_id:
            return
        body = "\n".join(cur_sec_lines).strip()
        intro = "\n".join(chapter_intro_lines).strip()
        is_superseded = cur_sec_id.startswith("A.") or "appendix a" in chapter_title.lower()
        chunks.append(
            SectionChunk(
                section_id=cur_sec_id,
                title=cur_sec_title,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                chapter_intro=intro,
                body=body,
                is_superseded=is_superseded,
            )
        )
        if cur_sec_id == "B.1":
            for raw_line in cur_sec_lines:
                m = ABBREV_RE.match(raw_line.strip())
                if m:
                    abbreviations[m.group(1).lower()] = m.group(2).strip().lower()

    for line in markdown_text.splitlines():
        if line.startswith("# ") and not line.startswith("## "):
            continue

        ch_match = CHAPTER_RE.match(line)
        if ch_match:
            flush_section()
            cur_sec_id = ""
            cur_sec_title = ""
            cur_sec_lines = []
            in_section = False

            raw_num, raw_title = ch_match.group(1), ch_match.group(2).strip()
            if raw_title.lower() == "contents":
                in_contents = True
                chapter_id = ""
                chapter_title = ""
                chapter_intro_lines = []
            else:
                in_contents = False
                chapter_id = raw_num or ("A" if "appendix a" in raw_title.lower() else "B")
                chapter_title = raw_title
                chapter_intro_lines = []
            continue

        if in_contents:
            continue

        sec_match = SECTION_RE.match(line)
        if sec_match:
            flush_section()
            cur_sec_id = sec_match.group(1).strip()
            cur_sec_title = sec_match.group(2).strip()
            cur_sec_lines = []
            in_section = True
            continue

        if in_section:
            cur_sec_lines.append(line)
        elif chapter_title:
            chapter_intro_lines.append(line)

    flush_section()
    return chunks, abbreviations

