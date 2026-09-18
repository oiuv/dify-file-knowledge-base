"""Lossless, bounded fallback splitting for oversized documents only."""

import re
from bisect import bisect_right


def _boundaries(text):
    headings, paragraphs, lines = [], [], []
    position = 0
    fence = None
    for line in text.splitlines(keepends=True):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line.rstrip("\n"))
        if fence:
            if (
                marker
                and marker[1][0] == fence[0]
                and len(marker[1]) >= fence[1]
                and not marker[2].strip()
            ):
                fence = None
                paragraphs.append(position + len(line))
        elif marker:
            paragraphs.append(position)
            fence = (marker[1][0], len(marker[1]))
        elif re.match(r"^ {0,3}#{1,6}\s+", line):
            headings.append(position)
        elif not line.strip():
            paragraphs.append(position + len(line))
        position += len(line)
        lines.append(position)
    return headings, paragraphs, lines


def split_oversized_text(text, max_chars, max_bytes):
    """Preserve every character; prefer headings, paragraphs, then line boundaries.

    UTF-8-safe hard cuts are used only when no structural boundary fits. Fenced
    code stays together when possible; oversized code blocks may span records.
    """
    if max_chars < 1 or max_bytes < 1:
        raise ValueError(
            "Title and metadata leave no room for document content; shorten metadata or raise document limits"
        )
    boundaries = _boundaries(text)
    chunks = []
    start = 0
    while start < len(text):
        prefix = text[start : start + max_chars]
        raw = prefix.encode("utf-8")
        if len(raw) > max_bytes:
            prefix = raw[:max_bytes].decode("utf-8", errors="ignore")
        end = start + len(prefix)
        if end == start:
            raise ValueError(
                "MAX_DOCUMENT_BYTES is too small for one UTF-8 character after metadata"
            )
        if end < len(text):
            for candidates in boundaries:
                index = bisect_right(candidates, end) - 1
                if index >= 0 and candidates[index] > start:
                    end = candidates[index]
                    break
        chunks.append(text[start:end])
        start = end
    return chunks
