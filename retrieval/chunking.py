"""Part 4.1: split policy markdown into chunks with stable ids.

Each `## heading` section becomes one chunk with the id `<file>#<heading-slug>`, e.g.
`cancellation.md#under-24-hours-before-departure`. The guide numbers paragraphs instead
(`#0`, `#1`, ...), but those ids shift whenever a paragraph is added. Heading slugs stay put,
so the hand-labelled `relevant_policy_chunks` in eval/tasks.json stay valid.

The text before the first `##` (the document's intro) becomes the `#overview` chunk.
"""
from __future__ import annotations

import re
from pathlib import Path

import config


def slugify(heading: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
    return slug or "section"


def chunk_document(text: str, doc_name: str) -> list[dict]:
    """Split one markdown document into heading-level chunks."""
    lines = text.replace("\r\n", "\n").split("\n")
    title = doc_name
    sections: list[tuple[str, list[str]]] = [("overview", [])]
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    chunks, seen = [], set()
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        slug = slugify(heading)
        chunk_id = f"{doc_name}#{slug}"
        n = 2
        while chunk_id in seen:  # two identical headings in one doc: keep both ids unique
            chunk_id = f"{doc_name}#{slug}-{n}"
            n += 1
        seen.add(chunk_id)
        text_ = body if heading == "overview" else f"{heading}\n{body}"
        chunks.append({"doc": doc_name, "doc_title": title, "chunk_id": chunk_id, "heading": heading, "text": text_})
    return chunks


def load_policy_documents(policies_dir: Path = config.POLICIES_DIR) -> dict[str, str]:
    """{file name: full text} for every policy markdown file, in a stable order."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(policies_dir.glob("*.md"))}


def chunk_all(policies_dir: Path = config.POLICIES_DIR) -> list[dict]:
    chunks: list[dict] = []
    for name, text in load_policy_documents(policies_dir).items():
        chunks.extend(chunk_document(text, name))
    return chunks


if __name__ == "__main__":
    all_chunks = chunk_all()
    print(f"{len(all_chunks)} chunks")
    for c in all_chunks:
        print(f"  {c['chunk_id']:<60} {c['text'][:60]!r}")
