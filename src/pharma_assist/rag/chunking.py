"""Turns Markdown files into chunks that still know which document and section they came from."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter


@dataclass(frozen=True)
class SourceFile:
    doc_id: str
    title: str
    text: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.title}\n{self.text}".encode()).hexdigest()[:16]


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def parse_markdown(text: str, doc_id: str) -> SourceFile:
    """The first level-one heading is the title; without one, the id is used."""
    heading = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    title = heading.group(1).strip() if heading else doc_id.replace("-", " ").title()
    return SourceFile(doc_id=doc_id, title=title, text=text)


def load_sources(*folders: Path) -> list[SourceFile]:
    """Load every .md file. A later folder wins when two files share an id."""
    sources: dict[str, SourceFile] = {}
    for folder in folders:
        for path in sorted(folder.glob("*.md")):
            doc_id = slugify(path.stem)
            sources[doc_id] = parse_markdown(path.read_text(encoding="utf-8"), doc_id)
    return list(sources.values())


def chunk_source(source: SourceFile, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split by heading first, then by length, so no chunk mixes two sections."""
    by_heading = MarkdownHeaderTextSplitter([("#", "title"), ("##", "section")])
    by_length = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = by_length.split_documents(by_heading.split_text(source.text))
    return [
        Document(
            page_content=chunk.page_content,
            metadata={
                "chunk_id": f"{source.doc_id}#{index}",
                "doc_id": source.doc_id,
                "doc_hash": source.content_hash,
                "title": source.title,
                "section": chunk.metadata.get("section", source.title),
            },
        )
        for index, chunk in enumerate(chunks)
    ]


def searchable_text(chunk: Document) -> str:
    """Text used for search. Sections rarely repeat the product name, so add title and heading."""
    return f"{chunk.metadata['title']} | {chunk.metadata['section']}\n{chunk.page_content}"
