from __future__ import annotations

import io
import re
from dataclasses import dataclass
import requests
from pypdf import PdfReader


@dataclass
class PdfChunk:
    source: str
    page: int
    text: str


def _tokenize(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower())}


def extract_chunks_from_bytes(
    pdf_bytes: bytes,
    source_name: str,
    chunk_size: int = 900,
    overlap: int = 150,
    max_pages: int = 40,
) -> list[PdfChunk]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks: list[PdfChunk] = []

    for page_idx, page in enumerate(reader.pages[:max_pages], start=1):
        raw = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        if not raw:
            continue
        start = 0
        step = max(1, chunk_size - overlap)
        while start < len(raw):
            piece = raw[start : start + chunk_size].strip()
            if piece:
                chunks.append(PdfChunk(source=source_name, page=page_idx, text=piece))
            start += step
    return chunks


def fetch_online_pdf(url: str, timeout: int = 20) -> bytes:
    clean_url = url.strip()
    headers = {"User-Agent": "Mozilla/5.0 (GenAI-MedPrototype/1.0)"}
    resp = requests.get(clean_url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.content


class MedicalPdfStore:
    def __init__(self) -> None:
        self.chunks: list[PdfChunk] = []
        self.sources: list[str] = []

    def load_sources(self, urls: list[str], uploaded_files: list) -> list[str]:
        self.chunks.clear()
        self.sources.clear()
        errors: list[str] = []

        for url in urls:
            u = url.strip()
            if not u:
                continue
            try:
                data = fetch_online_pdf(u)
                new_chunks = extract_chunks_from_bytes(data, u)
                self.chunks.extend(new_chunks)
                self.sources.append(f"URL: {u} ({len(new_chunks)} chunks)")
            except Exception as exc:
                errors.append(f"URL failed ({u}): {exc}")

        for f in uploaded_files or []:
            try:
                new_chunks = extract_chunks_from_bytes(f.getvalue(), f.name)
                self.chunks.extend(new_chunks)
                self.sources.append(f"PDF: {f.name} ({len(new_chunks)} chunks)")
            except Exception as exc:
                errors.append(f"File failed ({f.name}): {exc}")

        return errors

    def retrieve(self, query: str, top_k: int = 5) -> list[PdfChunk]:
        if not self.chunks:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return self.chunks[:top_k]

        scored: list[tuple[float, PdfChunk]] = []
        for ch in self.chunks:
            c_tokens = _tokenize(ch.text)
            if not c_tokens:
                continue
            overlap_score = len(q_tokens & c_tokens) / (len(q_tokens) ** 0.5)
            if overlap_score > 0:
                scored.append((overlap_score, ch))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [ch for _, ch in scored[:top_k]]

    def format_context(self, query: str, top_k: int = 5) -> tuple[str, list[str]]:
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return "No matching PDF chunks retrieved.", []
        citations = [f"{h.source} p.{h.page}" for h in hits]
        formatted = "\n\n".join(
            f"[{h.source} | Page {h.page}]\n{h.text}" for h in hits
        )
        return formatted, citations