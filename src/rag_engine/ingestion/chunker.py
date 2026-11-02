from functools import lru_cache

from docling.chunking import HybridChunker
from docling_core.types.doc import DoclingDocument, SectionHeaderItem, TextItem, TitleItem

MAX_HEADING_CHARS = 150


@lru_cache
def _chunker() -> HybridChunker:
    return HybridChunker()


def chunk_document(doc: DoclingDocument) -> list[dict]:
    """Split a parsed document into chunks: {"text": ..., "page_number": int | None}."""
    _unlabel_long_headings(doc)
    chunks = []
    for chunk in _chunker().chunk(doc):
        text = chunk.text.strip()
        if not text:
            continue
        page_number = None
        items = getattr(chunk.meta, "doc_items", None)
        if items and items[0].prov:
            page_number = items[0].prov[0].page_no
        chunks.append({"text": text, "page_number": page_number})
    return chunks


def _unlabel_long_headings(doc: DoclingDocument) -> None:
    """Docling sometimes labels a whole block of body text as a heading. The chunker keeps
    headings out of chunk.text, so that text would be lost: turn such headings back into text."""
    for index, item in enumerate(doc.texts):
        if isinstance(item, (SectionHeaderItem, TitleItem)) and len(item.text) > MAX_HEADING_CHARS:
            fields = item.model_dump(exclude={"label", "level"})
            doc.texts[index] = TextItem.model_validate({**fields, "label": "text"})
