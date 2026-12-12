import re
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter

def tag_sentences(raw_text: str) -> tuple[str, dict[str, str]]:
    """Split text into sentences and prefix each with [S1], [S2], ..."""
    # Normalize extra whitespace while preserving paragraph breaks
    cleaned = re.sub(r"[ \t]+", " ", raw_text.strip())
    # Split on sentence-ending punctuation followed by whitespace
    parts = re.split(r"(?<=[.!?])\s+", cleaned)

    sentence_map: dict[str, str] = {}
    tagged_lines: list[str] = []

    for idx, sentence in enumerate(parts, start=1):
        sentence = sentence.strip()
        if not sentence:
            continue
        sid = f"S{idx}"
        sentence_map[sid] = sentence
        tagged_lines.append(f"[{sid}] {sentence}")

    return "\n".join(tagged_lines), sentence_map


def chunk_tagged_text(
    tagged_text: str,
    source: str = "input",
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split tagged text into LangChain Documents only if it exceeds chunk_size."""
    if len(tagged_text) <= chunk_size:
        return [
            Document(
                page_content=tagged_text,
                metadata={"chunk_id": 0, "source": source},
            )
        ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(tagged_text)

    return [
        Document(
            page_content=chunk,
            metadata={"chunk_id": i, "source": source},
        )
        for i, chunk in enumerate(chunks)
    ]

def ingest_input(inputs: dict) -> dict:
    """Stage 1 runnable function: takes {'text': ..., 'source': ...}."""
    raw_text = inputs["text"]
    source = inputs.get("source", "input")
    chunk_size = inputs.get("chunk_size", 1500)
    chunk_overlap = inputs.get("chunk_overlap", 200)

    tagged_text, sentence_map = tag_sentences(raw_text)
    documents = chunk_tagged_text(
        tagged_text,
        source=source,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return {
        "raw_text": raw_text,
        "source": source,
        "sentence_map": sentence_map,
        "documents": documents,
    }


ingest_runnable = RunnableLambda(ingest_input)