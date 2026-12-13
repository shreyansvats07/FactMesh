import re
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from factmesh.schemas import ClaimBatch, ExtractedClaim 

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

EXTRACTION_SYSTEM_PROMPT = """You are a precise fact-checking analyst.
Given a chunk of text with sentence tags like [S1], [S2], extract ONLY concrete,
verifiable factual claims (dates, numbers, locations, events, attributions, statistics).

Rules:
1. Ignore opinions, value judgments, predictions, and filler sentences.
2. If one sentence contains multiple distinct facts, split them into separate claims
   sharing the same sentence_id.
3. Always resolve pronouns ('it', 'they', 'he', 'this') into explicit names so each
   standalone_claim makes complete sense on its own.
4. Keep search_query short, neutral, and keyword-focused (do not include bias).
"""

def build_claim_extractor_chain(llm: BaseChatModel):
    """Build an LCEL chain: Prompt -> LLM with structured Pydantic output."""
    prompt = ChatPromptTemplate.from_messages([
        ("system",EXTRACTION_SYSTEM_PROMPT),
        ("human", "Extract verifiable claims from this text:\n\n{chunk_text}"),
    ])
    structured_llm = llm.with_structured_output(ClaimBatch)
    return prompt | structured_llm

def extracted_claims(
    documents: list[Document],
    llm: BaseChatModel,
    max_concurrency: int = 5,
) -> list[ExtractedClaim]:
    """Run claim extraction in parallel across chunks, then deduplicate."""
    chain = build_claim_extractor_chain(llm)

    batch_inputs = [{"chunk_text": doc.page_content} for doc in documents]
    batches: list[ClaimBatch] = chain.batch(
        batch_inputs,
        config={"max_concurrency": max_concurrency},
    )

    return deduplicate_claims(batches)



def deduplicate_claims(batches: list[ClaimBatch]) -> list[ExtractedClaim]:
    """Merge duplicate claims caused by overlapping chunks and assign C1, C2, ..."""
    seen: set[tuple[str:str]]= set()
    unique_claims :  list[ExtractedClaim] = []

    for batch in batches:
        for claim in batch.claims:
            key = (claim.sentence_id.strip(), claim.standalone_claim.strip().lower())
            if key in seen:
                continue
            seen.add(key)
            claim.claim_id = f"C{len(unique_claims) + 1}"
            unique_claims.append(claim)

    return unique_claims
