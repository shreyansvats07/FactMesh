from pydantic import BaseModel, Field
from typing import Literal

class ExtractedClaim(BaseModel):
    claim_id: str = Field(
        default="",
        description="Unique ID assigned after deduplication (leave empty during extraction).",
    )
    sentence_id: str = Field(
        description="The sentence tag from the input, e.g. 'S2'.",
    )
    original_sentence: str = Field(
        description="The exact sentence from the draft containing this claim.",
    )
    standalone_claim: str = Field(
        description=(
            "A self-contained, verifiable factual statement with all pronouns "
            "resolved using surrounding context (e.g., replace 'it' with 'the iPhone')."
        ),
    )
    search_query: str = Field(
        description="A concise 4-8 word web search query to verify this claim.",
    )

class ClaimBatch(BaseModel):
    """Wrapper schema because with_structured_output expects a single BaseModel."""
    claims: list[ExtractedClaim] = Field(
        default_factory=list,
        description="List of verifiable factual claims found in this text chunk.",
    )

class EvidenceSummary(BaseModel):
    """Output of the Map step: LLM judges a single web snippet against a claim."""
    relevant_fact: str = Field(
        description="The key factual statement from the snippet relevant to the claim (1-2 sentences)."
    )
    stance: Literal["supports", "refutes", "neutral"] = Field(
        description="Whether this snippet supports, refutes, or is neutral/unrelated to the claim."
    )

class EvidenceItem(BaseModel):
    """EvidenceSummary + deterministic URL/title attached in Python."""
    url: str
    title: str
    relevant_fact: str
    stance: Literal["supports", "refutes", "neutral"]

class ResearchBundle(BaseModel):
    """One claim paired with its condensed evidence."""
    claim: ExtractedClaim
    evidence: list[EvidenceItem] = Field(default_factory=list)