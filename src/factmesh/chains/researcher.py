from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from factmesh.schemas import EvidenceItem, ExtractedClaim, EvidenceSummary, ResearchBundle
from factmesh.tools.search import build_search_runnable

MAP_SYSTEM_PROMPT = """You are a research assistant evaluating one web snippet against a factual claim.
Extract the single most relevant fact from the snippet and classify whether it
supports, refutes, or is neutral/unrelated to the claim. Be concise and objective.
"""

def build_evidence_mapper_chain(llm: BaseChatModel):
    """Map chain: evaluates (claim, single snippet) -> EvidenceSummary."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", MAP_SYSTEM_PROMPT),
        (
            "human",
            "Claim:{claim}\n\nSource Title: {title}\nSnippet:\n{content}",
        ),
    ])

    return prompt | llm.with_structured_output(EvidenceSummary)


def research_claims(
    claims: list[ExtractedClaim],
    llm: BaseChatModel,
    max_results: int = 3,
    max_concurrency: int = 5,
) -> list[ResearchBundle]:
    """
    Stage 3:
    1. RunnableParallel + .batch() to search all claims concurrently.
    2. Map (.batch()) over each snippet to produce EvidenceSummary.
    3. Reduce into a list[ResearchBundle] with deterministic URLs.
    """
    if not claims:
        return []

    search_runnable = build_search_runnable(max_results=max_results)

    # RunnableParallel keeps the original claim alongside its search results
    gather_chain = RunnableParallel(
        claim=RunnablePassthrough(),
        raw_results=RunnableLambda(lambda c: c.search_query) | search_runnable,
    )
    gathered = gather_chain.batch(
        claims,
        config={"max_concurrency": max_concurrency},
    )

    # Flatten (claim_idx, claim, snippet) for the Map step
    map_jobs: list[tuple[int, dict]] = []
    map_inputs: list[dict] = []

    for idx, item in enumerate(gathered):
        claim: ExtractedClaim = item["claim"]
        for r in item["raw_results"]:
            map_jobs.append((idx, r))
            map_inputs.append({
                "claim": claim.standalone_claim,
                "title": r["title"],
                "content": r["content"],
            })

    # Map step: score & summarize every snippet in parallel
    mapper_chain = build_evidence_mapper_chain(llm)
    summaries: list[EvidenceSummary] = mapper_chain.batch(
        map_inputs,
        config={"max_concurrency": max_concurrency},
    )

    # Reduce step: group EvidenceItems back into each claim's ResearchBundle
    bundles = [ResearchBundle(claim=item["claim"]) for item in gathered]
    for (claim_idx, raw_result), summary in zip(map_jobs, summaries):
        bundles[claim_idx].evidence.append(
            EvidenceItem(
                url=raw_result["url"],
                title=raw_result["title"],
                relevant_fact=summary.relevant_fact,
                stance=summary.stance,
            )
        )

    return bundles