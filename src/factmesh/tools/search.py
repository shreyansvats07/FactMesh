from langchain_core.runnables import RunnableLambda
from langchain_tavily import TavilySearch

def build_search_runnable(max_results: int = 3):
    """Create a retry-enabled Tavily search runnable that returns normalized result dicts."""
    tavily = TavilySearch(max_results=max_results).with_retry(
        stop_after_attempt=3,
    )

    def _search(query: str) -> list[dict]:
        response = tavily.invoke({"query": query})
        raw_results = response.get("results", []) if isinstance(response, dict) else []

        return [
            {
                "url": r.get("url", ""),
                "title": r.get("title", "Untitled"),
                "content": r.get("content", ""),
            }
            for r in raw_results
            if r.get("content")
        ]
    return RunnableLambda(_search)