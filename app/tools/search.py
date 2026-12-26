from ddgs import DDGS
from app.config import settings


def web_search(query: str, max_results: int = 3) -> list[dict]:
    """Safe web search wrapper with timeout handling.

    Uses DuckDuckGo web search (ddgs) as a zero-key default.
    Falls back cleanly on timeout/network failure so the agent can retry or degrade gracefully.
    """
    try:
        with DDGS(timeout=settings.tool_timeout_seconds) as ddgs:
            raw_results = list(ddgs.text(query, max_results=max_results))
    except Exception as exc:
        return [
            {
                "title": "Search error",
                "snippet": f"Tool failed for '{query}': {exc}",
                "url": "",
                "error": True,
            }
        ]

    results: list[dict] = []
    for item in raw_results:
        results.append(
            {
                "title": item.get("title") or query,
                "snippet": item.get("body") or "",
                "url": item.get("href") or "",
                "error": False,
            }
        )

    if not results:
        results.append(
            {
                "title": "No instant results",
                "snippet": f"No direct snippet returned for '{query}'.",
                "url": "",
                "error": False,
            }
        )

    return results[:max_results]