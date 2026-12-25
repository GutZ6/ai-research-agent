import httpx
from app.config import settings


def web_search(query: str, max_results: int = 3) -> list[dict]:
    """Safe search wrapper with timeout handling.

    Uses DuckDuckGo Instant Answer API as a zero-key default.
    Falls back cleanly on timeout/network failure so the agent can retry or degrade gracefully.
    """
    url = "https://api.duckduckgo.com/"
    params = {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}

    try:
        with httpx.Client(timeout=settings.tool_timeout_seconds) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
    except (httpx.TimeoutException, httpx.HTTPError, ValueError) as exc:
        return [{"title": "Search error", "snippet": f"Tool failed for '{query}': {exc}", "url": "", "error": True}]

    results: list[dict] = []

    if data.get("AbstractText"):
        results.append(
            {
                "title": data.get("Heading") or query,
                "snippet": data["AbstractText"],
                "url": data.get("AbstractURL", ""),
                "error": False,
            }
        )

    for topic in data.get("RelatedTopics", []):
        if len(results) >= max_results:
            break
        if isinstance(topic, dict) and topic.get("Text"):
            results.append(
                {
                    "title": topic.get("FirstURL", query).split("/")[-1].replace("_", " "),
                    "snippet": topic["Text"],
                    "url": topic.get("FirstURL", ""),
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