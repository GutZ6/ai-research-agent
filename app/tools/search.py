import json
import os
import urllib.request
from ddgs import DDGS
from app.config import settings

MAX_SNIPPET_CHARS = 800


def _truncate_snippet(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[:limit]
    last_end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if last_end > limit // 2:
        return cut[: last_end + 1]
    return cut.rsplit(" ", 1)[0].rstrip() + "..."


def _dedupe_by_url(results: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for item in results:
        url = (item.get("url") or "").strip()
        if url and url in seen:
            continue
        if url:
            seen.add(url)
        unique.append(item)
    return unique


def _tavily_search(query: str, max_results: int, api_key: str) -> list[dict]:
    payload = json.dumps(
        {
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=settings.tool_timeout_seconds) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results: list[dict] = []
    for item in data.get("results", []):
        results.append(
            {
                "title": item.get("title") or query,
                "snippet": _truncate_snippet(item.get("content") or ""),
                "url": item.get("url") or "",
                "error": False,
            }
        )
    return _dedupe_by_url(results)[:max_results]


def web_search(query: str, max_results: int = 3) -> list[dict]:
    """Safe web search wrapper with timeout handling.

    Uses Tavily when TAVILY_API_KEY is set (reliable on cloud IPs like Render),
    and falls back to DuckDuckGo (ddgs) as a zero-key default.
    """
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            results = _tavily_search(query, max_results, tavily_key)
            if results:
                return results
        except Exception as exc:
            print(f"[search] Tavily failed for '{query}': {exc}; falling back to ddgs", flush=True)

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

    results = []
    for item in raw_results:
        results.append(
            {
                "title": item.get("title") or query,
                "snippet": _truncate_snippet(item.get("body") or ""),
                "url": item.get("href") or "",
                "error": False,
            }
        )

    results = _dedupe_by_url(results)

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