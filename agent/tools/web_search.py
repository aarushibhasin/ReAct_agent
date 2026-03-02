"""Web search tool using LangSearch Web Search API.

This tool calls LangSearch's free Web Search API and normalizes the results
into short snippets that are easy for the agent to consume.
"""
from __future__ import annotations

import os
from typing import Dict, Any, List

import requests

LANGSEARCH_API_URL = "https://api.langsearch.com/v1/web-search"


def _get_api_key() -> str | None:
    # Expected environment variable for LangSearch
    return os.getenv("LANGSEARCH_API_KEY")


def web_search(query: str) -> dict:
    """Search the web and return short text snippets for the given query.

    Uses the LangSearch Web Search API and returns a list of snippets
    (title, snippet/summary, url) from search results.

    Args:
        query: The search query string (e.g. "latest AI news today").

    Returns:
        dict: {"snippets": [{"title": "...", "snippet": "...", "url": "..."}, ...]}
        or {"error": "..."} on failure (missing API key, HTTP error, etc.).
    """
    if not query or not query.strip():
        return {"error": "Empty search query."}

    api_key = _get_api_key()
    if not api_key:
        return {
            "error": (
                "LANGSEARCH_API_KEY is not set. "
                "Create a key at https://langsearch.com/api-keys and set it in your .env."
            )
        }

    body: Dict[str, Any] = {
        "query": query,
        "summary": True,
        "count": 5,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(LANGSEARCH_API_URL, json=body, headers=headers, timeout=10)
    except requests.RequestException as e:
        return {"error": f"LangSearch request failed: {e}"}

    if resp.status_code != 200:
        return {"error": f"LangSearch returned HTTP {resp.status_code}: {resp.text[:200]}"}

    try:
        payload = resp.json()
    except ValueError:
        return {"error": "LangSearch returned non-JSON response"}

    data = payload.get("data") or {}
    web_pages = data.get("webPages") or {}
    values: List[Dict[str, Any]] = web_pages.get("value") or []

    snippets: List[Dict[str, str]] = []
    for v in values:
        title = v.get("name", "") or ""
        snippet = (v.get("summary") or v.get("snippet") or "")[:1000]
        url = v.get("url", "") or v.get("displayUrl", "") or ""
        snippets.append({"title": title, "snippet": snippet, "url": url})

    return {"snippets": snippets}
