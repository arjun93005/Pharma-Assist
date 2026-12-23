"""MCP server that finds published studies in PubMed through NCBI's E-utilities."""

import json
import os
from functools import lru_cache
from typing import Any
from xml.etree.ElementTree import Element

from defusedxml.ElementTree import ParseError, fromstring
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from pharma_assist.web import WebClient, WebError, shared_cache

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
MAX_ABSTRACT_CHARS = 1800
# Studies that compare groups say far more about risk than reviews and single case reports.
STRONG_DESIGNS = (
    "(meta-analysis[pt] OR systematic review[pt] OR randomized controlled trial[pt] "
    "OR observational study[pt] OR cohort studies[mh] OR case-control studies[mh])"
)
OTHER_SLOTS = 2  # places kept for the most relevant articles of any kind

mcp = FastMCP("pubmed", log_level="WARNING")


@lru_cache
def web() -> WebClient:
    # NCBI allows three requests a second without a key.
    return WebClient("PubMed", requests_per_second=2.5, cache=shared_cache())


def _text(element: Element | None) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def parse_articles(xml: str) -> list[dict[str, Any]]:
    articles = []
    for item in fromstring(xml).iter("PubmedArticle"):
        parts = [
            f"{part.get('Label')}: {_text(part)}" if part.get("Label") else _text(part)
            for part in item.iterfind(".//Article/Abstract/AbstractText")
        ]
        abstract = " ".join(parts)
        if not abstract:
            continue  # a title alone is not evidence
        if len(abstract) > MAX_ABSTRACT_CHARS:
            # Findings and conclusions come last, so the middle is what gets cut.
            half = MAX_ABSTRACT_CHARS // 2
            abstract = f"{abstract[:half]} [...] {abstract[-half:]}"
        pmid = _text(item.find(".//MedlineCitation/PMID"))
        articles.append(
            {
                "pmid": pmid,
                "title": _text(item.find(".//Article/ArticleTitle")),
                "journal": _text(item.find(".//Article/Journal/Title")),
                "year": _text(item.find(".//Article/Journal/JournalIssue/PubDate/Year")),
                "types": [
                    _text(t) for t in item.iterfind(".//PublicationTypeList/PublicationType")
                ],
                "abstract": abstract,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            }
        )
    return articles


@mcp.tool()
async def search_pubmed(query: str, limit: int = 6) -> dict[str, Any]:
    """Search PubMed and return articles with abstracts, those with strong study designs first.

    The query uses PubMed syntax, for example: metformin AND "lactic acidosis" AND risk
    """
    common = {"db": "pubmed", "tool": "pharma-assist"}
    if key := os.getenv("NCBI_API_KEY"):
        common["api_key"] = key
    limit = min(max(limit, 1), 10)

    async def find(term: str) -> dict[str, Any]:
        params = {**common, "term": term, "retmode": "json", "sort": "relevance", "retmax": limit}
        return json.loads(await web().get(f"{BASE_URL}/esearch.fcgi", params))["esearchresult"]

    try:
        found = await find(query)
        strong = (await find(f"({query}) AND {STRONG_DESIGNS}")).get("idlist", [])
        first = strong[: max(limit - OTHER_SLOTS, 1)]
        ids = list(dict.fromkeys([*first, *found.get("idlist", []), *strong]))[:limit]
        articles = []
        if ids:
            params = {**common, "id": ",".join(ids), "retmode": "xml"}
            articles = parse_articles(await web().get(f"{BASE_URL}/efetch.fcgi", params))
    except WebError as exc:
        raise ToolError(str(exc)) from exc
    except (ParseError, KeyError, ValueError) as exc:
        raise ToolError("PubMed sent an answer that could not be read.") from exc
    return {"query": query, "total_found": int(found.get("count", 0)), "articles": articles}


if __name__ == "__main__":
    mcp.run(transport="stdio")
