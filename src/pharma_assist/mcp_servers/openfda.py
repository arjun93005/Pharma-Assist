"""MCP server for public drug data from the openFDA API (https://open.fda.gov).

The app starts it as a child process. With --http it runs on its own and can serve several apps.
"""

import asyncio
import difflib
import json
import os
import re
import sys
from functools import lru_cache
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from pharma_assist.investigator.statistics import disproportionality
from pharma_assist.web import NotFoundError, WebClient, WebError, shared_cache

BASE_URL = "https://api.fda.gov/drug"
LABEL_SECTIONS = {
    "indications": "indications_and_usage",
    "dosage": "dosage_and_administration",
    "contraindications": "contraindications",
    "boxed_warning": "boxed_warning",
    "interactions": "drug_interactions",
}
# Newer labels use one combined warnings field and older ones use several.
SAFETY_FIELDS = (
    "boxed_warning",
    "contraindications",
    "warnings_and_cautions",
    "warnings",
    "precautions",
    "adverse_reactions",
)
MAX_SECTION_CHARS = 2500
MAX_EXCERPTS = 5
LABELS_COMPARED = 25
MAX_LABEL_PAGES = 4
# Products that act on the whole body. Eye drops or creams of the same drug carry milder warnings.
SYSTEMIC_ROUTES = {"ORAL", "INTRAVENOUS", "SUBCUTANEOUS", "INTRAMUSCULAR"}
EXCERPT_CHARS = 500

# FDA reports name reactions with mostly British spelling, and another spelling finds nothing.
# A wrong guess here is harmless, because the original term is always searched too.
FDA_SPELLINGS = (
    (r"rrhea", "rrhoea"),  # diarrhea
    (r"hemorrh", "haemorrh"),
    (r"\bhem(?=[aeo])", "haem"),  # hematuria, but not hemiplegia
    (r"(?<!a)(?<!syst)emi(?=a\b|c\b)", "aemi"),  # anemia, but not systemic
    (r"(?<!o)edema", "oedema"),  # but not angioedema
    (r"\besophag", "oesophag"),
    (r"gastroesophag", "gastrooesophag"),
    (r"pnea\b", "pnoea"),  # dyspnea
    (r"(?<!a)esthe", "aesthe"),  # paresthesia
    (r"\bfet(?=al|us)", "foet"),
    (r"\bfec(?=al|es)", "faec"),
    (r"\bcec(?=al|um)", "caec"),
    (r"\bceliac", "coeliac"),
    (r"\bestrogen", "oestrogen"),
    (r"\bgynec", "gynaec"),
    (r"tumor\b", "tumour"),
    (r"color(?!ect)", "colour"),  # but not colorectal
    (r"behavior", "behaviour"),
    (r"\blabor\b", "labour"),
    (r"iz(?=ed\b|ation\b)", "is"),  # generalized
    (r"leuco", "leuko"),  # the FDA uses the American form of this one
)

REACTION_NAME = "patient.reaction.reactionmeddrapt"
# Every reaction in these reports is suspected to come from a drug, so such words add nothing.
FILLER_WORDS = {"of", "the", "and", "in", "to", "due", "drug", "induced", "related", "associated"}
# Names with these words say that the reaction was absent, avoided or in the past.
NOT_A_REACTION = {"negative", "normal", "prophylaxis", "history", "test"}
MAX_EXTRA_WORDS = 2
# Two names mean the same medicine if most reports of one also name the other. In real data, true
# pairs such as paracetamol and acetaminophen share over 70%, and wrong ones under 10%.
SAME_DRUG_SHARE = 0.5
MIN_NAME_REPORTS = 10
MAX_NAME_WORDS = 8
MAX_SIMILAR_NAMES = 8

mcp = FastMCP(
    "openfda",
    host=os.getenv("OPENFDA_MCP_HOST", "127.0.0.1"),
    port=int(os.getenv("OPENFDA_MCP_PORT", "8001")),
    log_level="WARNING",
)


@lru_cache
def web() -> WebClient:
    # openFDA allows 240 requests a minute without a key.
    return WebClient("openFDA", requests_per_second=3.5, cache=shared_cache())


class NoRecordError(ToolError):
    """The search worked but found nothing."""


async def fetch(path: str, params: dict[str, Any]) -> dict[str, Any]:
    """Call openFDA and turn every failure into a message the agent can act on."""
    if key := os.getenv("OPENFDA_API_KEY"):
        params = {**params, "api_key": key}
    try:
        return json.loads(await web().get(f"{BASE_URL}/{path}.json", params))
    except NotFoundError as exc:
        raise NoRecordError("openFDA has no record for this drug.") from exc
    except (WebError, ValueError) as exc:
        raise ToolError(str(exc)) from exc


def clean_name(name: str) -> str:
    """Only plain characters pass, so input cannot alter the search query."""
    cleaned = " ".join(re.sub(r"[^A-Za-z0-9 \-]", " ", name).split())
    if not cleaned:
        raise ToolError("Give a name made of letters.")
    return cleaned


def name_filter(drug: str, prefix: str = "") -> str:
    name = clean_name(drug)
    return f'({prefix}openfda.generic_name:"{name}" OR {prefix}openfda.brand_name:"{name}")'


def is_mixture(label: dict[str, Any], drug: str) -> bool:
    """Whether the label also covers medicines that were not asked about."""
    details = label.get("openfda", {})
    asked = clean_name(drug).lower()
    brands = " ".join(details.get("brand_name", [])).lower()
    generics = " ".join(details.get("generic_name", [])).lower()
    # "Talicia" is a mixture, but someone who asks about Talicia means the mixture. That does not
    # hold for a mixture sold under the names of its parts, such as "A, B and C".
    if asked in brands and asked not in generics:
        return False
    parts = re.split(r",| and ", " and ".join(details.get("generic_name", [])).lower())
    first_words = {part.split()[0] for part in parts if part.strip()}
    return any(word not in asked for word in first_words)


async def find_label(drug: str, extra_filter: str = "") -> tuple[dict[str, Any], int]:
    """Return the most suitable label and how many labels matched.

    One drug can have hundreds of labels: tablets, eye drops, and mixtures with other drugs. The
    first result is arbitrary, so prefer a label for this drug alone that acts on the whole body.
    """
    search = f"{name_filter(drug)} AND {extra_filter}" if extra_filter else name_filter(drug)
    results: list[dict[str, Any]] = []
    total = 0
    for page in range(MAX_LABEL_PAGES):
        params = {"search": search, "limit": LABELS_COMPARED}
        if page:
            params["skip"] = page * LABELS_COMPARED
        data = await fetch("label", params)
        results += data["results"]
        total = int(data["meta"]["results"]["total"])
        # Usually the first page is enough. Look further only if it holds nothing but mixtures.
        if len(results) >= total or not all(is_mixture(label, drug) for label in results):
            break

    def suitability(label: dict[str, Any]) -> tuple[bool, bool, str]:
        details = label.get("openfda", {})
        names = " ".join(details.get("generic_name", [])).lower()
        alone = not re.search(r",| and ", names)
        systemic = bool(SYSTEMIC_ROUTES & set(details.get("route", [])))
        return alone, systemic, label.get("effective_time", "")

    return max(results, key=suitability), total


def label_name(label: dict[str, Any], drug: str) -> str:
    details = label.get("openfda", {})
    name = ", ".join(details.get("generic_name", [drug])).lower()
    route = ", ".join(details.get("route", [])).lower()
    return f"{name} ({route})" if route else name


def with_fda_spelling(terms: list[str]) -> list[str]:
    """Add the spelling and word order that FDA reports use, where they differ from those given."""
    result: dict[str, None] = {}
    for term in terms:
        spelled = term.lower()
        for pattern, replacement in FDA_SPELLINGS:
            spelled = re.sub(pattern, replacement, spelled)
        # FDA reports say "toe amputation", where a model may say "amputation of toe".
        reordered = re.sub(r"^(.+?) of (?:the )?(.+)$", r"\2 \1", spelled)
        result |= {term.upper(): None, spelled.upper(): None, reordered.upper(): None}
    return list(result)


def word_stems(name: str) -> set[str]:
    """The words that carry meaning, without endings: "prolongation" and "prolonged" match."""
    words = set(re.findall(r"[a-z0-9]+", name.lower())) - FILLER_WORDS
    return {re.sub(r"(?<=\w{4})(ations?|ated?|ions?|ing|ed|s)$", "", word) for word in words}


async def similar_names(term: str) -> list[str]:
    """Reaction names that FDA reports really use and that contain every word of `term`.

    It cannot find a name that shares no words with the term, such as "nephrolithiasis" for
    "kidney stones".
    """
    wanted = word_stems(with_fda_spelling([term])[-1])
    if not wanted:
        return []
    # A star also finds other endings. Short words are left whole, or they would match too much.
    search = " AND ".join(
        f"{REACTION_NAME}:{stem}{'*' if len(stem) > 3 else ''}" for stem in sorted(wanted)
    )
    try:
        # openFDA returns at most 100 names without a key, most frequent first.
        body = await fetch(
            "event", {"search": search, "count": f"{REACTION_NAME}.exact", "limit": 100}
        )
    except NoRecordError:
        return []
    names = {
        row["term"]: word_stems(row["term"])
        for row in body["results"]
        if re.fullmatch(r"[A-Z0-9 \-]+", row["term"])
        and not NOT_A_REACTION & set(row["term"].lower().split())
    }
    same = [name for name, stems in names.items() if stems == wanted]
    near = [
        name
        for name, stems in names.items()
        if wanted < stems and len(stems - wanted) <= MAX_EXTRA_WORDS
    ]
    return (same or near)[:MAX_SIMILAR_NAMES]


async def count_reports(*filters: str) -> int:
    """Number of adverse event reports that match every filter."""
    params: dict[str, Any] = {"limit": 1}
    if filters:
        params["search"] = " AND ".join(filters)
    try:
        body = await web().get(f"{BASE_URL}/event.json", params)
        return int(json.loads(body)["meta"]["results"]["total"])
    except NotFoundError:
        return 0
    except (WebError, KeyError, ValueError) as exc:
        raise ToolError(str(exc)) from exc


async def reports_about(drug: str) -> str:
    """A filter for the reports that name this drug."""
    usual = name_filter(drug, "patient.drug.")
    if await count_reports(usual):
        return usual
    # openFDA adds standard names to most reports, but to none for some drugs, such as semaglutide.
    # Fall back on what the reports themselves say: the active substance, or the product name.
    name = clean_name(drug)
    return (
        f'(patient.drug.activesubstance.activesubstancename:"{name}"'
        f' OR patient.drug.medicinalproduct:"{name}")'
    )


@mcp.tool()
async def confirm_drug(drug: str, asked_words: list[str]) -> dict[str, Any]:
    """Check that a drug is the one that a person named, perhaps by a brand or foreign name.

    asked_words are the words of the question that could be the name.
    """
    substance = clean_name(drug)
    is_drug = (
        f'(patient.drug.activesubstance.activesubstancename:"{substance}"'
        f' OR patient.drug.openfda.generic_name:"{substance}")'
    )
    for word in asked_words[:MAX_NAME_WORDS]:
        name = clean_name(word)
        product = f'patient.drug.medicinalproduct:"{name}"'
        reports, shared = await asyncio.gather(
            count_reports(product), count_reports(product, is_drug)
        )
        if reports >= MIN_NAME_REPORTS and shared / reports >= SAME_DRUG_SHARE:
            return {"confirmed": True, "asked_as": name}
        typo = difflib.SequenceMatcher(None, name.lower(), substance.lower()).ratio() >= 0.85
        # A real product with a similar name is not a typo: prednisolone is not prednisone.
        if typo and reports < MIN_NAME_REPORTS:
            return {"confirmed": True, "asked_as": name}
    return {"confirmed": False, "asked_as": ""}


@mcp.tool()
async def get_drug_label(drug: str, section: str = "indications") -> dict[str, Any]:
    """Get one section of the official US label of a real, marketed drug.

    section is one of: indications, dosage, contraindications, boxed_warning, interactions.
    """
    field = LABEL_SECTIONS.get(section)
    if field is None:
        raise ToolError(f"Unknown section. Use one of: {', '.join(LABEL_SECTIONS)}.")
    label, _ = await find_label(drug)
    text = " ".join(label.get(field, []))
    return {
        "drug": label_name(label, drug),
        "section": section,
        "text": text[:MAX_SECTION_CHARS] or "The label has no such section.",
        "truncated": len(text) > MAX_SECTION_CHARS,
        "label_effective_date": label.get("effective_time"),
    }


@mcp.tool()
async def top_reported_reactions(drug: str, limit: int = 10) -> dict[str, Any]:
    """List the reactions reported most often to the FDA for a real drug.

    These are raw report counts. They do not show how common a reaction is or what caused it.
    """
    params = {
        "search": await reports_about(drug),
        "count": "patient.reaction.reactionmeddrapt.exact",
        "limit": min(max(limit, 1), 25),
    }
    data = await fetch("event", params)
    return {
        "drug": drug,
        "period": "All reports in openFDA to date, not limited to a date range.",
        "reactions": [{"reaction": r["term"], "reports": r["count"]} for r in data["results"]],
        "note": "Raw report counts, not rates. A report does not prove the drug caused it.",
    }


@mcp.tool()
async def report_statistics(drug: str, reaction_terms: list[str]) -> dict[str, Any]:
    """Test whether reactions are reported unusually often with a drug, compared with all drugs.

    reaction_terms are MedDRA preferred terms, such as "Pancreatitis acute". American and British
    spelling both work.
    A report counts once, even if it names several of the terms.
    """
    terms = with_fda_spelling([clean_name(term) for term in reaction_terms[:8]])
    if not terms:
        raise ToolError("Give at least one reaction term.")
    drug_filter = await reports_about(drug)

    def any_of(names: list[str]) -> str:
        return "(" + " OR ".join(f'{REACTION_NAME}.exact:"{name}"' for name in names) + ")"

    both, with_drug, with_reaction, total = await asyncio.gather(
        count_reports(drug_filter, any_of(terms)),
        count_reports(drug_filter),
        count_reports(any_of(terms)),
        count_reports(),
    )
    if not with_drug:
        raise ToolError(f"openFDA has no reports for {clean_name(drug)}. Use the generic name.")
    if not with_reaction:
        # No drug at all has such a report, so the terms are wrong. Look for the names in use.
        found = await asyncio.gather(*(similar_names(term) for term in reaction_terms[:8]))
        names = list(dict.fromkeys(name for group in found for name in group))
        if not names:
            # This says nothing about safety, so it must not look like an answer.
            raise ToolError(f"No FDA report uses these reaction names: {'; '.join(terms)}.")
        terms = names[:MAX_SIMILAR_NAMES]
        both, with_reaction = await asyncio.gather(
            count_reports(drug_filter, any_of(terms)), count_reports(any_of(terms))
        )
    return {
        "drug": clean_name(drug),
        "terms": terms,
        "reports_with_drug": with_drug,
        "reports_with_reaction": with_reaction,
        "all_reports": total,
        **disproportionality(both, with_drug, with_reaction, total).model_dump(),
    }


@mcp.tool()
async def search_label_safety(drug: str, terms: list[str]) -> dict[str, Any]:
    """Find passages in the safety sections of a drug's US labels that mention any of the terms.

    All labels of the drug are searched. Passages come from the most suitable one that matches.
    """
    words = list(dict.fromkeys(clean_name(term).lower() for term in terms))[:8]
    if not words:
        raise ToolError("Give at least one term.")
    _, total = await find_label(drug)  # fails if the drug has no label at all
    mentions = " OR ".join(f'{field}:"{word}"' for field in SAFETY_FIELDS for word in words)
    result: dict[str, Any] = {"drug": clean_name(drug), "labels": total, "labels_mentioning": 0}
    try:
        label, result["labels_mentioning"] = await find_label(drug, f"({mentions})")
    except NoRecordError:
        return {**result, "excerpts": []}

    # openFDA treats "a-b" and "a b" as the same words, so the pattern does too.
    # Cleaned words hold only letters, digits, spaces and hyphens, so they are safe in a pattern.
    pattern = "|".join(r"[\s-]+".join(re.split(r"[ -]+", word)) for word in words)
    excerpts = []
    for field in SAFETY_FIELDS:
        text = " ".join(" ".join(label.get(field, [])).split())
        end = 0
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if match.start() < end or len(excerpts) == MAX_EXCERPTS:
                continue  # already inside the previous excerpt
            start = max(match.start() - EXCERPT_CHARS // 2, 0)
            end = start + EXCERPT_CHARS
            excerpts.append({"section": field, "text": text[start:end]})
    return {
        **result,
        "label_read": label_name(label, drug),
        "mixture": is_mixture(label, drug),
        "excerpts": excerpts,
        "label_effective_date": label.get("effective_time"),
        "label_id": label.get("set_id"),
    }


if __name__ == "__main__":
    mcp.run(transport="streamable-http" if "--http" in sys.argv else "stdio")
