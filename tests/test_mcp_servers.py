import re

import httpx
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from pharma_assist.disk_cache import DiskCache
from pharma_assist.mcp_servers import openfda, pubmed
from pharma_assist.mcp_servers.analytics import evaluate
from pharma_assist.web import WebClient


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("2 + 2", 4), ("(1250 - 980) / 980 * 100", 27.551), ("-3 ** 2", -9), ("1e3 * 2", 2000)],
)
def test_arithmetic(expression, expected):
    assert evaluate(expression) == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize(
    "expression",
    ["__import__('os')", "1 / 0", "9 ** 9 ** 9", "(-8) ** 0.5", "a + 1", "", "(" * 300, "1e308*10"],
)
def test_bad_expressions_are_refused(expression):
    with pytest.raises(ValueError):
        evaluate(expression)


@pytest.fixture
def fake_web(monkeypatch):
    """Replaces the internet for one server. Answers come from a function of the request."""

    def install(server, answer):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return answer(request)

        client = WebClient("Test", 1000, None, httpx.MockTransport(handler))
        monkeypatch.setattr(server, "web", lambda: client)
        monkeypatch.setattr("pharma_assist.web.asyncio.sleep", _no_wait)
        return seen

    return install


async def _no_wait(_):
    return None


def labels(*found, total=None):
    return {"meta": {"results": {"total": total or len(found)}}, "results": list(found)}


async def test_drug_label(fake_web):
    label = {
        "openfda": {"generic_name": ["METFORMIN"]},
        "contraindications": ["Severe renal impairment."],
        "effective_time": "20250101",
    }
    seen = fake_web(openfda, lambda _: httpx.Response(200, json=labels(label)))
    result = await openfda.get_drug_label("metformin", "contraindications")
    assert result["text"] == "Severe renal impairment."
    assert seen[0].url.path == "/drug/label.json"


async def test_reaction_counts(fake_web):
    body = {"meta": {"results": {"total": 9}}, "results": [{"term": "NAUSEA", "count": 9}]}
    fake_web(openfda, lambda _: httpx.Response(200, json=body))
    result = await openfda.top_reported_reactions("metformin")
    assert result["reactions"] == [{"reaction": "NAUSEA", "reports": 9}]


async def test_report_statistics_uses_the_right_four_counts(fake_web):
    def answer(request):
        search = request.url.params.get("search", "")
        drug, reaction = "metformin" in search, "LACTIC ACIDOSIS" in search
        total = {(True, True): 20, (True, False): 1000, (False, True): 500}.get(
            (drug, reaction), 100_000
        )
        return httpx.Response(200, json={"meta": {"results": {"total": total}}})

    fake_web(openfda, answer)
    result = await openfda.report_statistics("metformin", ["Lactic acidosis"])
    assert (result["reports"], result["expected"], result["prr"]) == (20, 5.0, 4.12)


async def test_no_shared_reports_counts_as_zero(fake_web):
    def answer(request):
        if " AND " in request.url.params.get("search", ""):
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND"}})
        return httpx.Response(200, json={"meta": {"results": {"total": 1000}}})

    fake_web(openfda, answer)
    # The other counts are all 1000 here, which only works out if the shared count is read as zero.
    with pytest.raises(ValueError, match="contradict"):
        await openfda.report_statistics("metformin", ["Rash"])


@pytest.mark.parametrize(
    ("term", "spelled"),
    [
        ("Upper gastrointestinal hemorrhage", "UPPER GASTROINTESTINAL HAEMORRHAGE"),
        ("Diarrhea hemorrhagic", "DIARRHOEA HAEMORRHAGIC"),
        ("Iron deficiency anemia", "IRON DEFICIENCY ANAEMIA"),
        ("Edema peripheral", "OEDEMA PERIPHERAL"),
        ("Gastroesophageal reflux disease", "GASTROOESOPHAGEAL REFLUX DISEASE"),
        ("Leucopenia", "LEUKOPENIA"),
        ("Amputation of toe", "TOE AMPUTATION"),
        ("Infection of the bone", "BONE INFECTION"),
    ],
)
def test_fda_spelling_and_word_order_are_added(term, spelled):
    assert openfda.with_fda_spelling([term]) == [term.upper(), spelled]


@pytest.mark.parametrize(
    "term",
    ["Angioedema", "Hemiplegia", "Diarrhoea", "Anaemia", "Colorectal cancer", "Systemic lupus"],
)
def test_correct_terms_are_not_changed(term):
    assert openfda.with_fda_spelling([term, term]) == [term.upper()]


async def test_both_spellings_are_searched_in_one_count(fake_web):
    """Seen in a real run: "hemorrhage" found nothing, so ibuprofen looked safe."""
    seen = fake_web(
        openfda, lambda _: httpx.Response(200, json={"meta": {"results": {"total": 9}}})
    )
    result = await openfda.report_statistics("ibuprofen", ["Gastrointestinal hemorrhage"])
    assert result["terms"] == ["GASTROINTESTINAL HEMORRHAGE", "GASTROINTESTINAL HAEMORRHAGE"]
    searches = [r.url.params.get("search", "") for r in seen]
    # One search with OR counts a report once, even if it matched both.
    assert sum("HEMORRHAGE" in s and " OR " in s and "HAEMORRHAGE" in s for s in searches) == 2


def world_of_names(*names):
    """A pretend FDA that knows only these reaction names."""

    def answer(request):
        search = request.url.params.get("search", "")
        if "count" in request.url.params:
            return httpx.Response(200, json={"results": [{"term": n, "count": 9} for n in names]})
        exact = re.findall(r'reactionmeddrapt\.exact:"([^"]+)"', search)
        if exact and not set(exact) & set(names):
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND"}})
        return httpx.Response(200, json={"meta": {"results": {"total": 1000}}})

    return answer


@pytest.mark.parametrize(("standard_name", "fallback"), [(True, False), (False, True)])
async def test_drugs_without_a_standard_name_are_found(fake_web, standard_name, fallback):
    """Seen in a real run: openFDA gives no standard name to any semaglutide report."""

    def answer(request):
        if "openfda.generic_name" in request.url.params.get("search", "") and not standard_name:
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND"}})
        return httpx.Response(200, json={"meta": {"results": {"total": 50}}})

    seen = fake_web(openfda, answer)
    result = await openfda.report_statistics("semaglutide", ["Nausea"])
    assert result["reports_with_drug"] == 50
    searches = [r.url.params.get("search", "") for r in seen]
    assert any("activesubstancename" in s for s in searches) == fallback


@pytest.mark.parametrize(
    ("asked", "drug", "reports", "shared", "confirmed"),
    [
        ("paracetamol", "acetaminophen", 1000, 730, True),
        ("ascoril", "acetylcysteine", 22, 2, False),
        ("newbrand", "metformin", 5, 5, False),  # too few reports to tell
        ("ibuprofin", "ibuprofen", 0, 0, True),  # a typo
        ("prednisolone", "prednisone", 1000, 40, False),  # a similar name, but a real one
    ],
)
async def test_drug_names_are_confirmed(fake_web, asked, drug, reports, shared, confirmed):
    def answer(request):
        total = shared if "activesubstancename" in request.url.params["search"] else reports
        return httpx.Response(200, json={"meta": {"results": {"total": total}}})

    fake_web(openfda, answer)
    result = await openfda.confirm_drug(drug, [asked])
    assert result == {"confirmed": confirmed, "asked_as": asked if confirmed else ""}


async def test_unknown_names_are_replaced_by_names_in_use(fake_web):
    names = (
        "PROTHROMBIN TIME PROLONGED",
        "PROTHROMBIN TIME NORMAL",
        "NAUSEA",
        "PROTHROMBIN TIME RATIO DECREASED",
    )
    fake_web(openfda, world_of_names(*names))
    result = await openfda.report_statistics("warfarin", ["Prolongation of prothrombin time"])
    assert result["terms"] == ["PROTHROMBIN TIME PROLONGED"]


async def test_the_closest_names_win(fake_web):
    fake_web(openfda, world_of_names("HEPATITIS B", "HEPATIC FAILURE", "HEPATITIS"))
    assert await openfda.similar_names("Drug-induced hepatitis") == ["HEPATITIS"]
    fake_web(openfda, world_of_names("AORTIC VALVE STENOSIS", "VALVE REPAIR"))
    assert await openfda.similar_names("Valve stenosis") == ["AORTIC VALVE STENOSIS"]


async def test_known_names_are_never_replaced(fake_web):
    seen = fake_web(openfda, world_of_names("TENDON RUPTURE", "TENDON RUPTURE SPONTANEOUS"))
    result = await openfda.report_statistics("ciprofloxacin", ["Tendon rupture", "Made up"])
    assert result["terms"] == ["TENDON RUPTURE", "MADE UP"]
    assert not any("count" in r.url.params for r in seen)


async def test_terms_that_no_report_uses_are_an_error(fake_web):
    def answer(request):
        if "reactionmeddrapt" in request.url.params.get("search", ""):
            return httpx.Response(404, json={"error": {"code": "NOT_FOUND"}})
        return httpx.Response(200, json={"meta": {"results": {"total": 1000}}})

    fake_web(openfda, answer)
    with pytest.raises(ToolError, match="No FDA report uses these reaction names"):
        await openfda.report_statistics("ibuprofen", ["Invented reaction"])


async def test_label_search_returns_text_around_the_match(fake_web):
    text = "x " * 600 + "Cases of lactic acidosis have been reported. " + "y " * 600
    label = {"boxed_warning": [text], "indications_and_usage": ["lactic acidosis"]}
    fake_web(openfda, lambda _: httpx.Response(200, json=labels(label)))
    result = await openfda.search_label_safety("metformin", ["lactic acidosis"])
    assert len(result["excerpts"]) == 1  # only safety sections are searched
    assert "Cases of lactic acidosis" in result["excerpts"][0]["text"]
    assert len(result["excerpts"][0]["text"]) == 500


@pytest.mark.parametrize(("status", "message"), [(404, "no record"), (500, "not available")])
async def test_api_failures_become_clear_messages(fake_web, status, message):
    seen = fake_web(openfda, lambda _: httpx.Response(status, json={}))
    with pytest.raises(ToolError, match=message):
        await openfda.get_drug_label("metformin")
    assert len(seen) == (3 if status == 500 else 1)  # only a server problem is worth retrying


def make_label(name, route, **sections):
    return {"openfda": {"generic_name": [name], "route": [route]}, **sections}


async def test_tablet_label_is_preferred_to_eye_drops_and_mixtures(fake_web):
    """Seen in a real run: the first ciprofloxacin label was for eye drops, with no warning."""
    tablet = make_label("CIPROFLOXACIN", "ORAL", boxed_warning=["Risk of tendon  rupture."])
    drops = make_label("CIPROFLOXACIN", "OPHTHALMIC", warnings=["Tendon rupture is unlikely."])
    mixture = make_label("CIPROFLOXACIN AND OTHER", "ORAL", warnings=["Tendon rupture seen."])
    fake_web(openfda, lambda _: httpx.Response(200, json=labels(drops, mixture, tablet)))
    result = await openfda.search_label_safety("ciprofloxacin", ["tendon-rupture"])
    assert result["label_read"] == "ciprofloxacin (oral)"
    assert result["excerpts"][0]["text"] == "Risk of tendon rupture."


@pytest.mark.parametrize(
    ("generic", "brand", "asked", "mixture"),
    [
        ("AMOXICILLIN", "Amoxil", "amoxicillin", False),
        ("METFORMIN HYDROCHLORIDE", "Metformin", "metformin", False),
        ("OMEPRAZOLE MAGNESIUM, AMOXICILLIN AND RIFABUTIN", "Talicia", "amoxicillin", True),
        ("OMEPRAZOLE MAGNESIUM, AMOXICILLIN AND RIFABUTIN", "Talicia", "Talicia", False),
        ("LANSOPRAZOLE, AMOXICILLIN", "Lansoprazole, Amoxicillin", "amoxicillin", True),
        ("AMOXICILLIN AND CLAVULANATE POTASSIUM", "X", "amoxicillin and clavulanate", False),
        ("INSULIN GLARGINE", "Lantus", "insulin glargine", False),
        ("ATORVASTATIN CALCIUM", "Lipitor", "Lipitor", False),
    ],
)
def test_mixtures_are_recognised(generic, brand, asked, mixture):
    label = {"openfda": {"generic_name": [generic], "brand_name": [brand]}}
    assert openfda.is_mixture(label, asked) is mixture


async def test_labels_are_read_until_one_is_for_this_drug_alone(fake_web):
    mixture = make_label("X AND OTHER", "ORAL", warnings=["Rash seen."])
    alone = make_label("X", "ORAL", warnings=["Rash seen."])

    def answer(request):
        page = [mixture] * 25 if "skip" not in request.url.params else [alone]
        return httpx.Response(200, json=labels(*page, total=26))

    fake_web(openfda, answer)
    result = await openfda.search_label_safety("x", ["rash"])
    assert (result["label_read"], result["mixture"]) == ("x (oral)", False)


async def test_no_warning_means_no_label_has_one(fake_web):
    def answer(request):
        if "boxed_warning" in request.url.params["search"]:
            return httpx.Response(404, json={})
        return httpx.Response(200, json=labels(make_label("X", "ORAL"), total=189))

    fake_web(openfda, answer)
    result = await openfda.search_label_safety("x", ["rash"])
    assert (result["labels"], result["labels_mentioning"], result["excerpts"]) == (189, 0, [])


def test_names_cannot_change_the_query():
    assert openfda.name_filter('x" OR a:"y').count('"') == 4
    with pytest.raises(ToolError):
        openfda.name_filter('"":')


ARTICLES = """<?xml version="1.0"?><PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>11</PMID><Article><Journal><JournalIssue><PubDate>
<Year>2020</Year></PubDate></JournalIssue><Title>J Test</Title></Journal>
<ArticleTitle>Risk of <i>X</i></ArticleTitle>
<Abstract><AbstractText Label="RESULTS">The risk was higher.</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Meta-Analysis</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>12</PMID><Article><ArticleTitle>No abstract</ArticleTitle>
</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


async def test_pubmed_articles(fake_web):
    def answer(request):
        if "esearch" in request.url.path:
            body = {"esearchresult": {"count": "2", "idlist": ["11", "12"]}}
            return httpx.Response(200, json=body)
        return httpx.Response(200, text=ARTICLES)

    fake_web(pubmed, answer)
    result = await pubmed.search_pubmed("x AND y")
    assert [a["pmid"] for a in result["articles"]] == ["11"]  # 12 has no abstract to judge
    article = result["articles"][0]
    assert article["title"] == "Risk of X"
    assert article["abstract"] == "RESULTS: The risk was higher."
    assert (article["year"], article["types"]) == ("2020", ["Meta-Analysis"])


async def test_strong_studies_come_first(fake_web):
    def answer(request):
        if "esearch" in request.url.path:
            strong = "meta-analysis" in request.url.params["term"]
            ids = ["91", "92", "93", "94"] if strong else ["1", "2", "3", "4"]
            return httpx.Response(200, json={"esearchresult": {"count": "8", "idlist": ids}})
        return httpx.Response(200, text="<PubmedArticleSet/>")

    seen = fake_web(pubmed, answer)
    await pubmed.search_pubmed("x AND y", limit=4)
    assert seen[-1].url.params["id"] == "91,92,1,2"


async def test_answers_are_cached_without_the_access_key(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, text="hello")

    client = WebClient("Test", 1000, DiskCache(tmp_path / "c.db"), httpx.MockTransport(handler))
    assert await client.get("https://x.test", {"q": 1, "api_key": "secret-1"}) == "hello"
    assert await client.get("https://x.test", {"q": 1, "api_key": "secret-2"}) == "hello"
    assert len(calls) == 1
    assert b"secret" not in (tmp_path / "c.db").read_bytes()
