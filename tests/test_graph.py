from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from conftest import ScriptedModel, document_script, tool_call
from pharma_assist.graph import (
    NOT_FOUND,
    OUT_OF_SCOPE,
    RelevantPassages,
    RouteDecision,
    SearchQuery,
    Verdict,
    build_graph,
    new_turn,
    remove_invalid_citations,
)
from pharma_assist.rag.index import HybridRetriever

GOOD = Verdict(unsupported_claims=[], grounded=True)
BAD = Verdict(unsupported_claims=["The dose is 9 mg"], grounded=False)


@tool
def query_sales(sql: str) -> str:
    """Query sales."""
    if "broken" in sql:
        raise ValueError("no such table: broken")
    return "units: 42"


async def run(model, index, question="A question", tools=(), **options):
    graph = build_graph(model, HybridRetriever(index=index, k=5), tools, **options)
    return await graph.ainvoke(new_turn(question))


async def test_document_question(index):
    state = await run(document_script("The maximum is 2 mg weekly [1]."), index)
    assert state["status"] == "answered"
    assert state["draft"] == "The maximum is 2 mg weekly [1]."
    assert len(state["passages"]) == 2


async def test_empty_search_is_rewritten_then_retried(index):
    model = document_script("Up to 2 mg [1].")
    model.structured["RelevantPassages"].insert(0, RelevantPassages(passage_numbers=[]))
    model.structured["SearchQuery"] = [SearchQuery(query="Velortin dosage administration")]
    state = await run(model, index)
    assert state["status"] == "answered"
    assert state["search_query"] == "Velortin dosage administration"


async def test_gives_up_when_nothing_is_relevant(index):
    model = document_script("never used")
    model.structured["RelevantPassages"] = [RelevantPassages(passage_numbers=[])] * 2
    model.structured["SearchQuery"] = [SearchQuery(query="another query")]
    state = await run(model, index)
    assert (state["status"], state["draft"]) == ("not_found", NOT_FOUND)
    assert model.chat == ["never used"]  # it refused without asking the model to write


async def test_unsupported_answer_is_corrected(index):
    model = document_script("The dose is 9 mg [1].")
    model.chat.append("The dose is 2 mg [1].")
    model.structured["Verdict"] = [BAD, GOOD]
    state = await run(model, index)
    assert state["draft"] == "The dose is 2 mg [1]."
    assert any("The dose is 9 mg" in prompt and "problem" in prompt for prompt in model.prompts)


async def test_unsupported_answer_is_never_shown(index):
    model = document_script("The dose is 9 mg [1].")
    model.chat.append("Still 9 mg [1].")
    model.structured["Verdict"] = [BAD, BAD]
    state = await run(model, index)
    assert (state["status"], state["draft"]) == ("not_found", NOT_FOUND)


async def test_answer_without_citation_is_sent_back(index):
    model = document_script("2 mg weekly.")
    model.chat.append("2 mg weekly [1].")
    state = await run(model, index)
    assert state["draft"] == "2 mg weekly [1]."


def tool_script(*chat, verdicts=(GOOD,)):
    decision = RouteDecision(route="tools", question="Units sold?")
    return ScriptedModel(
        structured={"RouteDecision": [decision], "Verdict": list(verdicts)},
        chat=list(chat),
    )


async def test_agent_recovers_from_a_failed_tool_call(index):
    model = tool_script(
        tool_call("query_sales", sql="SELECT * FROM broken"),
        tool_call("query_sales", sql="SELECT 42"),
        "42 units were sold.",
    )
    state = await run(model, index, tools=[query_sales])
    assert [call["ok"] for call in state["tool_calls"]] == [False, True]
    assert "no such table" in state["tool_calls"][0]["output"]
    assert state["draft"] == "42 units were sold."


async def test_agent_survives_an_unknown_tool(index):
    model = tool_script(tool_call("made_up"), "I could not get that.")
    state = await run(model, index, tools=[query_sales])
    assert "Unknown tool" in state["tool_calls"][0]["output"]


async def test_agent_mixes_data_and_documents_with_unique_numbers(index):
    model = tool_script(
        tool_call("query_sales", sql="SELECT 42"),
        tool_call("search_documents", query="Corvantel target dose"),
        tool_call("search_documents", query="Corvantel storage"),
        "42 units; target 100 mg twice daily [1]; keep below 25 °C [6].",
    )
    state = await run(model, index, tools=[query_sales])
    assert len(state["passages"]) == 10
    assert state["tool_calls"][2]["output"].startswith("[6]")


async def test_agent_stops_at_the_round_limit(index):
    calls = [tool_call("query_sales", call_id=str(n), sql="SELECT 1") for n in range(2)]
    state = await run(tool_script(*calls, "Done."), index, tools=[query_sales], max_tool_rounds=2)
    assert len(state["tool_calls"]) == 2


async def test_figures_without_a_tool_are_rejected(index):
    model = tool_script("About 500 units.", "Roughly 500 units.")
    state = await run(model, index, tools=[query_sales])
    assert state["status"] == "not_found"


async def test_out_of_scope(index):
    decision = RouteDecision(route="out_of_scope", question="Tell me a joke")
    model = ScriptedModel(structured={"RouteDecision": [decision]})
    state = await run(model, index)
    assert (state["status"], state["draft"]) == ("out_of_scope", OUT_OF_SCOPE)


async def test_follow_up_sees_history_but_not_old_working_state(index):
    model = document_script("Up to 2 mg [1].")
    model.structured["RouteDecision"].append(
        RouteDecision(route="out_of_scope", question="And for me personally?")
    )
    retriever = HybridRetriever(index=index, k=5)
    graph = build_graph(model, retriever, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "one"}}
    await graph.ainvoke(new_turn("Maximum dose of Velortin?"), config)
    state = await graph.ainvoke(new_turn("And for me?"), config)
    assert "Maximum dose of Velortin?" in model.prompts[-1]
    assert state["passages"] == []
    assert len(state["messages"]) == 4


def test_invalid_citations_are_removed():
    assert remove_invalid_citations("Yes [1], no [7].", 2) == "Yes [1], no."
