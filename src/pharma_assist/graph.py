"""The LangGraph workflow that answers a question.

route ─┬─ documents ─► retrieve ─► grade ─┬─► generate ─► verify ─► finish
       │                  ▲               │ nothing useful   │ not supported: try once more
       │                  └── rewrite ◄───┘                  ▼
       ├─ tools ─► agent ◄─► run_tools ···► verify ───► generate / agent
       └─ out_of_scope ─► finish
"""

import asyncio
import json
import re
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict  # pydantic needs this version before Python 3.12

from pharma_assist import prompts
from pharma_assist.llm import structured

Route = Literal["documents", "tools", "out_of_scope"]
Status = Literal["answered", "not_found", "out_of_scope"]

HISTORY_MESSAGES = 6
MAX_TOOL_OUTPUT_CHARS = 6000

NOT_FOUND = (
    "I could not find a supported answer in the available documents and data. "
    "Try naming the product, policy or time period."
)
OUT_OF_SCOPE = (
    "I can help with Aurelis product information, company policies, sales figures and public FDA "
    "data. I cannot give medical advice about a person's own treatment."
)


# --- What the model must return at each decision ---------------------------------------------


class RouteDecision(BaseModel):
    route: Route
    question: str = Field(description="The question, understandable without the conversation")


class RelevantPassages(BaseModel):
    passage_numbers: list[int]


class SearchQuery(BaseModel):
    query: str


class Verdict(BaseModel):
    unsupported_claims: list[str]
    grounded: bool


# --- State shared by the nodes ---------------------------------------------------------------


class Passage(TypedDict):
    chunk_id: str
    title: str
    section: str
    text: str


class ToolCall(TypedDict):
    name: str
    args: dict[str, Any]
    output: str
    ok: bool


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # the conversation, kept between turns
    route: Route
    question: str
    search_query: str
    passages: list[Passage]
    rewrites: int
    scratchpad: list[AnyMessage]  # the tool agent's working messages
    tool_calls: list[ToolCall]
    tool_rounds: int
    draft: str
    feedback: str
    retried: bool
    status: Status
    steps: list[str]


def new_turn(question: str) -> State:
    """Start a turn. Everything except the conversation is reset."""
    return State(
        messages=[HumanMessage(question)],
        search_query="",
        passages=[],
        rewrites=0,
        scratchpad=[],
        tool_calls=[],
        tool_rounds=0,
        draft="",
        feedback="",
        retried=False,
        status="answered",
        steps=[],
    )


# --- Helpers ---------------------------------------------------------------------------------


def to_passage(document: Document) -> Passage:
    meta = document.metadata
    return Passage(
        chunk_id=meta["chunk_id"],
        title=meta["title"],
        section=meta["section"],
        text=document.page_content,
    )


def format_passages(passages: Sequence[Passage], start: int = 1) -> str:
    return "\n\n".join(
        f"[{number}] {p['title']} - {p['section']}\n{p['text']}"
        for number, p in enumerate(passages, start)
    )


def cited_numbers(answer: str, passage_count: int) -> list[int]:
    numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return sorted(n for n in numbers if 1 <= n <= passage_count)


def remove_invalid_citations(answer: str, passage_count: int) -> str:
    def keep(match: re.Match[str]) -> str:
        return match.group() if 1 <= int(match.group(1)) <= passage_count else ""

    return re.sub(r" ?\[(\d+)\]", keep, answer).strip()


def message_text(message: AnyMessage) -> str:
    # Some providers return a list of content blocks; `.text` joins them.
    return str(message.text).strip()


def build_graph(
    model: BaseChatModel,
    retriever: BaseRetriever,
    tools: Sequence[BaseTool] = (),
    *,
    max_rewrites: int = 1,
    max_tool_rounds: int = 5,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    @tool(response_format="content_and_artifact")
    async def search_documents(query: str) -> tuple[str, list[Passage]]:
        """Search Aurelis product monographs, company policies and market access documents."""
        passages = [to_passage(d) for d in await retriever.ainvoke(query)]
        return format_passages(passages) or "No passages found.", passages

    toolbox = {t.name: t for t in [*tools, search_documents]}
    model_with_tools = model.bind_tools(list(toolbox.values()))

    async def route(state: State) -> State:
        history = state["messages"][-HISTORY_MESSAGES:]
        decision = await structured(model, RouteDecision).ainvoke(
            [SystemMessage(prompts.ROUTER), *history]
        )
        return State(
            route=decision.route,
            question=decision.question,
            search_query=decision.question,
            steps=[f"Routed to {decision.route}"],
        )

    async def retrieve(state: State) -> State:
        documents = await retriever.ainvoke(state["search_query"])
        step = f"Found {len(documents)} passages for: {state['search_query']}"
        return State(passages=[to_passage(d) for d in documents], steps=[*state["steps"], step])

    async def grade(state: State) -> State:
        passages = state["passages"]
        if not passages:
            return State()
        result = await structured(model, RelevantPassages).ainvoke(
            [
                SystemMessage(prompts.GRADER),
                HumanMessage(f"Question: {state['question']}\n\n{format_passages(passages)}"),
            ]
        )
        keep = {n for n in result.passage_numbers if 1 <= n <= len(passages)}
        kept = [p for n, p in enumerate(passages, 1) if n in keep]
        return State(passages=kept, steps=[*state["steps"], f"Kept {len(kept)} relevant passages"])

    async def rewrite(state: State) -> State:
        result = await structured(model, SearchQuery).ainvoke(
            [SystemMessage(prompts.REWRITER), HumanMessage(state["question"])]
        )
        return State(
            search_query=result.query,
            rewrites=state["rewrites"] + 1,
            steps=[*state["steps"], "Rewrote the search query"],
        )

    async def generate(state: State) -> State:
        request = f"Question: {state['question']}\n\n{format_passages(state['passages'])}"
        if state["feedback"]:
            request += f"\n\nYour previous answer had a problem. {state['feedback']}"
        reply = await model.ainvoke([SystemMessage(prompts.ANSWER), HumanMessage(request)])
        return State(draft=message_text(reply), steps=[*state["steps"], "Wrote an answer"])

    async def agent(state: State) -> State:
        scratchpad = list(state["scratchpad"]) or [HumanMessage(state["question"])]
        if state["feedback"]:
            scratchpad.append(HumanMessage(f"Correct your answer. {state['feedback']}"))
        # Once the limit is reached the model gets no tools, so it has to answer with what it has.
        chat = model_with_tools if state["tool_rounds"] < max_tool_rounds else model
        reply = await chat.ainvoke([SystemMessage(prompts.TOOL_AGENT), *scratchpad])
        return State(scratchpad=[*scratchpad, reply], draft=message_text(reply), feedback="")

    async def call_tool(call: dict[str, Any]) -> ToolMessage:
        """A failed call becomes a message, so the model can correct itself."""
        if call["name"] not in toolbox:
            text = f"Unknown tool. Available: {', '.join(toolbox)}."
            return ToolMessage(text, tool_call_id=call["id"], status="error")
        try:
            return await toolbox[call["name"]].ainvoke({**call, "type": "tool_call"})
        except Exception as exc:
            return ToolMessage(f"Error: {exc}", tool_call_id=call["id"], status="error")

    async def run_tools(state: State) -> State:
        calls = state["scratchpad"][-1].tool_calls
        results = await asyncio.gather(*(call_tool(call) for call in calls))
        passages, records = list(state["passages"]), list(state["tool_calls"])
        messages = []
        for call, result in zip(calls, results, strict=True):
            output = message_text(result)[:MAX_TOOL_OUTPUT_CHARS]
            if call["name"] == search_documents.name and result.artifact:
                # Continue the numbering so citations stay unique across several searches.
                output = format_passages(result.artifact, start=len(passages) + 1)
                passages.extend(result.artifact)
            ok = result.status != "error"
            records.append(ToolCall(name=call["name"], args=call["args"], output=output, ok=ok))
            messages.append(ToolMessage(output, tool_call_id=call["id"], status=result.status))
        names = ", ".join(call["name"] for call in calls)
        return State(
            scratchpad=[*state["scratchpad"], *messages],
            passages=passages,
            tool_calls=records,
            tool_rounds=state["tool_rounds"] + 1,
            steps=[*state["steps"], f"Used {names}"],
        )

    async def verify(state: State) -> State:
        """Check the draft before anyone sees it."""
        draft = state["draft"]
        uses_documents = state["route"] == "documents"
        problem = ""
        if not draft:
            problem = "The answer was empty."
        elif uses_documents and not cited_numbers(draft, len(state["passages"])):
            problem = "Cite the passages you used, like [1]."
        elif not state["passages"] and not state["tool_calls"]:
            problem = "The answer used no tool. Get the facts from a tool."
        else:
            calls = [
                f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)}) returned: {c['output']}"
                for c in state["tool_calls"]
                if c["name"] != search_documents.name
            ]
            evidence = "\n\n".join([format_passages(state["passages"]), *calls])
            verdict = await structured(model, Verdict).ainvoke(
                [
                    SystemMessage(prompts.VERIFIER),
                    HumanMessage(
                        f"Question: {state['question']}\n\nEvidence:\n{evidence}\n\n"
                        f"Answer:\n{draft}"
                    ),
                ]
            )
            if not verdict.grounded:
                claims = "; ".join(verdict.unsupported_claims) or "unspecified"
                problem = f"These claims are not supported by the evidence: {claims}"
        if not problem:
            return State(feedback="", steps=[*state["steps"], "Checked the answer: supported"])
        steps = [*state["steps"], f"Checked the answer: {problem}"]
        if state["retried"]:
            return State(feedback="", status="not_found", steps=steps)
        return State(feedback=problem, retried=True, steps=steps)

    async def finish(state: State) -> State:
        status = state["status"]
        if state["route"] == "out_of_scope":
            status, answer = "out_of_scope", OUT_OF_SCOPE
        elif status == "not_found" or not state["draft"]:
            status, answer = "not_found", NOT_FOUND
        else:
            answer = remove_invalid_citations(state["draft"], len(state["passages"]))
        return State(messages=[AIMessage(answer)], draft=answer, status=status)

    def after_route(state: State) -> str:
        return {"documents": "retrieve", "tools": "agent", "out_of_scope": "finish"}[state["route"]]

    def after_grade(state: State) -> str:
        if state["passages"]:
            return "generate"
        return "rewrite" if state["rewrites"] < max_rewrites else "finish"

    def after_agent(state: State) -> str:
        return "run_tools" if state["scratchpad"][-1].tool_calls else "verify"

    def after_verify(state: State) -> str:
        if not state["feedback"]:
            return "finish"
        return "generate" if state["route"] == "documents" else "agent"

    graph = StateGraph(State)
    for node in (route, retrieve, grade, rewrite, generate, agent, run_tools, verify, finish):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", after_route, ["retrieve", "agent", "finish"])
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "finish"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("agent", after_agent, ["run_tools", "verify"])
    graph.add_edge("run_tools", "agent")
    graph.add_conditional_edges("verify", after_verify, ["finish", "generate", "agent"])
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)
