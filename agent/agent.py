"""
The agentic layer: two patterns over the same pipeline, tools and memory.

Pattern 1 - RoutedRAGAgent (conditional routing)
    route_query() labels the question, then a LangChain RunnableBranch sends it
    down one of four chains:
        documents -> retrieve -> grounded prompt -> answer with [n] citations
        math      -> calculator tool -> answer phrased from the tool result
        list      -> list_documents tool -> answer phrased from the tool result
        chat      -> plain conversational answer
    Deterministic, one LLM call per answer, easy to debug on a 3B model.

Pattern 2 - ToolCallingAgent (tool calling / ReAct-style loop)
    The model itself decides which tool to call and with what arguments, via
    `llm.bind_tools(...)`. The loop below executes the calls, feeds the results
    back as ToolMessages, and stops when the model answers in plain text or the
    step budget runs out.

Both return the same AgentAnswer, so the UI does not care which one ran.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableBranch

from agent.memory import ConversationMemory
from agent.router import Route, route_query
from agent.tools import build_tools
from config import Settings, settings as default_settings
from rag.pipeline import GROUNDED_SYSTEM_PROMPT, RagPipeline, RetrievedChunk

MAX_HISTORY_CHARS = 2000


@dataclass
class AgentAnswer:
    text: str
    route: str = "documents"
    sources: List[RetrievedChunk] = field(default_factory=list)
    tool_calls: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


# --------------------------------------------------------------------- helpers
def _trim_history(memory: ConversationMemory) -> List:
    """Give the model recent turns, but never an unbounded transcript."""
    messages = memory.as_messages()
    kept, total = [], 0
    for message in reversed(messages):
        size = len(message.content or "")
        if total + size > MAX_HISTORY_CHARS:
            break
        kept.append(message)
        total += size
    return list(reversed(kept))


def _llm_text(response) -> str:
    """Extract text from an AIMessage regardless of how the provider packs it."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts).strip()
    return str(content).strip()


# ------------------------------------------------------------- pattern 1: RAG
class RoutedRAGAgent:
    """Conditional routing: one route per question, chosen before answering."""

    def __init__(
        self,
        pipeline: RagPipeline,
        settings: Settings = None,
        llm=None,
    ):
        from llm.factory import get_chat_model

        self.pipeline = pipeline
        self.settings = settings or default_settings
        self.llm = llm or get_chat_model(self.settings)
        self.tools = {tool.name: tool for tool in build_tools(pipeline)}
        self._branch = self._build_branch()

    def _build_branch(self):
        parser = StrOutputParser()

        grounded = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", GROUNDED_SYSTEM_PROMPT),
                    MessagesPlaceholder("history"),
                    ("human", "{question}"),
                ]
            )
            | self.llm
            | parser
        )

        from_tool = (
            ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are a helpful course assistant. A tool was already "
                        "run for the student. Report its result accurately and "
                        "briefly, in the same language as the question. Do not "
                        "change the numbers and do not invent anything else.\n\n"
                        "Tool result: {tool_output}",
                    ),
                    MessagesPlaceholder("history"),
                    ("human", "{question}"),
                ]
            )
            | self.llm
            | parser
        )

        chat = (
            ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are a course assistant for an AI Agents lab. Answer "
                        "briefly in the same language as the question. If the "
                        "question needs course documents, say that you can look "
                        "them up if the student adds them.",
                    ),
                    MessagesPlaceholder("history"),
                    ("human", "{question}"),
                ]
            )
            | self.llm
            | parser
        )

        # The branch: first matching condition wins, last runnable is the default.
        return RunnableBranch(
            (lambda payload: payload["route"] == Route.DOCUMENTS.value, grounded),
            (lambda payload: payload["route"] == Route.MATH.value, from_tool),
            (lambda payload: payload["route"] == Route.LIST.value, from_tool),
            chat,
        )

    def answer(self, question: str, memory: Optional[ConversationMemory] = None) -> AgentAnswer:
        memory = memory or ConversationMemory(self.settings.history_turns)
        decision = route_query(
            question,
            llm=self.llm,
            has_documents=self.pipeline.is_indexed(),
        )

        payload = {
            "question": question,
            "history": _trim_history(memory),
            "route": decision.route.value,
            "context": "",
            "tool_output": "",
        }
        sources: List[RetrievedChunk] = []
        tool_calls: List[str] = []
        notes = [f"route={decision.route.value} ({decision.decided_by}: {decision.reason})"]

        if decision.route is Route.DOCUMENTS:
            if not self.pipeline.is_indexed():
                return AgentAnswer(
                    text="No documents are indexed yet. Upload a file or index the "
                         "sample documents, then ask again.",
                    route=decision.route.value,
                    notes=notes + ["index is empty"],
                )
            sources = self.pipeline.retrieve(question)
            payload["context"] = self.pipeline.format_context(sources)
            if not sources:
                notes.append("no retrieval hits")

        elif decision.route is Route.MATH:
            expression = decision.expression or ""
            payload["tool_output"] = self.tools["calculator"].invoke(
                {"expression": expression}
            )
            tool_calls.append(f"calculator({expression!r})")

        elif decision.route is Route.LIST:
            payload["tool_output"] = self.tools["list_documents"].invoke({})
            tool_calls.append("list_documents()")

        text = self._branch.invoke(payload)
        return AgentAnswer(
            text=text.strip(),
            route=decision.route.value,
            sources=sources,
            tool_calls=tool_calls,
            notes=notes,
        )


# ------------------------------------------------------- pattern 2: tool calls
TOOL_AGENT_SYSTEM = """You are a course assistant with tools.

Rules:
- For any question about the course documents, call search_documents first and
  answer only from what it returns, citing passages as [1], [2].
- For any arithmetic, call calculator. Never compute in your head.
- For "what documents do you have", call list_documents.
- If the tools do not contain the answer, say so instead of guessing.
- Answer in the same language as the question, in a few sentences.
"""


class ToolCallingAgent:
    """Tool calling: the model chooses the tool, this loop executes it."""

    def __init__(
        self,
        pipeline: RagPipeline,
        settings: Settings = None,
        llm=None,
        max_steps: Optional[int] = None,
    ):
        from llm.factory import get_chat_model

        self.pipeline = pipeline
        self.settings = settings or default_settings
        self.llm = llm or get_chat_model(self.settings)
        self.tools = build_tools(pipeline)
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        self.max_steps = max_steps or self.settings.max_agent_steps
        try:
            self.llm_with_tools = self.llm.bind_tools(self.tools)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "The configured model does not support tool calling. "
                "Use the 'auto routing' mode, or pick a model with tool support "
                "(qwen2.5:3b and up do support it)."
            ) from exc

    def answer(self, question: str, memory: Optional[ConversationMemory] = None) -> AgentAnswer:
        memory = memory or ConversationMemory(self.settings.history_turns)
        messages = [
            SystemMessage(content=TOOL_AGENT_SYSTEM),
            *_trim_history(memory),
            HumanMessage(content=question),
        ]

        tool_calls: List[str] = []
        sources: List[RetrievedChunk] = []
        last_text = ""

        for _step in range(self.max_steps):
            response = self.llm_with_tools.invoke(messages)
            messages.append(response)

            calls = getattr(response, "tool_calls", None) or []
            if not calls:
                last_text = _llm_text(response)
                break

            for call in calls:
                name = call.get("name", "")
                args = call.get("args", {}) or {}
                tool = self.tools_by_name.get(name)
                if tool is None:
                    result = f"Unknown tool {name!r}. Available: {list(self.tools_by_name)}"
                else:
                    try:
                        result = tool.invoke(args)
                    except Exception as exc:  # noqa: BLE001
                        result = f"Tool {name!r} failed: {exc}"
                tool_calls.append(f"{name}({args})")
                messages.append(
                    ToolMessage(content=str(result), tool_call_id=call.get("id", name))
                )
                if name == "search_documents" and args.get("query"):
                    found = self.pipeline.retrieve(args["query"])
                    for chunk in found:
                        if all(chunk.text != s.text for s in sources):
                            chunk.index = len(sources) + 1
                            sources.append(chunk)

        if not last_text:
            # The model used its whole step budget without writing an answer:
            # ask once more, this time without tools, to force plain text.
            final = self.llm.invoke(messages)
            last_text = _llm_text(final) or (
                "The agent stopped without producing an answer. Try rephrasing, "
                "or switch to auto routing mode."
            )

        return AgentAnswer(
            text=last_text.strip(),
            route="tool-calling",
            sources=sources,
            tool_calls=tool_calls,
            notes=[f"steps_used={len(tool_calls)}/{self.max_steps}"],
        )


# ------------------------------------------------------------------- factory
def build_agent(mode: str, pipeline: RagPipeline, settings: Settings = None):
    """`mode` is "auto" (conditional routing) or "tools" (tool-calling loop)."""
    settings = settings or default_settings
    if mode == "tools":
        return ToolCallingAgent(pipeline, settings)
    return RoutedRAGAgent(pipeline, settings)
