"""The CaMAI LangGraph agent.

    START -> load_profile -> agent --(tool calls)--> tools -> load_profile -> agent ...
                               \\--(final answer)--> END

`load_profile` re-reads the persistent profile from SQL before every model call,
so facts saved by `update_user_profile` are visible on the very next step.
Conversation history is checkpointed per `thread_id`.
"""

from __future__ import annotations

import sqlite3
import uuid
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from sqlalchemy.orm import Session, sessionmaker

from camai.agent.prompts import SYSTEM_PROMPT, WRAP_UP_PROMPT
from camai.agent.tools import build_tools
from camai.config import Settings
from camai.db import session_scope
from camai.llm import LLMRouter, provider_of
from camai.schemas import ChatResponse, ChatTurn
from camai.services import profiles


class AgentState(MessagesState):
    user_id: int
    profile_context: str
    steps: int


class ThreadOwnershipError(PermissionError):
    pass


def open_checkpointer(path: str | None) -> BaseCheckpointSaver:
    """SQLite-backed conversation memory, or in-memory when `path` is None."""
    if path is None:
        return InMemorySaver()
    conn = sqlite3.connect(path, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


class CareerAgent:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        llm: LLMRouter,
        settings: Settings,
        checkpointer: BaseCheckpointSaver,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.tools = build_tools(session_factory, llm, settings)
        self.model = llm.with_tools(self.tools)
        self.graph = self._build(checkpointer)

    # --- graph -----------------------------------------------------------

    def _load_profile(self, state: AgentState) -> dict[str, Any]:
        with session_scope(self.session_factory) as session:
            user = profiles.get_user(session, state["user_id"])
            summary = profiles.profile_summary(profiles.profile_out(user.profile), user.name)
        return {"profile_context": summary}

    def _agent(self, state: AgentState) -> dict[str, Any]:
        steps = state.get("steps", 0) + 1
        messages = [
            SystemMessage(SYSTEM_PROMPT.format(profile=state["profile_context"])),
            *state["messages"],
        ]
        if steps > self.settings.max_agent_steps:
            # Out of budget: ask for a final answer and drop any further tool calls.
            response = self.model.invoke([*messages, HumanMessage(WRAP_UP_PROMPT)])
            if response.tool_calls:
                response = AIMessage(content=response.text, id=response.id)
        else:
            response = self.model.invoke(messages)
        return {"messages": [response], "steps": steps}

    def _build(self, checkpointer: BaseCheckpointSaver):
        graph = StateGraph(AgentState)
        graph.add_node("load_profile", self._load_profile)
        graph.add_node("agent", self._agent)
        graph.add_node("tools", ToolNode(self.tools))
        graph.add_edge(START, "load_profile")
        graph.add_edge("load_profile", "agent")
        graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
        graph.add_edge("tools", "load_profile")
        return graph.compile(checkpointer=checkpointer)

    # --- public API ------------------------------------------------------

    @staticmethod
    def new_thread_id(user_id: int) -> str:
        return f"user-{user_id}-{uuid.uuid4().hex[:12]}"

    @staticmethod
    def _check_owner(user_id: int, thread_id: str) -> None:
        if not thread_id.startswith(f"user-{user_id}-"):
            raise ThreadOwnershipError("This conversation belongs to a different user")

    def chat(self, user_id: int, message: str, thread_id: str | None = None) -> ChatResponse:
        with session_scope(self.session_factory) as session:
            profiles.get_user(session, user_id)  # raises UserNotFoundError
        thread_id = thread_id or self.new_thread_id(user_id)
        self._check_owner(user_id, thread_id)

        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 100}
        before = len(self.graph.get_state(config).values.get("messages", []))
        result = self.graph.invoke(
            {"messages": [HumanMessage(message)], "user_id": user_id, "steps": 0}, config
        )
        new_messages = result["messages"][before:]
        tools_used = [m.name for m in new_messages if isinstance(m, ToolMessage) and m.name]
        providers = [provider_of(m) for m in new_messages if isinstance(m, AIMessage)]
        return ChatResponse(
            thread_id=thread_id,
            reply=result["messages"][-1].text,
            tools_used=list(dict.fromkeys(tools_used)),
            providers_used=list(dict.fromkeys(p for p in providers if p)),
        )

    def history(self, user_id: int, thread_id: str) -> list[ChatTurn]:
        self._check_owner(user_id, thread_id)
        state = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        turns: list[ChatTurn] = []
        for msg in state.values.get("messages", []):
            if isinstance(msg, HumanMessage):
                turns.append(ChatTurn(role="user", content=msg.text))
            elif isinstance(msg, ToolMessage):
                turns.append(ChatTurn(role="tool", content=msg.text, name=msg.name))
            elif isinstance(msg, AIMessage) and msg.text:
                turns.append(ChatTurn(role="assistant", content=msg.text))
        return turns
