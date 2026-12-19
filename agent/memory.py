"""
Conversation memory.

Kept deliberately simple and inspectable: a list of turns, trimmed to the last
N turns before each call. That is enough for a course demo and it makes the
"what exactly does the model see?" question easy to answer out loud.

(Streamlit keeps one instance per browser session in st.session_state, so a
page refresh does not lose the conversation but a new tab starts clean.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


@dataclass
class ConversationMemory:
    max_turns: int = 6
    turns: List[Dict[str, str]] = field(default_factory=list)

    def add_user(self, text: str) -> None:
        self.turns.append({"role": "user", "content": text})
        self._trim()

    def add_ai(self, text: str) -> None:
        self.turns.append({"role": "assistant", "content": text})
        self._trim()

    def _trim(self) -> None:
        # A "turn" is one message here, so keep 2 * max_turns messages.
        limit = max(1, self.max_turns) * 2
        if len(self.turns) > limit:
            self.turns = self.turns[-limit:]

    def as_messages(self) -> List[BaseMessage]:
        """LangChain message objects, for prompts with a MessagesPlaceholder."""
        messages: List[BaseMessage] = []
        for turn in self.turns:
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AIMessage(content=turn["content"]))
        return messages

    def as_text(self) -> str:
        """Plain-text transcript, for prompts that take a single string."""
        if not self.turns:
            return "(no previous conversation)"
        lines = []
        for turn in self.turns:
            speaker = "Student" if turn["role"] == "user" else "Assistant"
            lines.append(f"{speaker}: {turn['content']}")
        return "\n".join(lines)

    def clear(self) -> None:
        self.turns.clear()

    def __len__(self) -> int:
        return len(self.turns)
