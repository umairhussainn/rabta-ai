"""
A minimal fake chat model that supports bind_tools(), for testing
the agent graph's tool-calling loop without a real LLM.

GenericFakeChatModel (from langchain_core) doesn't implement
bind_tools, which the modern create_agent requires — so we need this
small custom double instead. It just returns scripted messages in
order, ignoring what tools it was bound to (the test controls which
tool calls are scripted directly).
"""
from typing import Any, Iterator, List, Optional
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeToolCallingLLM(BaseChatModel):
    """Returns each message in `responses` in order, one per call to _generate."""

    responses: List[BaseMessage]
    _call_index: int = 0

    def __init__(self, responses: List[BaseMessage], **kwargs: Any):
        super().__init__(responses=responses, **kwargs)
        object.__setattr__(self, "_call_index", 0)

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling-llm"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolCallingLLM":
        # Real models use this to register available tools. Our fake
        # doesn't need the tool schemas — the test script already
        # decides exactly which tool calls to emit and when.
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._call_index >= len(self.responses):
            raise IndexError("FakeToolCallingLLM ran out of scripted responses.")
        response = self.responses[self._call_index]
        object.__setattr__(self, "_call_index", self._call_index + 1)
        return ChatResult(generations=[ChatGeneration(message=response)])
