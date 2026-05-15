"""
LangGraph orchestration graph.

Nodes:
  scope_check   → checks if query is GitHub/Linear related
  extract_info  → extracts platform, user, intent; lists missing fields
  clarification → tells user what info is missing
  delegate      → routing node: picks github_agent or linear_agent
  github_agent  → calls GitHub tools based on intent
  linear_agent  → calls Linear tools based on intent

Conditional edges:
  scope_check  → "extract_info" if in_scope, else END
  extract_info → "clarification" if missing_info, else "delegate"
  delegate     → "github_agent" or "linear_agent" based on platform
"""

from typing import TypedDict
from langgraph.graph import StateGraph, END
from agents.orchestrator import scope_check_node, info_extractor_node, clarification_node
from agents import github_agent, linear_agent


# ---------------------------------------------------------------------------
# Shared state — flows through every node
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    query: str
    in_scope: bool | None
    platform: str | None
    user: str | None
    intent: str | None
    missing_info: str | None
    reasoning: str | None
    response: str | None


# ---------------------------------------------------------------------------
# Node wrappers
# ---------------------------------------------------------------------------

def _scope_check(state: AgentState) -> dict:
    result = scope_check_node(state["query"])
    if not result.in_scope:
        return {"in_scope": False, "response": "I cannot answer this question."}
    return {"in_scope": True}


def _extract_info(state: AgentState) -> dict:
    result = info_extractor_node(state["query"])
    return {
        "platform":     result.platform,
        "user":         result.user,
        "intent":       result.intent,
        "missing_info": result.missing_info,
        "reasoning":    result.reasoning,
    }


def _clarification(state: AgentState) -> dict:
    from agents.orchestrator import clarification_node
    msg = clarification_node(state["missing_info"])
    return {"response": msg}


def _delegate(state: AgentState) -> dict:
    """Pure routing node — no logic, just lets the conditional edge choose next node."""
    return {}   # state is already populated; routing is done in _route_after_delegate


def _github_agent(state: AgentState) -> dict:
    result = github_agent.run(intent=state["intent"], user=state["user"])
    return {"response": result}


def _linear_agent(state: AgentState) -> dict:
    result = linear_agent.run(intent=state["intent"], user=state["user"])
    return {"response": result}


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------

def _route_after_scope(state: AgentState) -> str:
    return "extract_info" if state["in_scope"] else END


def _route_after_extract(state: AgentState) -> str:
    return "clarification" if state["missing_info"] else "delegate"


def _route_after_delegate(state: AgentState) -> str:
    """Route to the platform agent based on extracted platform."""
    platform = state["platform"]
    if platform is None:
        raise ValueError("platform is None at delegate node — this should not happen.")
    return platform   # "github" or "linear" → matched to node names in the mapping dict


# ---------------------------------------------------------------------------
# Build and compile the graph
# ---------------------------------------------------------------------------

_builder = StateGraph(AgentState)

_builder.add_node("scope_check",   _scope_check)
_builder.add_node("extract_info",  _extract_info)
_builder.add_node("clarification", _clarification)
_builder.add_node("delegate",      _delegate)
_builder.add_node("github",        _github_agent)
_builder.add_node("linear",        _linear_agent)

_builder.set_entry_point("scope_check")

_builder.add_conditional_edges("scope_check",  _route_after_scope)
_builder.add_conditional_edges("extract_info", _route_after_extract)
_builder.add_conditional_edges(
    "delegate",
    _route_after_delegate,
    {"github": "github", "linear": "linear"},   # explicit mapping: platform value → node name
)

_builder.add_edge("clarification", END)
_builder.add_edge("github",        END)
_builder.add_edge("linear",        END)

app = _builder.compile()
