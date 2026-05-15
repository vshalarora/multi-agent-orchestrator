import json, logging
from dataclasses import dataclass
from openai import OpenAI
from config import GROQ_API_KEY, GROQ_BASE_URL, GROQ_MODEL, KNOWN_USERS
from agents import github_agent, linear_agent

logger = logging.getLogger(__name__)

client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)

@dataclass
class ScopeCheckResult:
    in_scope: bool = False

def scope_check_node(query: str) -> bool:
    PROMPT = f"""
    Decide if the query is related to actions performable on GitHub or Linear for known users.
        - GitHub actions: pull requests, issues, repositories, stars
        - Linear actions: issues, projects, teams

    Known users: {KNOWN_USERS}

    If the query is NOT related to any of the above actions for GitHub or Linear → 
    Always respond with ONLY this JSON. No markdown, no extra text:

    {{
        "in_scope": true | false,   
    }}
    """

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": query},
        ],
        temperature=0,      # deterministic routing
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    data = json.loads(raw)

    return ScopeCheckResult(in_scope=data.get("in_scope", False))


@dataclass
class QueryInfo:
    platform: str | None = None
    user: str | None = None
    intent: str | None = None
    missing_info: str | None = None
    reasoning: str | None = None

# Info extraction
def info_extractor_node(query: str) -> QueryInfo: 
    """
    Analyze `query` and return a QueryInfo.
    Calls the LLM and parses the structured JSON response.
    """
    # logger.info(f"[ORCHESTRATOR] Routing query: {query!r}")

    PROMPT = f"""Can you determine ALL THREE of the following from the query alone?
        - Platform: github or linear
        - User: one of {KNOWN_USERS}
        - Intent: what the user wants

        Extract:
        - platform: "github" or "linear"
        - user: one of {KNOWN_USERS} (lowercase)
        - intent:
            GitHub → "open_prs" | "issues" | "repos" | "stars"
            Linear → "issues" | "projects" | "teams"

        In "missing_info", list every field that is unclear or absent.
        If the intent is "issues" and the platform is ambiguous, that's still in-scope but requires clarification since both GitHub and Linear have "issues".
        Do NOT infer or assume missing fields from the phrasing.
        The user will be told to re-enter a complete prompt from scratch.


    Always respond with ONLY this JSON. No markdown, no extra text:

    {{
    "platform": "github" | "linear" | null,  null if not in ambiguous/absent
    "user": "<name>" | null, <-- keep/convert first letter of the name provided in query to uppercase
    "intent": "<intent>" | null,
    "missing_info": "<what is unclear>" | null,
    "reasoning": "<one sentence>"
    }}"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": query},
        ],
        temperature=0,      # deterministic routing
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    data = json.loads(raw)

    # print(f"\n[ORCHESTRATOR] Raw LLM response:\n{raw}\n")
    # print("=" * 60)

    query_info = QueryInfo(
        platform=data.get("platform"),
        user=data.get("user"),
        intent=data.get("intent"),
        missing_info=data.get("missing_info"),
        reasoning=data.get("reasoning", ""),
    )

    logger.info(
        f"[ORCHESTRATOR] Extracted info: "
        f"platform={query_info.platform!r}  "
        f"user={query_info.user!r}  intent={query_info.intent!r}  "
        f"missing_info={query_info.missing_info!r}  "
        f"reason={query_info.reasoning!r}"
    )

    return query_info

def clarification_node(missing_info: str) -> str:
    return f"I can answer your query but the information about {missing_info} is missing. Please provide a complete prompt with all the necessary information."


def delegate_node(platform: str, intent: str, user: str):
    # print(f"\n[ORCHESTRATOR] Delegating to {state.platform} agent with intent={state.intent!r} and user={state.user!r}\n")
    # This is where you'd normally call the appropriate agent based on platform.
    # For this demo, we'll just return a string indicating what would happen.
    if platform == "github":
        github_agent.run(intent, user)
    else:
        linear_agent.run(intent, user)