# StackGen Multi-Agent System

A multi-agent orchestration system that routes natural language queries to GitHub or Linear platform agents. Built with LangGraph and powered by Groq (Llama 3.3 70B).

## Architecture

![Workflow Diagram](workflow.jpg)

> **Note:** Copy `MAS Stackgen Workflow.jpg` from your desktop to this directory and name it `workflow.jpg` to embed the handwritten diagram above.

The system uses a **LangGraph StateGraph** with 6 nodes:

Link to hand-drawn workflow diagram: https://drive.google.com/file/d/18PUI8v9psbX9jAdjfIQZ75kDcOBcG191/view?usp=sharing

```
User Query
     │
     ▼
┌─────────────────────────────── Orchestrator ────────────────────────────────┐
│                                                                              │
│   [scope_check] ──(out of scope)──► END ("I cannot answer this")            │
│         │                                                                    │
│    (in scope)                                                                │
│         │                                                                    │
│         ▼                                                                    │
│   [extract_info]  ──(missing_info != None)──► [clarification] ──► END       │
│         │                                                                    │
│    (missing_info = None)                                                     │
│         │                                                                    │
│         ▼                                                                    │
│      [delegate]                                                              │
│       /      \                                                               │
└──────/────────\─────────────────────────────────────────────────────────────┘
       │          │
       ▼          ▼
   [github]    [linear]
       │          │
       └────┬─────┘
            ▼
           END
```

### Node Responsibilities

| Node | Type | What it does |
|---|---|---|
| `scope_check` | LLM call | Binary check: is query GitHub/Linear related? |
| `extract_info` | LLM call | Extracts platform, user, intent; lists missing fields |
| `clarification` | Pure Python | Tells user exactly what information is missing |
| `delegate` | Router | Passthrough — conditional edge picks correct platform agent |
| `github` | API call | Dispatches to GitHub tools based on intent |
| `linear` | API call | Dispatches to Linear tools based on intent |

### Supported Queries

| Platform | Intent | Example query |
|---|---|---|
| GitHub | `open_prs` | "Show me Vishal's open pull requests" |
| GitHub | `issues` | "What issues are assigned to Ashish on GitHub?" |
| GitHub | `repos` | "List Vishal's repositories" |
| GitHub | `stars` | "How many stars does Ashish have?" |
| Linear | `issues` | "What Linear issues are assigned to Vishal?" |
| Linear | `projects` | "What projects is Ashish part of?" |
| Linear | `teams` | "Which teams does Vishal belong to?" |

---

## Project Structure

```
stackgen-multiagent-assignment/
├── main.py                  # CLI entry point
├── config.py                # User registry + Groq config
├── requirements.txt
├── .env.example             # Template for environment variables
├── workflow.jpg             # Architecture diagram
│
├── agents/
│   ├── graph.py             # LangGraph StateGraph definition
│   ├── orchestrator.py      # Node functions: scope_check, extract_info, clarification, delegate
│   ├── github_agent.py      # GitHub intent dispatcher
│   └── linear_agent.py      # Linear intent dispatcher
│
├── tools/
│   ├── github_tools.py      # PyGithub wrappers: PRs, issues, repos, stars
│   └── linear_tools.py      # Linear GraphQL wrappers: issues, projects, teams
│
└── tests/
    └── test_agents.py       # Unit tests (fully mocked, no API keys needed)
```

---

## Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd stackgen-multiagent-assignment
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your real credentials:

```env
# GitHub personal access tokens
# Required scopes: repo (read)
GITHUB_TOKEN_USER1=ghp_...
GITHUB_USERNAME_USER1=your-github-username

GITHUB_TOKEN_USER2=ghp_...
GITHUB_USERNAME_USER2=second-github-username

# Linear API keys
# Get from: Linear → Settings → API → Personal API keys
LINEAR_API_KEY_USER1=lin_api_...
LINEAR_API_KEY_USER2=lin_api_...

# Groq API key
# Get from: https://console.groq.com/keys
GROQ_API_KEY=gsk_...
```

> **GitHub Token Scopes:** Go to GitHub → Settings → Developer settings → Personal access tokens → Create token with `repo` scope (read-only is sufficient).
>
> **Linear API Key:** Go to Linear app → Settings → API → Create a Personal API Key.
>
> **Groq API Key:** Sign up at [console.groq.com](https://console.groq.com) and generate a key (free tier available).

### 5. Register users in config.py

The user registry in `config.py` maps display names to credentials:

```python
USERS = {
    "github": {
        "Vishal": {"token": os.getenv("GITHUB_TOKEN_USER1"), "username": os.getenv("GITHUB_USERNAME_USER1")},
        "Ashish": {"token": os.getenv("GITHUB_TOKEN_USER2"), "username": os.getenv("GITHUB_USERNAME_USER2")},
    },
    "linear": {
        "Vishal": {"api_key": os.getenv("LINEAR_API_KEY_USER1")},
        "Ashish": {"api_key": os.getenv("LINEAR_API_KEY_USER2")},
    },
}
```

To **add a new user**, add an entry here and a corresponding env var — nothing else needs to change.

---

## Running

```bash
python main.py
```

Example session:

```
============================================================
  StackGen Multi-Agent System
  Supported: GitHub & Linear queries for Vishal and Ashish
  Type 'exit' or 'quit' to stop.
============================================================

You: Show me Vishal's open pull requests on GitHub
Assistant: Vishal has 2 open pull request(s):
  1. [vishal/project #14] Fix authentication bug (https://github.com/...)
  2. [vishal/api #7] Add rate limiting (https://github.com/...)

You: What's the weather today?
Assistant: I cannot answer this question.

You: What are Vishal's issues?
Assistant: I can answer your query but the following information is missing: platform.
Please re-enter your complete query specifying the platform (GitHub or Linear),
the user (Vishal or Ashish), and what you want.
```

---

## Running Tests

No API keys needed — all external calls are mocked.

```bash
pytest tests/ -v
```

Expected output:

```
tests/test_agents.py::TestScopeCheckNode::test_in_scope_github_query        PASSED
tests/test_agents.py::TestScopeCheckNode::test_out_of_scope_query           PASSED
tests/test_agents.py::TestScopeCheckNode::test_in_scope_linear_query        PASSED
tests/test_agents.py::TestInfoExtractorNode::test_full_extraction            PASSED
tests/test_agents.py::TestInfoExtractorNode::test_missing_user               PASSED
tests/test_agents.py::TestInfoExtractorNode::test_ambiguous_issues_platform  PASSED
tests/test_agents.py::TestClarificationNode::test_clarification_message_...  PASSED
...
```

---

## Design Decisions

### Why LangGraph?
Each concern (scope check, extraction, clarification, delegation) is an isolated node. This makes individual nodes independently testable, replaceable (e.g., swap LLM for rule-based scope check), and observable via LangGraph's tracing tools.

### Why two separate LLM calls?
The scope check is intentionally a cheap binary call — if out of scope, the second (more expensive) extraction call is never made. This reduces cost and latency for out-of-scope queries.

### Why Groq?
Groq provides extremely low-latency inference for open-weight models (Llama 3.3 70B). The `response_format={"type": "json_object"}` parameter ensures deterministic, parseable JSON output from both LLM calls.

### Clarification strategy
When `missing_info` is not null, the system tells the user exactly which fields are absent and asks them to re-submit a complete query from scratch. This is stateless — each new query starts a fresh graph execution.

---

## Extending the System

### Add a new user
1. Add env vars for their credentials in `.env`
2. Add an entry in the `USERS` dict in `config.py`

### Add a new platform (e.g., Jira)
1. Create `tools/jira_tools.py` with API wrappers
2. Create `agents/jira_agent.py` with a `run(intent, user)` function
3. Add `"jira"` node in `agents/graph.py`
4. Add `"jira"` to the routing map in `add_conditional_edges` for `delegate`
5. Update the `info_extractor_node` prompt in `orchestrator.py` to include Jira intents

### Add a new intent
1. Add the tool function in the appropriate `tools/` file
2. Add an `elif intent == "new_intent":` block in the agent's `run()` function
3. Add the intent name to the orchestrator prompt so the LLM knows about it

---

## Dependencies

| Package | Purpose |
|---|---|
| `openai` | Groq client (OpenAI-compatible API) |
| `PyGithub` | GitHub REST API wrapper |
| `requests` | Linear GraphQL HTTP calls |
| `python-dotenv` | `.env` file loading |
| `langgraph` | Multi-agent graph orchestration |
| `pytest` + `pytest-mock` | Unit testing with mocks |
