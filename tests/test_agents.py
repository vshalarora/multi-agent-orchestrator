"""
Unit tests for the StackGen Multi-Agent System.

Tests are fully mocked — no real API keys or network calls needed.
Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch
from dataclasses import dataclass


# ─────────────────────────────────────────────────────────────────────────────
# Helpers / fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    """Inject dummy env vars so config.py doesn't raise on import."""
    monkeypatch.setenv("GROQ_API_KEY",          "test-groq-key")
    monkeypatch.setenv("GITHUB_TOKEN_USER1",    "ghp_test1")
    monkeypatch.setenv("GITHUB_USERNAME_USER1", "vishal-test")
    monkeypatch.setenv("GITHUB_TOKEN_USER2",    "ghp_test2")
    monkeypatch.setenv("GITHUB_USERNAME_USER2", "ashish-test")
    monkeypatch.setenv("LINEAR_API_KEY_USER1",  "lin_test1")
    monkeypatch.setenv("LINEAR_API_KEY_USER2",  "lin_test2")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Orchestrator — scope_check_node
# ─────────────────────────────────────────────────────────────────────────────

class TestScopeCheckNode:

    def _make_llm_response(self, in_scope: bool):
        """Build a mock OpenAI response object."""
        import json
        mock_msg = MagicMock()
        mock_msg.content = json.dumps({"in_scope": in_scope})
        mock_choice = MagicMock()
        mock_choice.message = mock_msg
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        return mock_resp

    @patch("agents.orchestrator.client")
    def test_in_scope_github_query(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response(True)
        from agents.orchestrator import scope_check_node
        result = scope_check_node("Show me Vishal's open pull requests")
        assert result.in_scope is True

    @patch("agents.orchestrator.client")
    def test_out_of_scope_query(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response(False)
        from agents.orchestrator import scope_check_node
        result = scope_check_node("What is the weather today?")
        assert result.in_scope is False

    @patch("agents.orchestrator.client")
    def test_in_scope_linear_query(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response(True)
        from agents.orchestrator import scope_check_node
        result = scope_check_node("What issues are assigned to Ashish in Linear?")
        assert result.in_scope is True


# ─────────────────────────────────────────────────────────────────────────────
# 2. Orchestrator — info_extractor_node
# ─────────────────────────────────────────────────────────────────────────────

class TestInfoExtractorNode:

    def _make_llm_response(self, payload: dict):
        import json
        mock_msg = MagicMock()
        mock_msg.content = json.dumps(payload)
        mock_choice = MagicMock()
        mock_choice.message = mock_msg
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        return mock_resp

    @patch("agents.orchestrator.client")
    def test_full_extraction(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response({
            "platform": "github", "user": "Vishal",
            "intent": "open_prs", "missing_info": None, "reasoning": "Clear query"
        })
        from agents.orchestrator import info_extractor_node
        result = info_extractor_node("Show me Vishal's open PRs on GitHub")
        assert result.platform == "github"
        assert result.user == "Vishal"
        assert result.intent == "open_prs"
        assert result.missing_info is None

    @patch("agents.orchestrator.client")
    def test_missing_user(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response({
            "platform": "github", "user": None,
            "intent": "open_prs", "missing_info": "user", "reasoning": "No user named"
        })
        from agents.orchestrator import info_extractor_node
        result = info_extractor_node("Show me open pull requests on GitHub")
        assert result.user is None
        assert result.missing_info == "user"

    @patch("agents.orchestrator.client")
    def test_ambiguous_issues_platform(self, mock_client):
        mock_client.chat.completions.create.return_value = self._make_llm_response({
            "platform": None, "user": "Vishal",
            "intent": "issues", "missing_info": "platform",
            "reasoning": "Both GitHub and Linear have issues"
        })
        from agents.orchestrator import info_extractor_node
        result = info_extractor_node("What are Vishal's issues?")
        assert result.platform is None
        assert "platform" in result.missing_info


# ─────────────────────────────────────────────────────────────────────────────
# 3. Orchestrator — clarification_node
# ─────────────────────────────────────────────────────────────────────────────

class TestClarificationNode:

    def test_clarification_message_contains_missing_field(self):
        from agents.orchestrator import clarification_node
        msg = clarification_node("user")
        assert "user" in msg.lower()

    def test_clarification_message_is_string(self):
        from agents.orchestrator import clarification_node
        result = clarification_node("platform, user")
        assert isinstance(result, str)
        assert len(result) > 0


# ─────────────────────────────────────────────────────────────────────────────
# 4. GitHub Agent — run()
# ─────────────────────────────────────────────────────────────────────────────

class TestGithubAgent:

    @patch("agents.github_agent.get_open_prs")
    def test_open_prs_returned(self, mock_get_prs):
        mock_get_prs.return_value = [
            {"title": "Fix login bug", "number": 42, "repo": "vishal/app", "url": "http://gh.com/42"}
        ]
        from agents.github_agent import run
        result = run(user="Vishal", intent="open_prs")
        assert "Fix login bug" in result
        assert "#42" in result

    @patch("agents.github_agent.get_open_prs")
    def test_no_open_prs(self, mock_get_prs):
        mock_get_prs.return_value = []
        from agents.github_agent import run
        result = run(user="Vishal", intent="open_prs")
        assert "no open pull requests" in result.lower()

    @patch("agents.github_agent.get_stars")
    def test_stars(self, mock_get_stars):
        mock_get_stars.return_value = 17
        from agents.github_agent import run
        result = run(user="Vishal", intent="stars")
        assert "17" in result

    def test_unknown_user_returns_error(self):
        from agents.github_agent import run
        result = run(user="Charlie", intent="open_prs")
        assert "don't know" in result.lower()

    def test_unknown_intent_returns_fallback(self):
        from agents.github_agent import run
        # Patch credentials to avoid KeyError
        with patch("agents.github_agent.USERS", {
            "github": {"Vishal": {"token": "t", "username": "u"}}
        }):
            with patch("agents.github_agent.get_open_prs"):
                result = run(user="Vishal", intent="unknown_intent")
                assert "not sure" in result.lower()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Linear Agent — run()
# ─────────────────────────────────────────────────────────────────────────────

class TestLinearAgent:

    @patch("agents.linear_agent.get_assigned_issues")
    def test_issues_returned(self, mock_issues):
        mock_issues.return_value = [
            {"id": "ENG-42", "title": "Fix auth", "status": "In Progress",
             "team": "Engineering", "priority": "High"}
        ]
        from agents.linear_agent import run
        result = run(intent="issues", user="Vishal")
        assert "ENG-42" in result
        assert "Fix auth" in result

    @patch("agents.linear_agent.get_assigned_issues")
    def test_no_issues(self, mock_issues):
        mock_issues.return_value = []
        from agents.linear_agent import run
        result = run(intent="issues", user="Vishal")
        assert "no open issues" in result.lower()

    def test_unknown_user(self):
        from agents.linear_agent import run
        result = run(intent="issues", user="Charlie")
        assert "don't know" in result.lower()


# ─────────────────────────────────────────────────────────────────────────────
# 6. GitHub Tools — formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestGithubTools:

    @patch("tools.github_tools.Github")
    def test_get_stars_sums_correctly(self, mock_github_cls):
        mock_repo1 = MagicMock(); mock_repo1.stargazers_count = 5
        mock_repo2 = MagicMock(); mock_repo2.stargazers_count = 12
        mock_user = MagicMock()
        mock_user.get_repos.return_value = [mock_repo1, mock_repo2]
        mock_github_cls.return_value.get_user.return_value = mock_user

        from tools.github_tools import get_stars
        total = get_stars("fake-token", "vishal")
        assert total == 17

    @patch("tools.github_tools.Github")
    def test_get_repos_maps_fields(self, mock_github_cls):
        mock_repo = MagicMock()
        mock_repo.full_name = "vishal/project"
        mock_repo.description = "My project"
        mock_repo.stargazers_count = 3
        mock_repo.language = "Python"
        mock_repo.html_url = "https://github.com/vishal/project"
        mock_user = MagicMock()
        mock_user.get_repos.return_value = [mock_repo]
        mock_github_cls.return_value.get_user.return_value = mock_user

        from tools.github_tools import get_repos
        result = get_repos("fake-token", "vishal")
        assert len(result) == 1
        assert result[0]["name"] == "vishal/project"
        assert result[0]["stars"] == 3


# ─────────────────────────────────────────────────────────────────────────────
# 7. Linear Tools — _run_query error handling
# ─────────────────────────────────────────────────────────────────────────────

class TestLinearTools:

    @patch("tools.linear_tools.requests.post")
    def test_run_query_raises_on_graphql_error(self, mock_post):
        mock_post.return_value.json.return_value = {
            "errors": [{"message": "Unauthorized"}]
        }
        mock_post.return_value.raise_for_status = MagicMock()
        from tools.linear_tools import _run_query
        with pytest.raises(ValueError, match="Linear API error"):
            _run_query("bad-key", "{ viewer { name } }")

    @patch("tools.linear_tools.requests.post")
    def test_priority_label_mapping(self, _):
        from tools.linear_tools import _priority_label
        assert _priority_label(0) == "No priority"
        assert _priority_label(1) == "Urgent"
        assert _priority_label(4) == "Low"
        assert _priority_label(99) == "Unknown"


# ─────────────────────────────────────────────────────────────────────────────
# 8. Parametrized Scope Check Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestScopeCheckParametrized:
    """Dynamic scope-check tests driven by parametrize."""

    def _make_llm_response(self, in_scope: bool):
        import json
        mock_msg = MagicMock()
        mock_msg.content = json.dumps({"in_scope": in_scope})
        mock_choice = MagicMock()
        mock_choice.message = mock_msg
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        return mock_resp

    @pytest.mark.parametrize("query, expected", [
        ("Show me Vishal's open PRs on GitHub", True),
        ("List Ashish's repos", True),
        ("What teams is Vishal on in Linear?", True),
        ("What is the weather today?", False),
        ("Tell me a joke", False),
        ("Book me a flight to Paris", False),
        ("How many stars does Vishal have?", True),
        ("What projects is Ashish part of in Linear?", True),
    ])
    @patch("agents.orchestrator.client")
    def test_scope_check_parametrized(self, mock_client, query, expected):
        mock_client.chat.completions.create.return_value = self._make_llm_response(expected)
        from agents.orchestrator import scope_check_node
        result = scope_check_node(query)
        assert result.in_scope is expected


# ─────────────────────────────────────────────────────────────────────────────
# 9. Parametrized Info Extractor Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestInfoExtractorParametrized:

    def _make_llm_response(self, payload: dict):
        import json
        mock_msg = MagicMock()
        mock_msg.content = json.dumps(payload)
        mock_choice = MagicMock()
        mock_choice.message = mock_msg
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        return mock_resp

    @pytest.mark.parametrize("query, payload, checks", [
        (
            "Show me Vishal's open PRs on GitHub",
            {"platform": "github", "user": "Vishal", "intent": "open_prs", "missing_info": None, "reasoning": "Clear"},
            {"platform": "github", "user": "Vishal", "intent": "open_prs", "missing_info": None},
        ),
        (
            "What repos does Ashish have on GitHub?",
            {"platform": "github", "user": "Ashish", "intent": "repos", "missing_info": None, "reasoning": "Clear"},
            {"platform": "github", "user": "Ashish", "intent": "repos", "missing_info": None},
        ),
        (
            "Show me Linear teams for Vishal",
            {"platform": "linear", "user": "Vishal", "intent": "teams", "missing_info": None, "reasoning": "Clear"},
            {"platform": "linear", "user": "Vishal", "intent": "teams", "missing_info": None},
        ),
        (
            "Show me open PRs",
            {"platform": "github", "user": None, "intent": "open_prs", "missing_info": "user", "reasoning": "No user"},
            {"platform": "github", "user": None, "missing_info": "user"},
        ),
        (
            "What are Vishal's issues?",
            {"platform": None, "user": "Vishal", "intent": "issues", "missing_info": "platform", "reasoning": "Ambiguous"},
            {"platform": None, "missing_info": "platform"},
        ),
        (
            "Show me stuff",
            {"platform": None, "user": None, "intent": None, "missing_info": "platform, user, intent", "reasoning": "Vague"},
            {"platform": None, "user": None, "intent": None},
        ),
    ])
    @patch("agents.orchestrator.client")
    def test_extraction_parametrized(self, mock_client, query, payload, checks):
        mock_client.chat.completions.create.return_value = self._make_llm_response(payload)
        from agents.orchestrator import info_extractor_node
        result = info_extractor_node(query)
        for key, expected_val in checks.items():
            assert getattr(result, key) == expected_val, f"Mismatch on {key}: {getattr(result, key)} != {expected_val}"


# ─────────────────────────────────────────────────────────────────────────────
# 10. Parametrized GitHub Agent Tests (all intents)
# ─────────────────────────────────────────────────────────────────────────────

class TestGithubAgentParametrized:

    @pytest.mark.parametrize("intent, mock_target, mock_return, expected_fragments", [
        (
            "open_prs",
            "agents.github_agent.get_open_prs",
            [{"title": "Add auth", "number": 10, "repo": "vishal/app", "url": "http://gh.com/10"}],
            ["Add auth", "#10"],
        ),
        (
            "open_prs",
            "agents.github_agent.get_open_prs",
            [],
            ["no open pull requests"],
        ),
        (
            "issues",
            "agents.github_agent.get_issues",
            [{"title": "Bug in login", "number": 5, "repo": "vishal/app", "url": "http://gh.com/5"}],
            ["Bug in login", "#5"],
        ),
        (
            "issues",
            "agents.github_agent.get_issues",
            [],
            ["no open issues"],
        ),
        (
            "repos",
            "agents.github_agent.get_repos",
            [{"name": "vishal/project", "description": "Cool", "stars": 10, "language": "Python", "url": "http://gh.com/p"}],
            ["vishal/project", "10"],
        ),
        (
            "repos",
            "agents.github_agent.get_repos",
            [],
            ["no public repositories"],
        ),
        (
            "stars",
            "agents.github_agent.get_stars",
            42,
            ["42"],
        ),
    ])
    def test_github_agent_intents(self, intent, mock_target, mock_return, expected_fragments):
        with patch(mock_target, return_value=mock_return):
            from agents.github_agent import run
            result = run(user="Vishal", intent=intent)
            for fragment in expected_fragments:
                assert fragment.lower() in result.lower(), f"Expected '{fragment}' in result: {result}"


# ─────────────────────────────────────────────────────────────────────────────
# 11. Parametrized Linear Agent Tests (all intents)
# ─────────────────────────────────────────────────────────────────────────────

class TestLinearAgentParametrized:

    @pytest.mark.parametrize("intent, mock_target, mock_return, expected_fragments", [
        (
            "issues",
            "agents.linear_agent.get_assigned_issues",
            [{"id": "ENG-1", "title": "Fix bug", "status": "Todo", "team": "Eng", "priority": "High"}],
            ["ENG-1", "Fix bug"],
        ),
        (
            "issues",
            "agents.linear_agent.get_assigned_issues",
            [],
            ["no open issues"],
        ),
        (
            "projects",
            "agents.linear_agent.get_projects",
            [{"name": "Project Alpha", "state": "started", "url": "https://linear.app/p/alpha"}],
            ["Project Alpha", "started"],
        ),
        (
            "projects",
            "agents.linear_agent.get_projects",
            [],
            ["not part of any"],
        ),
        (
            "teams",
            "agents.linear_agent.get_teams",
            [{"name": "Engineering", "key": "ENG"}],
            ["Engineering", "ENG"],
        ),
        (
            "teams",
            "agents.linear_agent.get_teams",
            [],
            ["doesn't belong"],
        ),
    ])
    def test_linear_agent_intents(self, intent, mock_target, mock_return, expected_fragments):
        with patch(mock_target, return_value=mock_return):
            from agents.linear_agent import run
            result = run(intent=intent, user="Vishal")
            for fragment in expected_fragments:
                assert fragment.lower() in result.lower(), f"Expected '{fragment}' in result: {result}"

    def test_linear_unknown_intent(self):
        with patch("agents.linear_agent.USERS", {
            "linear": {"Vishal": {"api_key": "k"}}
        }):
            from agents.linear_agent import run
            result = run(intent="unknown_intent", user="Vishal")
            assert "not sure" in result.lower()


# ─────────────────────────────────────────────────────────────────────────────
# 12. GitHub Tools — get_open_prs and get_issues
# ─────────────────────────────────────────────────────────────────────────────

class TestGithubToolsParametrized:

    @patch("tools.github_tools.Github")
    def test_get_open_prs_filters_by_user(self, mock_github_cls):
        mock_pr_own = MagicMock()
        mock_pr_own.user.login = "vishal"
        mock_pr_own.title = "My PR"
        mock_pr_own.number = 1
        mock_pr_own.html_url = "http://gh.com/1"
        mock_pr_own.created_at = MagicMock()
        mock_pr_own.created_at.strftime.return_value = "2025-01-01"

        mock_pr_other = MagicMock()
        mock_pr_other.user.login = "someone_else"

        mock_repo = MagicMock()
        mock_repo.full_name = "vishal/app"
        mock_repo.get_pulls.return_value = [mock_pr_own, mock_pr_other]

        mock_user = MagicMock()
        mock_user.get_repos.return_value = [mock_repo]
        mock_github_cls.return_value.get_user.return_value = mock_user

        from tools.github_tools import get_open_prs
        result = get_open_prs("fake-token", "vishal")
        assert len(result) == 1
        assert result[0]["title"] == "My PR"

    @patch("tools.github_tools.Github")
    def test_get_issues_excludes_pull_requests(self, mock_github_cls):
        mock_issue = MagicMock()
        mock_issue.pull_request = None  # real issue
        mock_issue.title = "Real Issue"
        mock_issue.number = 10
        mock_issue.html_url = "http://gh.com/10"
        mock_issue.created_at = MagicMock()
        mock_issue.created_at.strftime.return_value = "2025-01-01"

        mock_pr_as_issue = MagicMock()
        mock_pr_as_issue.pull_request = "not-none"  # this is a PR

        mock_repo = MagicMock()
        mock_repo.full_name = "vishal/app"
        mock_repo.get_issues.return_value = [mock_issue, mock_pr_as_issue]

        mock_user = MagicMock()
        mock_user.get_repos.return_value = [mock_repo]
        mock_github_cls.return_value.get_user.return_value = mock_user

        from tools.github_tools import get_issues
        result = get_issues("fake-token", "vishal")
        assert len(result) == 1
        assert result[0]["title"] == "Real Issue"


# ─────────────────────────────────────────────────────────────────────────────
# 13. Linear Tools — get_assigned_issues, get_projects, get_teams
# ─────────────────────────────────────────────────────────────────────────────

class TestLinearToolsParametrized:

    @patch("tools.linear_tools.requests.post")
    def test_get_assigned_issues_parses_response(self, mock_post):
        mock_post.return_value.raise_for_status = MagicMock()
        mock_post.return_value.json.return_value = {
            "data": {
                "viewer": {
                    "assignedIssues": {
                        "nodes": [
                            {
                                "identifier": "ENG-42",
                                "title": "Fix auth",
                                "priority": 1,
                                "state": {"name": "In Progress"},
                                "team": {"name": "Engineering"},
                                "url": "https://linear.app/issue/ENG-42",
                            }
                        ]
                    }
                }
            }
        }
        from tools.linear_tools import get_assigned_issues
        result = get_assigned_issues("fake-key")
        assert len(result) == 1
        assert result[0]["id"] == "ENG-42"
        assert result[0]["priority"] == "Urgent"

    @patch("tools.linear_tools.requests.post")
    def test_get_projects_deduplicates(self, mock_post):
        mock_post.return_value.raise_for_status = MagicMock()
        mock_post.return_value.json.return_value = {
            "data": {
                "viewer": {
                    "teamMemberships": {
                        "nodes": [
                            {"team": {"projects": {"nodes": [
                                {"name": "Alpha", "state": "started", "url": "https://linear.app/alpha"}
                            ]}}},
                            {"team": {"projects": {"nodes": [
                                {"name": "Alpha", "state": "started", "url": "https://linear.app/alpha"}
                            ]}}},
                        ]
                    }
                }
            }
        }
        from tools.linear_tools import get_projects
        result = get_projects("fake-key")
        assert len(result) == 1  # deduplication

    @patch("tools.linear_tools.requests.post")
    def test_get_teams_returns_correct_fields(self, mock_post):
        mock_post.return_value.raise_for_status = MagicMock()
        mock_post.return_value.json.return_value = {
            "data": {
                "viewer": {
                    "teamMemberships": {
                        "nodes": [
                            {"team": {"name": "Engineering", "key": "ENG"}},
                            {"team": {"name": "Design", "key": "DES"}},
                        ]
                    }
                }
            }
        }
        from tools.linear_tools import get_teams
        result = get_teams("fake-key")
        assert len(result) == 2
        assert result[0]["name"] == "Engineering"
        assert result[1]["key"] == "DES"

    @pytest.mark.parametrize("priority, label", [
        (0, "No priority"),
        (1, "Urgent"),
        (2, "High"),
        (3, "Medium"),
        (4, "Low"),
        (5, "Unknown"),
        (-1, "Unknown"),
    ])
    def test_priority_label_parametrized(self, priority, label):
        from tools.linear_tools import _priority_label
        assert _priority_label(priority) == label


# ─────────────────────────────────────────────────────────────────────────────
# 14. Graph Routing Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGraphRouting:

    def test_route_after_scope_in_scope(self):
        from agents.graph import _route_after_scope
        assert _route_after_scope({"in_scope": True}) == "extract_info"

    def test_route_after_scope_out_of_scope(self):
        from agents.graph import _route_after_scope, END
        assert _route_after_scope({"in_scope": False}) == END

    def test_route_after_extract_with_missing_info(self):
        from agents.graph import _route_after_extract
        assert _route_after_extract({"missing_info": "user"}) == "clarification"

    def test_route_after_extract_no_missing_info(self):
        from agents.graph import _route_after_extract
        assert _route_after_extract({"missing_info": None}) == "delegate"

    @pytest.mark.parametrize("platform", ["github", "linear"])
    def test_route_after_delegate(self, platform):
        from agents.graph import _route_after_delegate
        assert _route_after_delegate({"platform": platform}) == platform

    def test_route_after_delegate_none_raises(self):
        from agents.graph import _route_after_delegate
        with pytest.raises(ValueError, match="platform is None"):
            _route_after_delegate({"platform": None})


# ─────────────────────────────────────────────────────────────────────────────
# 15. Orchestrator delegate_node Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDelegateNode:

    @patch("agents.orchestrator.github_agent")
    def test_delegate_to_github(self, mock_gh):
        from agents.orchestrator import delegate_node
        delegate_node(platform="github", intent="open_prs", user="Vishal")
        mock_gh.run.assert_called_once_with("open_prs", "Vishal")

    @patch("agents.orchestrator.linear_agent")
    def test_delegate_to_linear(self, mock_ln):
        from agents.orchestrator import delegate_node
        delegate_node(platform="linear", intent="issues", user="Vishal")
        mock_ln.run.assert_called_once_with("issues", "Vishal")


# ─────────────────────────────────────────────────────────────────────────────
# 16. Edge Case Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases:

    @patch("agents.orchestrator.client")
    def test_scope_check_malformed_json_defaults_false(self, mock_client):
        """If LLM returns JSON without in_scope key, default to False."""
        import json
        mock_msg = MagicMock()
        mock_msg.content = json.dumps({"unexpected_key": True})
        mock_choice = MagicMock()
        mock_choice.message = mock_msg
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_resp
        from agents.orchestrator import scope_check_node
        result = scope_check_node("random query")
        assert result.in_scope is False

    def test_clarification_node_with_multiple_fields(self):
        from agents.orchestrator import clarification_node
        msg = clarification_node("platform, user, intent")
        assert "platform" in msg
        assert "user" in msg
        assert "intent" in msg

    @patch("agents.github_agent.get_open_prs")
    def test_github_agent_multiple_prs(self, mock_get_prs):
        mock_get_prs.return_value = [
            {"title": "PR One", "number": 1, "repo": "a/b", "url": "http://gh.com/1"},
            {"title": "PR Two", "number": 2, "repo": "a/b", "url": "http://gh.com/2"},
            {"title": "PR Three", "number": 3, "repo": "a/c", "url": "http://gh.com/3"},
        ]
        from agents.github_agent import run
        result = run(user="Vishal", intent="open_prs")
        assert "3 open pull request(s)" in result
        assert "PR One" in result
        assert "PR Three" in result
