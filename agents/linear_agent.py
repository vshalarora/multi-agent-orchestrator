"""
Linear Agent — selects the right user and dispatches to Linear tools.

Linear tokens are user-scoped, so we just pick the right api_key from
config and let the Linear API return data for that user automatically.
"""

import logging
from config import USERS
from tools.linear_tools import get_assigned_issues, get_projects, get_teams

logger = logging.getLogger(__name__)


def run(intent: str, user: str) -> str:
    """
    Execute the Linear action for the given intent and user.

    Args:
        intent: One of "issues", "projects", "teams"
        user:   "alice" or "bob" (lowercase, matches config keys)
    Returns:
        A formatted human-readable string response.
    """
    credentials = USERS["linear"].get(user)
    if not credentials:
        return f"I don't know a Linear user named '{user}'."

    api_key = credentials["api_key"]

    logger.info(f"[LINEAR_AGENT] intent={intent!r}  user={user!r}")

    if intent == "issues":
        issues = get_assigned_issues(api_key)
        if not issues:
            return f"{user.capitalize()} has no open issues assigned in Linear."
        lines = [f"{user.capitalize()} has {len(issues)} open Linear issue(s):"]
        for i, issue in enumerate(issues, 1):
            lines.append(
                f"  {i}. [{issue['id']}] {issue['title']} "
                f"— {issue['status']} | {issue['team']} | {issue['priority']}"
            )
        return "\n".join(lines)

    elif intent == "projects":
        projects = get_projects(api_key)
        if not projects:
            return f"{user.capitalize()} is not part of any Linear projects."
        lines = [f"{user.capitalize()} is part of {len(projects)} project(s):"]
        for i, p in enumerate(projects, 1):
            lines.append(f"  {i}. {p['name']} [{p['state']}] ({p['url']})")
        return "\n".join(lines)

    elif intent == "teams":
        teams = get_teams(api_key)
        if not teams:
            return f"{user.capitalize()} doesn't belong to any Linear teams."
        lines = [f"{user.capitalize()} is in {len(teams)} team(s):"]
        for i, t in enumerate(teams, 1):
            lines.append(f"  {i}. {t['name']} ({t['key']})")
        return "\n".join(lines)

    else:
        return f"I'm not sure what Linear information you're looking for. Try asking about issues, projects, or teams."
