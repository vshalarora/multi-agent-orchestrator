"""
GitHub Agent — selects the right user and dispatches to GitHub tools.

The agent receives the user's intent (e.g. "open_prs", "issues") and the
resolved username (e.g. "alice") and returns a formatted string response.
"""

import logging
from config import USERS
from tools.github_tools import get_open_prs, get_issues, get_repos, get_stars

logger = logging.getLogger(__name__)

def run(user: str, intent: str) -> str:
    credentials = USERS["github"].get(user)
    if not credentials:
        return f"I don't know a GitHub user named '{user}'."

    token = credentials["token"]
    username = credentials["username"]

    logger.info(f"[GITHUB_AGENT] intent={intent!r}  user={user!r}  github_username={username!r}")

    if intent == "open_prs":
        prs = get_open_prs(token, username)
        if not prs:
            return f"{user.capitalize()} has no open pull requests."
        lines = [f"{user.capitalize()} has {len(prs)} open pull request(s):"]
        for i, pr in enumerate(prs, 1):
            lines.append(f"  {i}. [{pr['repo']} #{pr['number']}] {pr['title']} ({pr['url']})")
        return "\n".join(lines)

    elif intent == "issues":
        issues = get_issues(token, username)
        if not issues:
            return f"{user.capitalize()} has no open issues assigned."
        lines = [f"{user.capitalize()} has {len(issues)} open issue(s) assigned:"]
        for i, issue in enumerate(issues, 1):
            lines.append(f"  {i}. [{issue['repo']} #{issue['number']}] {issue['title']} ({issue['url']})")
        return "\n".join(lines)

    elif intent == "repos":
        print("[DEBUG] Fetching repos for user:", username)
        repos = get_repos(token, username)
        if not repos:
            return f"{user.capitalize()} has no public repositories."
        lines = [f"{user.capitalize()} owns {len(repos)} repository/repositories:"]
        for i, repo in enumerate(repos, 1):
            lines.append(f"  {i}. {repo['name']} ⭐{repo['stars']} [{repo['language']}] — {repo['description']}")
        return "\n".join(lines)

    elif intent == "stars":
        stars = get_stars(token, username)

        return f"{user.capitalize()} has starred {stars} repository/repositories."

    else:
        return f"I'm not sure what GitHub information you're looking for. Try asking about PRs, issues, repos, or stars."
