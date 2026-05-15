"""
Linear tools — wrappers over Linear's GraphQL API.

Linear API tokens are user-scoped, so every query automatically returns
data for the authenticated user. No need to pass a username separately.

API endpoint: https://api.linear.app/graphql
"""

import requests

LINEAR_GRAPHQL_URL = "https://api.linear.app/graphql"


def _run_query(api_key: str, query: str, variables: dict = None) -> dict:
    """Execute a GraphQL query against the Linear API."""
    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
    }
    payload = {"query": query}
    if variables:
        payload["variables"] = variables

    response = requests.post(LINEAR_GRAPHQL_URL, json=payload, headers=headers)
    response.raise_for_status()
    data = response.json()

    if "errors" in data:
        raise ValueError(f"Linear API error: {data['errors']}")
    return data["data"]


def get_assigned_issues(api_key: str) -> list[dict]:
    """Return open issues currently assigned to the authenticated user."""
    query = """
    query {
        viewer {
            assignedIssues(filter: { state: { type: { nin: ["completed", "cancelled"] } } }) {
                nodes {
                    identifier
                    title
                    priority
                    state {
                        name
                    }
                    team {
                        name
                    }
                    url
                }
            }
        }
    }
    """
    data = _run_query(api_key, query)
    nodes = data["viewer"]["assignedIssues"]["nodes"]
    return [
        {
            "id": n["identifier"],
            "title": n["title"],
            "status": n["state"]["name"],
            "team": n["team"]["name"] if n.get("team") else "—",
            "priority": _priority_label(n["priority"]),
            "url": n["url"],
        }
        for n in nodes
    ]


def get_projects(api_key: str) -> list[dict]:
    """Return projects the authenticated user is a member of."""
    query = """
    query {
        viewer {
            teamMemberships {
                nodes {
                    team {
                        projects {
                            nodes {
                                name
                                state
                                url
                            }
                        }
                    }
                }
            }
        }
    }
    """
    data = _run_query(api_key, query)
    projects = []
    seen = set()
    for membership in data["viewer"]["teamMemberships"]["nodes"]:
        for project in membership["team"]["projects"]["nodes"]:
            if project["name"] not in seen:
                seen.add(project["name"])
                projects.append({
                    "name": project["name"],
                    "state": project["state"],
                    "url": project["url"],
                })
    return projects


def get_teams(api_key: str) -> list[dict]:
    """Return the teams the authenticated user belongs to."""
    query = """
    query {
        viewer {
            teamMemberships {
                nodes {
                    team {
                        name
                        key
                    }
                }
            }
        }
    }
    """
    data = _run_query(api_key, query)
    return [
        {
            "name": m["team"]["name"],
            "key": m["team"]["key"],
        }
        for m in data["viewer"]["teamMemberships"]["nodes"]
    ]


def _priority_label(priority: int) -> str:
    """Convert Linear's numeric priority (0-4) to a human-readable label."""
    return {0: "No priority", 1: "Urgent", 2: "High", 3: "Medium", 4: "Low"}.get(priority, "Unknown")
