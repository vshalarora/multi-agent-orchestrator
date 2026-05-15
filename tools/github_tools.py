from github import Github, GithubException

def get_open_prs(token: str, username: str) -> list[dict]:
    g = Github(token)
    user = g.get_user(username)

    prs = []
    for repo in user.get_repos():
        try:
            for pr in repo.get_pulls(state="open"):
                if pr.user.login == username:
                    prs.append({
                        "title": pr.title,
                        "number": pr.number,
                        "repo": repo.full_name,
                        "url": pr.html_url,
                        "created_at": pr.created_at.strftime("%Y-%m-%d"),
                    })
        except GithubException:
            # Skip repos with restricted access
            continue
    return prs

def get_issues(token: str, username: str) -> list[dict]:
    """Return open issues assigned to `username` across all their repos."""
    g = Github(token)
    user = g.get_user(username)
    issues = []
    for repo in user.get_repos():
        try:
            for issue in repo.get_issues(state="open", assignee=username):
                # get_issues returns PRs too; filter them out
                if issue.pull_request is None:
                    issues.append({
                        "title": issue.title,
                        "number": issue.number,
                        "repo": repo.full_name,
                        "url": issue.html_url,
                        "created_at": issue.created_at.strftime("%Y-%m-%d"),
                    })
        except GithubException:
            continue
    return issues


def get_repos(token: str, username: str) -> list[dict]:
    """Return a summary of all repos owned by `username`."""
    g = Github(token)
    user = g.get_user(username)
    repos = []
    for repo in user.get_repos(type="owner"):
        repos.append({
            "name": repo.full_name,
            "description": repo.description or "—",
            "stars": repo.stargazers_count,
            "language": repo.language or "—",
            "url": repo.html_url,
        })
    return repos

def get_stars(token: str, username: str) -> int:
    """Return star count information for `username`."""
    g = Github(token)
    user = g.get_user(username)
    total_stars = sum(repo.stargazers_count for repo in user.get_repos(type="owner"))
    
    return total_stars

