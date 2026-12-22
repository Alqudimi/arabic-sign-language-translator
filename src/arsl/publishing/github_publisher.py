"""Publish the source code to GitHub via the REST API.

Uses the git tree/commit API (via PyGithub) so that:
- no local git clone is needed (no credential URLs on disk),
- the working tree is scanned for secrets before anything leaves the machine,
- commits carry the author identity configured for this project.
"""

from __future__ import annotations

from pathlib import Path

from github import Auth, Github, InputGitAuthor, InputGitTreeElement

from arsl.constants import (
    AUTHOR_EMAIL,
    AUTHOR_NAME,
    GITHUB_REPO_NAME,
    LICENSE_URL,
    PROJECT_ROOT,
    PROJECT_URL,
)
from arsl.env import get_credential
from arsl.logging_utils import get_logger
from arsl.publishing.secret_scanner import assert_tree_is_clean

logger = get_logger(__name__)

#: Top-level entries excluded from the repository (mirrors .gitignore).
IGNORED_DIRECTORIES = {
    ".git", ".venv", "venv", "__pycache__", "data", "models", "outputs",
    ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules",
    ".env", "dist", "build",
}
IGNORED_FILES = {".env", ".python-version"}
IGNORED_SUFFIXES = (".pyc", ".pyo", ".pt", ".onnx", ".parquet", ".zip")

#: File size above which files are published as release assets instead.
MAX_FILE_BYTES = 20 * 1024 * 1024


def collect_files(root: Path = PROJECT_ROOT) -> list[tuple[str, Path]]:
    """Return ``(repo-relative path, local path)`` pairs safe to publish."""
    files: list[tuple[str, Path]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        parts = relative.parts
        if parts[0] in IGNORED_DIRECTORIES or path.name in IGNORED_FILES:
            continue
        if path.suffix in IGNORED_SUFFIXES:
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            logger.warning("Skipping large file (publish as release asset): %s", relative)
            continue
        files.append((relative.as_posix(), path))
    return files


def publish_repository(
    repo_name: str = GITHUB_REPO_NAME,
    description: str = (
        "Real-time Arabic Sign Language → Arabic text translation with "
        "MediaPipe landmarks and deep learning"
    ),
) -> str:
    """Create the repository (or reuse) and push the current tree.

    Returns:
        The public repository URL.
    """
    token = get_credential("github")
    github = Github(auth=Auth.Token(token))
    user = github.get_user()
    login = user.login
    repo_id = f"{login}/{repo_name}"

    files = collect_files()
    staging_dir = PROJECT_ROOT  # scanned in place; large/binary files excluded
    assert_tree_is_clean(staging_dir)

    repo = _ensure_repository(github, login, repo_name, description)

    tree_items = []
    for relative_path, local_path in files:
        blob = _create_blob(repo, local_path)
        tree_items.append(
            InputGitTreeElement(
                path=relative_path, mode="100644", type="blob", sha=blob.sha
            )
        )

    head_ref = _current_head(repo)
    if head_ref is not None:
        head_commit = repo.get_git_commit(head_ref.object.sha)
        tree = repo.create_git_tree(tree_items, base_tree=head_commit.tree)
        parents = [head_commit]
    else:
        tree = repo.create_git_tree(tree_items)
        parents = []
    commit = repo.create_git_commit(
        message="Publish Arabic sign-language translator (full pipeline)",
        tree=tree,
        parents=parents,
        author=_author(),
    )
    if head_ref is not None:
        head_ref.edit(sha=commit.sha)
    else:
        repo.create_git_ref(ref="refs/heads/main", sha=commit.sha)

    _update_repository_metadata(repo)
    url = f"https://github.com/{repo_id}"
    logger.info("Repository published: %s (%d files)", url, len(files))
    return url


def _author() -> InputGitAuthor:
    """Author identity attached to the publish commit."""
    return InputGitAuthor(name=AUTHOR_NAME, email=AUTHOR_EMAIL)


def _create_blob(repo, path: Path):
    """Upload one file as a git blob (text as utf-8, binary as base64)."""
    if _is_text(path):
        return repo.create_git_blob(
            content=path.read_bytes().decode("utf-8", errors="replace"),
            encoding="utf-8",
        )
    import base64

    return repo.create_git_blob(
        content=base64.b64encode(path.read_bytes()).decode("ascii"),
        encoding="base64",
    )


def _ensure_repository(github: Github, login: str, repo_name: str, description: str):
    try:
        repo = github.get_user().get_repo(repo_name)
        logger.info("Reusing existing repository %s/%s", login, repo_name)
    except Exception:
        return github.get_user().create_repo(
            name=repo_name,
            description=description,
            private=False,
            auto_init=True,  # blob/tree APIs require an initial commit
        )
    # A repository created without auto_init rejects git/blob calls; make
    # sure at least one commit exists before continuing.
    try:
        next(iter(repo.get_branches()))
    except Exception:
        repo.create_file(
            path=".gitignore",
            message="Bootstrap repository",
            content="# initialized\n",
            branch="main",
        )
    return repo


def _current_head(repo):
    """Return the main-branch git ref, or None for an empty repository.

    PyGithub's ``get_git_ref`` expects the "heads/<branch>" form (it
    prefixes "git/ref/" itself), so "refs/heads/main" would 404.
    """
    try:
        return repo.get_git_ref("heads/main")
    except Exception as error:  # empty repositories raise 404/409
        logger.debug("Treating repository as empty (%s)", error)
    return None


def _update_repository_metadata(repo) -> None:
    """Set homepage, disable the wiki, and replace the topic list."""
    try:
        repo.edit(homepage=PROJECT_URL, has_wiki=False)
    except Exception as error:
        logger.warning("Repository metadata update skipped: %s", error)
    try:
        repo.replace_topics(
            [
                "arabic-sign-language",
                "mediapipe",
                "deep-learning",
                "accessibility",
                "real-time-translation",
                "pytorch",
            ]
        )
    except Exception as error:
        logger.warning("Topics update skipped: %s", error)


def _is_text(path: Path) -> bool:
    return path.suffix.lower() in {
        ".py", ".md", ".txt", ".toml", ".yml", ".yaml", ".json", ".cfg",
        ".ini", ".sh", ".gitignore", ".example", ".cff", ".rst", ".lock",
    }


#: Kept importable for documentation builds.
LICENSE_REFERENCE = LICENSE_URL
