"""Load and render agent system prompt templates (Jinja2).

Project-level prompt overrides live under root ``prompt/``.
Bundled fallback prompts live under ``sn_agent/templates/``.
Pass names like ``agent/identity.md``.
Shared copy lives under ``agent/_snippets/`` and is included via
``{% include 'agent/_snippets/....md' %}``.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

_TEMPLATES_ROOT = Path(__file__).resolve().parent.parent / "templates"
_PROJECT_PROMPT_ROOT = Path(__file__).resolve().parents[2] / "prompt"


def _loader_roots(project_dir: Path | None = None) -> list[str]:
    roots: list[Path] = []
    project_root = project_dir.expanduser().resolve() if project_dir is not None else Path.cwd()
    for root in (project_root / "prompt", _PROJECT_PROMPT_ROOT, _TEMPLATES_ROOT):
        if root not in roots:
            roots.append(root)
    return [str(root) for root in roots]


@lru_cache(maxsize=16)
def _environment(roots: tuple[str, ...]) -> Environment:
    # Plain-text prompts: do not HTML-escape variable values.
    return Environment(
        loader=FileSystemLoader(roots),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_template(
    name: str, *, strip: bool = False, project_dir: Path | None = None, **kwargs: Any,
) -> str:
    """Render ``name`` using root ``prompt/`` first, then bundled templates.

    Use ``strip=True`` for single-line user-facing strings when the file ends
    with a trailing newline you do not want preserved.
    """
    text = _environment(tuple(_loader_roots(project_dir))).get_template(name).render(**kwargs)
    return text.rstrip() if strip else text
