"""Settings of the documentation site, built by Sphinx from the guides, the README's sections, the
package's docstrings and the decision records of each part."""

import re
import shutil
import tomllib
from pathlib import Path

DOCS = Path(__file__).parent
ROOT = DOCS.parent
_PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]

project = _PROJECT["name"]
release = _PROJECT["version"]
author = ", ".join(person["name"] for person in _PROJECT["authors"])
copyright = f"2026, {author}"
html_baseurl = _PROJECT["urls"]["Documentation"]
html_theme = "furo"
html_title = f"{project} {release}"
extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon"]
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build"]
myst_heading_anchors = 3
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_numpy_docstring = False
# a reference that names nothing documented fails the build, except the standard library's names
nitpicky = True
nitpick_ignore = [("py:class", name) for name in (
    "os.PathLike", "collections.abc.Callable", "subprocess.Popen", "socket.socket", "threading.Thread",
    "types.TracebackType", "pathlib.Path", "F", "pi5peak._client.F")]

# The decision records live with their parts (engines/stt/, engines/llm/, engines/tts/, pipeline/docs/decisions/). They
# are copied into decisions/ (not kept in the repository) with an index per part; a link from a
# record to a file outside the records points to the file in the repository.
PARTS = {"pipeline": "The pipeline (pi5peak)", "stt": "Speech recognition (stt)", "llm": "Language model (llm)", "tts": "Speech synthesis (tts)"}
FOLDERS = {"pipeline": "pipeline", "stt": "engines/stt", "llm": "engines/llm", "tts": "engines/tts"}
SOURCE = _PROJECT["urls"]["Source"] + "/blob/main/"


def _title(text: str) -> str:
    m = re.search(r"^# (.+)$", text, re.M)
    return m.group(1).strip() if m else "untitled"


def _collect_decisions() -> None:
    out = DOCS / "decisions"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    index = ["# Decision records", "",
             "One record per decision, with its context, the measurement behind it, and what it rejected.",
             "Each part keeps its own; they are numbered within the part.", ""]
    for part, name in PARTS.items():
        records = sorted((ROOT / FOLDERS[part] / "docs" / "decisions").glob("[0-9][0-9][0-9][0-9]-*.md"))
        if not records:
            continue
        (out / part).mkdir()
        index += [f"## {name}", "", "| No. | Decision |", "|---|---|"]
        for rec in records:
            text = rec.read_text(encoding="utf-8")
            # links to files of the repository (results, sources) go to the repository
            def link(m: "re.Match[str]", rec: Path = rec) -> str:
                target = m.group(2)
                if re.match(r"^[a-z]+:|^#", target) or (target.endswith(".md") and "/" not in target):
                    return m.group(0)
                resolved = (rec.parent / target.split("#")[0]).resolve()
                try:
                    return f"{m.group(1)}({SOURCE}{resolved.relative_to(ROOT)})"
                except ValueError:
                    return m.group(0)
            text = re.sub(r"(\[[^\]]*\])\(([^)\s]+)\)", link, text)
            (out / part / rec.name).write_text("---\norphan: true\n---\n" + text, encoding="utf-8")
            title = _title(text)
            no = rec.name[:4]
            index.append(f"| [{no}]({part}/{rec.name}) | {re.sub(r'^[0-9]+[.:] *', '', title)} |")
        index.append("")
    (out / "index.md").write_text("\n".join(index), encoding="utf-8")


_collect_decisions()
