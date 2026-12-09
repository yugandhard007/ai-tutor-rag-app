"""Step 2a: turn raw MkDocs / Mintlify markdown into clean, readable pages.

Each docs site has its own markup on top of markdown (admonitions, tabs, JSX
components, embedded videos, API-reference directives). The tutor needs plain
markdown with code blocks intact, a title and the public URL of the page.

    python -m tutor.ingest.clean
"""

from __future__ import annotations

import ast
import json
import re
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from tutor.settings import CHECKOUT_DIR, PAGES_DIR, PAGES_FILE, SOURCES, Source
from tutor.textutil import estimate_tokens


@dataclass
class Page:
    page_id: str  # "<source>/<relative path>.md"; also the file path under data/pages/
    source: str
    title: str
    url: str
    description: str
    text: str  # cleaned markdown body

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


# ----------------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------------
FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
FENCE = re.compile(r"^\s*(```|~~~)")


def split_frontmatter(raw: str) -> tuple[dict, str]:
    match = FRONTMATTER.match(raw)
    if not match:
        return {}, raw
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), raw[match.end():]


def map_outside_code(text: str, fn) -> str:
    """Apply fn to the prose parts of a markdown document, leaving fenced code untouched."""
    out, buf, in_code = [], [], False
    for line in text.split("\n"):
        if FENCE.match(line):
            if not in_code:
                out.append(fn("\n".join(buf)))
                buf = []
            in_code = not in_code
            out.append(line)
            continue
        (out if in_code else buf).append(line)
    out.append(fn("\n".join(buf)))
    return "\n".join(out)


DROP_BLOCKS = re.compile(r"<(script|style|iframe|video|svg|picture)\b.*?</\1>", re.S | re.I)
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
JSX_COMMENT = re.compile(r"\{/\*.*?\*/\}", re.S)
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
TAG = re.compile(r"</?[A-Za-z][^<>]*?/?>")
SPHINX_ROLE = re.compile(r":(?:class|meth|func|attr|mod):`~?(?:[\w.]+\.)?(\w+)`")


def clean_prose(text: str) -> str:
    text = HTML_COMMENT.sub("", text)
    text = JSX_COMMENT.sub("", text)
    text = DROP_BLOCKS.sub("", text)
    text = IMAGE.sub("", text)
    text = LINK.sub(r"\1", text)
    text = TAG.sub("", text)
    text = SPHINX_ROLE.sub(r"`\1`", text)
    lines = []
    for line in text.split("\n"):
        # Markdown tables whose cells were only media are empty after the tag strip.
        if line.strip().startswith("|") and not re.search(r"[A-Za-z0-9-]", line.replace("|", "")):
            continue
        if line.lstrip().startswith("|"):
            line = re.sub(r" {2,}", " ", line)  # tables are padded for alignment; padding costs tokens
        lines.append(line.rstrip())
    return "\n".join(lines)


def tidy(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


# ----------------------------------------------------------------------------
# MkDocs (Ultralytics, Supervision)
# ----------------------------------------------------------------------------
ADMONITION = re.compile(r'^(\s*)(?:!!!|\?\?\?\+?|===)\s*([\w-]*)\s*(?:"([^"]*)")?\s*$')


def flatten_admonitions(text: str) -> str:
    """`!!! tip "Title"` / `=== "Python"` blocks -> a bold label and dedented content."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        match = ADMONITION.match(lines[i])
        if not match:
            out.append(lines[i])
            i += 1
            continue
        indent, kind, title = match.group(1), match.group(2), match.group(3)
        label = title or kind.capitalize()
        if label:
            out.append(f"{indent}**{label}**")
        body_indent = indent + "    "
        j = i + 1
        while j < len(lines) and (not lines[j].strip() or lines[j].startswith(body_indent)):
            j += 1
        while j > i + 1 and not lines[j - 1].strip():  # leave trailing blanks outside
            j -= 1
        block = [ln[4:] if ln.startswith(body_indent) else ln.strip() for ln in lines[i + 1:j]]
        lines[i + 1:j] = block  # dedented lines are processed again (nested admonitions)
        i += 1
    return "\n".join(out)


API_DIRECTIVE = re.compile(r"^:::\s*([\w.]+)\s*$", re.M)


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = ast.unparse(node.args)
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{node.name}({args}){returns}"


def expand_api_directive(dotted: str, code_root: Path) -> str:
    """Render `:::package.module.Name` from the source code's signature and docstrings."""
    parts = dotted.split(".")
    for split in range(len(parts) - 1, 0, -1):
        module_path = code_root.joinpath(*parts[:split]).with_suffix(".py")
        if module_path.exists():
            break
    else:
        return ""
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    name = parts[split]
    node = next((n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                 and n.name == name), None)
    if node is None:
        return ""
    if isinstance(node, ast.FunctionDef):
        return f"## `{_signature(node)}`\n\n{textwrap.dedent(ast.get_docstring(node) or '')}\n"
    out = [f"## class `{name}`\n", ast.get_docstring(node) or ""]
    for member in node.body:
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and not member.name.startswith("_"):
            doc = ast.get_docstring(member)
            if doc:
                out.append(f"\n### `{name}.{_signature(member).replace('self, ', '').replace('(self)', '()')}`\n")
                out.append(doc)
    return "\n".join(out) + "\n"


def clean_mkdocs(body: str, source: Source, checkout: Path) -> str:
    if source.code_dir:
        body = API_DIRECTIVE.sub(lambda m: expand_api_directive(m.group(1), checkout / source.code_dir), body)
    body = flatten_admonitions(body)
    body = map_outside_code(body, clean_prose)
    return body


# ----------------------------------------------------------------------------
# Mintlify (LangGraph)
# ----------------------------------------------------------------------------
LANG_BLOCK = re.compile(r"^:::(python|js)\s*\n(.*?)^:::\s*$", re.S | re.M)
MDX_IMPORT = re.compile(r"^(import|export) .*$", re.M)
TITLED_COMPONENT = re.compile(r'<(Tab|Accordion|Card|Step)\s+title="([^"]+)"[^>]*>')


def clean_mintlify(body: str) -> str:
    # The docs serve Python and JS variants; this tutor teaches the Python one.
    body = LANG_BLOCK.sub(lambda m: m.group(2) if m.group(1) == "python" else "", body)
    body = MDX_IMPORT.sub("", body)
    body = re.sub(r"@\[([^\]]+)\](?:\[[^\]]*\])?", r"\1", body)  # @[`name`] / @[`name`][ref] API links
    body = TITLED_COMPONENT.sub(lambda m: f"**{m.group(2)}**", body)
    body = map_outside_code(body, clean_prose)
    # Code fences in MDX may carry a title (```python title="x.py" highlight={3}): keep the language only.
    body = re.sub(r"^(\s*```)(\w+)[^\n]*$", r"\1\2", body, flags=re.M)
    return body


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def page_url(source: Source, rel: Path) -> str:
    stem = rel.with_suffix("").as_posix()
    if source.url_style == "mintlify":
        return source.url_base + stem
    if rel.name == "index.md":
        stem = rel.parent.as_posix()
        return source.url_base + ("" if stem == "." else stem + "/")
    return source.url_base + stem + "/"


def pop_title(body: str) -> tuple[str | None, str]:
    """Find the page's H1 (ignoring `# comments` inside code blocks) and remove it from the body."""
    lines, in_code = body.split("\n"), False
    for i, line in enumerate(lines):
        if FENCE.match(line):
            in_code = not in_code
        elif not in_code and re.match(r"^#\s+\S", line):
            title = re.sub(r"\s*\{#[\w-]+\}\s*$", "", line[1:].strip())  # drop "{#anchor}" suffixes
            return title, "\n".join(lines[:i] + lines[i + 1:])
    return None, body


def iter_source_files(source: Source):
    root = CHECKOUT_DIR / source.key / source.docs_root
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.suffix not in source.extensions or any(rel.as_posix().startswith(x) for x in source.exclude):
            continue
        yield path, rel


def build_pages(source: Source) -> list[Page]:
    checkout = CHECKOUT_DIR / source.key
    pages = []
    for path, rel in iter_source_files(source):
        meta, body = split_frontmatter(path.read_text(encoding="utf-8"))
        body = clean_mintlify(body) if source.url_style == "mintlify" else clean_mkdocs(body, source, checkout)
        h1, body = pop_title(body)  # the title is stored separately
        title = str(meta.get("title") or h1 or rel.stem.replace("-", " ").replace("_", " ").title())
        body = tidy(body)
        if len(body) < 200:  # navigation stubs and empty pages carry nothing to teach
            continue
        pages.append(Page(
            page_id=f"{source.key}/{rel.with_suffix('.md').as_posix()}",
            source=source.key,
            title=title,
            url=page_url(source, rel),
            description=str(meta.get("description") or ""),
            text=body,
        ))
    return pages


def main() -> None:
    PAGES_FILE.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with PAGES_FILE.open("w", encoding="utf-8") as fh:
        for source in SOURCES.values():
            pages = build_pages(source)
            for page in pages:
                out = PAGES_DIR / page.page_id
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(f"# {page.title}\n\nURL: {page.url}\n\n{page.text}", encoding="utf-8")
                record = asdict(page) | {"tokens": page.tokens}
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            tokens = sum(p.tokens for p in pages)
            print(f"{source.key:12s} {len(pages):4d} pages  ~{tokens:,} tokens")
            total += len(pages)
    print(f"total        {total:4d} pages -> {PAGES_FILE}")


if __name__ == "__main__":
    main()
