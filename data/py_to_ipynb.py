"""Convert the project's .py files into .ipynb notebooks (no nbformat needed).

Run from anywhere:  python tools/py_to_ipynb.py
Output: notebooks/python_files/<name>.ipynb
"""
import ast
import json
import re
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "python_files"

FILES = [
    "src/config.py", "src/data_loader.py", "src/modeling.py", "src/recommender.py",
    "src/viz.py", "run_all.py", "app.py", "tests/test_project.py", "tools/build_notebooks.py",
]

NOTES = {
    "app.py": "> Streamlit app. In a notebook it only runs in *bare mode* (warnings, no UI). "
              "To use the real app run `streamlit run app.py` from the project root.",
    "tests/test_project.py": "> pytest tests. Run them from the project root with `pytest -q tests`, "
                             "or call the test functions directly from a cell.",
    "tools/build_notebooks.py": "> This script needs `nbformat` and rewrites the files in `notebooks/` when run.",
}


def cell(kind, src):
    c = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def split_cells(text):
    lines = text.splitlines()
    tree = ast.parse(text)
    body = tree.body
    start0 = 0
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        doc, body = body[0], body[1:]
        start0 = doc.end_lineno
        docstring = ast.get_docstring(tree)
    else:
        docstring = None

    # (first_line, last_line, kind) with decorators / leading comments attached
    spans = []
    prev_end = start0
    for node in body:
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        # pull in comment lines directly above
        while first - 2 >= prev_end and lines[first - 2].lstrip().startswith("#"):
            first -= 1
        kind = "import" if isinstance(node, (ast.Import, ast.ImportFrom)) else \
               "def" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else "stmt"
        spans.append((first, node.end_lineno, kind))
        prev_end = node.end_lineno

    groups = []
    for first, last, kind in spans:
        if groups and kind in ("import", "stmt") and groups[-1][2] == kind:
            groups[-1][1] = last
        else:
            groups.append([first, last, kind])
    return docstring, ["\n".join(lines[a - 1:b]).strip("\n") for a, b, _ in groups]


def convert(rel):
    path = ROOT / rel
    text = path.read_text(encoding="utf-8")
    # notebooks are not inside a package, so make relative imports absolute
    text = re.sub(r"^from \.(\w*) import", lambda m: f"from src.{m.group(1)} import" if m.group(1) else "from src import",
                  text, flags=re.M) if rel.startswith("src/") else text
    docstring, chunks = split_cells(text)
    cells = [cell("markdown", f"# `{rel}`\n\n" + (docstring + "\n\n" if docstring else "")
                  + f"*Converted from `{rel}` - same code, split into cells.*"
                  + ("\n\n" + NOTES[rel] if rel in NOTES else ""))]
    setup = ("import sys\nfrom pathlib import Path\n\n"
             "# locate the project root so `from src... import ...` and data paths work from any folder\n"
             "ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src').is_dir() and (p / 'data').is_dir())\n"
             "sys.path.insert(0, str(ROOT))\n")
    if "__file__" in text:
        setup += f"__file__ = str(ROOT / {rel!r})   # notebooks have no __file__; emulate it\n"
    cells.append(cell("code", setup))
    cells += [cell("code", c) for c in chunks]
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / (rel.replace("/", "_")[:-3] + ".ipynb")
    dest.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return dest, len(cells)


if __name__ == "__main__":
    for f in FILES:
        d, n = convert(f)
        print(f"{f:28s} -> {d.relative_to(ROOT)}  ({n} cells)")
