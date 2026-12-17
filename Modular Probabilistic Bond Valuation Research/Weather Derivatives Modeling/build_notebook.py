"""Assemble ppgraph_parametric_risk_workbench.ipynb from the percent-format source and (optionally) execute it.

Usage:  python build_notebook.py [--execute]
Requires: nbformat, nbconvert, ipykernel (plus numpy, scipy, pandas, statsmodels, matplotlib, seaborn, requests).
"""
import asyncio, re, sys
from pathlib import Path
import nbformat as nbf

if sys.platform == "win32": asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())   # silences the zmq Proactor warning
SRC, OUT = Path("ppgraph_workbench_source.py"), Path("ppgraph_parametric_risk_workbench.ipynb")


def parse(text: str) -> list[nbf.NotebookNode]:
    cells, kind, buf = [], None, []
    def flush() -> None:
        if kind is None: return
        body = "\n".join(buf).strip("\n")
        if kind == "markdown": body = "\n".join(re.sub(r"^# ?", "", ln) for ln in body.split("\n"))
        cells.append(nbf.v4.new_markdown_cell(body) if kind == "markdown" else nbf.v4.new_code_cell(body))
    for ln in text.split("\n"):
        if ln.startswith("# %%"):
            flush(); kind = "markdown" if "[markdown]" in ln else "code"; buf = []
        else: buf.append(ln)
    flush(); return cells


nb = nbf.v4.new_notebook(); nb.cells = parse(SRC.read_text(encoding="utf-8"))
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, OUT); print(f"wrote {OUT} with {len(nb.cells)} cells")
if "--execute" in sys.argv:
    from nbconvert.preprocessors import ExecutePreprocessor
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}}); nbf.write(nb, OUT); print("executed and saved with outputs")
