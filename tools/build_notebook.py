"""Build COE305_Project2.ipynb from the cell sources in nb_src/ and execute it top to bottom.

The notebook is generated, so edit the files in nb_src/ and rebuild instead of editing the .ipynb by hand.

Source format (the "percent" format used by Jupytext and VS Code):
    # %% [markdown]
    # Markdown text, every line starts with "# "
    # %%
    python code

A code cell whose only content is "# @@EMBEDDED_DATA@@" is replaced by the embedded UCI data
(zlib + base64 of the CSV files in data/, each checked with SHA-256).

Usage (from the project folder):
    .venv/bin/python tools/build_notebook.py               # build and execute in the project folder
    .venv/bin/python tools/build_notebook.py --no-execute  # build only, without outputs
    .venv/bin/python tools/build_notebook.py --fresh-check # execute a copy in an empty temporary folder (nothing is saved)
"""
import argparse
import base64
import hashlib
import shutil
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "nb_src"
NOTEBOOK = ROOT / "COE305_Project2.ipynb"
KERNEL = "coe305-p2"
EMBED_MARKER = "# @@EMBEDDED_DATA@@"

# name, local file, download URL, SHA-256 of the CSV bytes, UCI page, description
UCI_FILES = [
    ("dry_bean", "data/uci_602_dry_bean/data.csv", "https://archive.ics.uci.edu/static/public/602/data.csv",
     "c91a086bb4357e69409d23287ec22be1be9512145cead1d8ca988c918be38fcb",
     "https://archive.ics.uci.edu/dataset/602/dry+bean+dataset", "Dry Bean (id 602), 13611 rows x 17 columns"),
    ("concrete", "data/uci_165_concrete/data.csv", "https://archive.ics.uci.edu/static/public/165/data.csv",
     "8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af",
     "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength",
     "Concrete Compressive Strength (id 165), 1030 rows x 9 columns"),
    ("ionosphere", "data/uci_52_ionosphere/data.csv", "https://archive.ics.uci.edu/static/public/52/data.csv",
     "04f2023ba4b9ff438d76d4d236762981795772d4f75f3bca1c8db0fcf26c83c1",
     "https://archive.ics.uci.edu/dataset/52/ionosphere", "Ionosphere (id 52), 351 rows x 35 columns"),
]
DOWNLOAD_DATE = "2026-11-29"


def parse_source(path):
    """Split one percent-format file into (cell_type, source) pairs."""
    cells, kind, lines = [], None, []

    def flush():
        if kind is None:
            return
        body = list(lines)
        while body and not body[0].strip():
            body.pop(0)
        while body and not body[-1].strip():
            body.pop()
        if kind == "markdown":
            body = [l[2:] if l.startswith("# ") else l[1:] if l.startswith("#") else l for l in body]
        if body:
            cells.append((kind, "\n".join(body)))

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        else:
            lines.append(line)
    flush()
    return cells


def embedded_data_cell():
    parts = [
        "# ---- Embedded raw data: the three UCI datasets, so they need no files and no internet ----",
        f"# The CSV files were downloaded from the UCI Machine Learning Repository on {DOWNLOAD_DATE} and are stored unchanged:",
    ]
    for _, _, url, _, page, desc in UCI_FILES:
        parts.append(f"#   {desc}: {page}")
        parts.append(f"#       file: {url}")
    parts += [
        "# Each file is compressed with zlib and encoded as base64. Its SHA-256 is checked every time it is decoded.",
        "EMBEDDED_CSV = {}",
    ]
    for name, rel, url, sha, _, _ in UCI_FILES:
        path = ROOT / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != sha:
            sys.exit(f"SHA-256 mismatch for {rel}: {digest} (expected {sha})")
        text = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
        wrapped = "\n".join(text[i:i + 100] for i in range(0, len(text), 100))
        parts.append(f'EMBEDDED_CSV["{name}"] = ("{sha}", {len(raw)}, """\n{wrapped}\n""")')
    parts += [
        "",
        "",
        "def embedded_csv_bytes(name):",
        '    """Decode one embedded CSV file and check its size and SHA-256."""',
        "    sha256, n_bytes, text = EMBEDDED_CSV[name]",
        '    raw = zlib.decompress(base64.b64decode("".join(text.split())))',
        "    assert len(raw) == n_bytes and hashlib.sha256(raw).hexdigest() == sha256, f\"{name}: embedded data are damaged\"",
        "    return raw",
        "",
        "",
        'print({name: f"{len(EMBEDDED_CSV[name][2]) / 1e6:.2f} MB of text" for name in EMBEDDED_CSV})',
    ]
    return "\n".join(parts)


def build():
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": KERNEL, "display_name": "Python (coe305-p2)", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for src in sorted(SRC_DIR.glob("*.py")):
        for kind, text in parse_source(src):
            if kind == "code" and text.strip() == EMBED_MARKER:
                text = embedded_data_cell()
            cell = nbformat.v4.new_markdown_cell(text) if kind == "markdown" else nbformat.v4.new_code_cell(text)
            nb.cells.append(cell)
    # Stable cell ids keep git diffs small.
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{i:03d}"
    return nb


def execute(nb, workdir):
    client = NotebookClient(nb, timeout=None, kernel_name=KERNEL, record_timing=False,
                            resources={"metadata": {"path": str(workdir)}})
    start = time.perf_counter()
    client.execute()
    return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-execute", action="store_true")
    parser.add_argument("--fresh-check", action="store_true")
    args = parser.parse_args()

    nb = build()
    print(f"{len(nb.cells)} cells from {len(list(SRC_DIR.glob('*.py')))} source files")
    if args.fresh_check:
        workdir = Path(tempfile.mkdtemp(prefix="coe305_fresh_"))
        try:
            seconds = execute(nb, workdir)
            print(f"fresh-folder run OK in {seconds:.0f} s ({workdir}): created {sorted(p.name for p in workdir.iterdir())}")
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        return
    if not args.no_execute:
        seconds = execute(nb, ROOT)
        print(f"executed in {seconds:.0f} s")
    nbformat.write(nb, NOTEBOOK)
    print(f"wrote {NOTEBOOK.name}: {NOTEBOOK.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
