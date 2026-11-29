"""Shared helpers for the notebook builder scripts (skill/notebook workflow)."""
import json
import sys
from pathlib import Path
from uuid import uuid4

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HR = "---"
_ids = iter(range(10 ** 6))


def _id():
    # deterministic cell ids, so rebuilding the notebook gives the same file
    return f"c{next(_ids):05d}"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "id": _id(), "metadata": {}, "source": source}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "id": _id(), "metadata": {}, "outputs": [], "source": source}


def section(title: str, anchor: str) -> dict:
    return md(f"{HR}\n\n# {title} <a name=\"{anchor}\"></a>\n\n{HR}")


TOC = (
    f"{HR}\n\n"
    "## Table of Contents\n\n"
    "1. [**Introduction**](#1)\n"
    "2. [**Initialization**](#2)\n"
    "3. [**Data Understanding (Optional)**](#3)\n"
    "4. [**Training and Validation Split**](#4)\n"
    "5. [**Data Preparation**](#5)\n"
    "6. [**Preparation Pipeline**](#6)\n"
    "7. [**Modeling and Validation**](#7)\n"
    "8. [**Comparison with scikit-learn**](#8)\n"
    "9. [**Saving and Loading Models**](#9)\n"
    "10. [**Kaggle Submission**](#10)\n"
    "11. [**Error Analysis**](#11)\n"
)

TEAM = (
    f"{HR}\n\n"
    "## Group 06 NamaTim\n\n"
    "- Mishael Gilland (18224005)\n"
    "- Irghi Satya Priangga (18224041)\n"
    "- Levina Nathania Bunardi (18224057)\n"
    "- Tiara Kusuma Wardhani (18224059)\n"
    "- Riantama Putra (18224061)"
)


SRC = Path(__file__).resolve().parents[1] / "kaggle"


def inline(module: str, names=None) -> str:
    """Source of src/kaggle/<module>.py for a self-contained notebook cell: imports of src.* (also inside functions)
    and the `if __name__ == "__main__"` block are dropped, and the repository-root lookup through __file__ becomes the
    working directory. names: keep only these top-level definitions and assignments (None = the whole module)."""
    import ast
    import re
    text = (SRC / f"{module}.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("src."):
            continue
        if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
            continue
        if names is not None and not isinstance(node, (ast.Import, ast.ImportFrom)):
            # the root name a statement defines or changes: def/class name, NAME = ..., NAME[...] = ..., NAME.update(...)
            root = lambda e: root(e.value) if isinstance(e, (ast.Subscript, ast.Attribute)) else (
                root(e.func) if isinstance(e, ast.Call) else getattr(e, "id", None))
            if hasattr(node, "name"):
                ids = {node.name}
            elif isinstance(node, ast.Assign):
                ids = {root(e) for t in node.targets for e in (t.elts if isinstance(t, ast.Tuple) else [t])}
            elif isinstance(node, ast.Expr):
                ids = {root(node.value)}
            else:
                ids = set()
            if not ids & set(names):
                continue
        lines = text.splitlines()
        # keep the comment lines directly above a definition
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 1
        while start > 0 and lines[start - 1].lstrip().startswith("#"):
            start -= 1
        keep.append("\n".join(lines[start:node.end_lineno]))
    src = "\n\n".join(keep)
    src = re.sub(r"^\s*from src\.\S+ import [^\n]+\n", "", src, flags=re.M)
    src = src.replace("Path(__file__).resolve().parents[2]", "Path.cwd()")
    return f"# --- src/kaggle/{module}.py" + (f" ({', '.join(names)})" if names else "") + " ---\n" + src


SUBMIT_NAMES = ["_MONEY", "REG_PREP", "CLS_PREP", "CLS_PAIRS", "CLS_POOL", "RBF_ISO", "RBF_NCA", "RBF_PB", "LAP_NCA", "CLS_SVM", "FINAL",
                "Y_MIN", "Y_MAX", "sigma_rows", "support_rows", "svc_matrices", "validate", "write"]


def library_cells(extra):
    """Markdown + one code cell per inlined module, so the notebook runs without the repository (Kaggle).
    extra: [(module, names)] appended after the shared core (models, svm, knn, prep, cv, submit config)."""
    mods = [("models", None), ("svm", None), ("knn", None), ("prep", None),
            ("cv", ["SEEDS", "rmse", "score", "_one_fold", "make_splits", "repeated_cv", "paired"])] + list(extra) + \
           [("submit", SUBMIT_NAMES)]
    cells = [md(
        "## From-Scratch Library\n\n"
        "The from-scratch code lives in `src/kaggle/` in the repository. It is copied into the cells below when the "
        "notebook is built (`src/experiments/build_kaggle_*.py`), so the notebook runs on its own, on Kaggle or "
        "locally, without importing local modules. Each cell starts with the file it comes from. Only NumPy and the "
        "standard library are used inside the models; scikit-learn appears only for preprocessing (PCA, splines), "
        "the fold splitter, and metrics."
    )]
    cells += [code(inline(m, n)) for m, n in mods]
    return cells


def settings_code(slug: str, fig_sub: str, log_name: str, extra: str = "") -> str:
    """Settings cell: data from /kaggle/input/<slug> on Kaggle, data/<slug> in the repository otherwise."""
    return (
        f"SLUG = '{slug}'\n"
        "ON_KAGGLE = Path('/kaggle/input').exists()\n"
        "if ON_KAGGLE:\n"
        "    # the competition files are mounted under /kaggle/input, possibly behind a symlink: walk with followlinks and\n"
        "    # prefer the folder named after the competition slug\n"
        "    found = sorted((Path(r) for r, _, fs in os.walk('/kaggle/input', followlinks=True) if 'train.csv' in fs),\n"
        "                   key=lambda p: (SLUG not in str(p), str(p)))\n"
        "    if not found:\n"
        "        raise FileNotFoundError(f'no train.csv under /kaggle/input: {os.listdir(\"/kaggle/input\")}')\n"
        "    DATA_DIR = found[0]\n"
        "    ROOT = SUB_DIR = Path('/kaggle/working')\n"
        "else:\n"
        "    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'data' / SLUG).exists())\n"
        "    DATA_DIR, SUB_DIR = ROOT / 'data' / SLUG, ROOT / 'output' / 'submissions'\n"
        "\n"
        "class Settings:\n"
        "    SEED       = 42\n"
        "    SLUG, ON_KAGGLE, ROOT, DATA_DIR, SUB_DIR = SLUG, ON_KAGGLE, ROOT, DATA_DIR, SUB_DIR\n"
        "    OUTPUT_DIR = ROOT / 'output'\n"
        f"    FIG_DIR    = OUTPUT_DIR / '{fig_sub}'\n"
        "    MODEL_DIR  = OUTPUT_DIR / 'models'\n"
        + extra +
        "    SCRATCH    = '#2563EB'\n"
        "    SKLEARN    = '#F97316'\n"
        "    REFERENCE  = '#64748B'\n"
        "    POSITIVE   = '#DC2626'\n"
        "    NEGATIVE   = '#16A34A'\n"
        "\n"
        "CFG = Settings()\n"
        "for d in (CFG.OUTPUT_DIR, CFG.FIG_DIR, CFG.MODEL_DIR, CFG.SUB_DIR):\n"
        "    d.mkdir(parents=True, exist_ok=True)\n"
        "OUT = CFG.SUB_DIR  # write() of the submission helper saves here\n"
        "print('data:', CFG.DATA_DIR, '| Kaggle:', CFG.ON_KAGGLE)\n"
        "plt.rcParams.update({'figure.dpi': 100, 'savefig.dpi': 150, 'axes.titlesize': 14, 'axes.labelsize': 11})"
    )


def log_cell(results_file: Path) -> dict:
    """The experiment log (name, hypothesis, CV, fold scores) embedded as JSON when the notebook is built."""
    keep = ("name", "hypothesis", "cv", "std", "gap", "folds")
    rows = [json.loads(l) for l in open(results_file, encoding="utf-8")]
    rows = [{k: r[k] for k in keep if k in r} for r in rows]
    return code(
        "# experiment log of output/experiments/" + results_file.name + ", embedded when the notebook was built\n"
        "LOG_JSON = r'''" + json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "'''\n"
        "LOG = pd.DataFrame(json.loads(LOG_JSON)).drop_duplicates('name', keep='last').set_index('name')\n"
        "\n"
        "def cv_table(names):\n"
        "    return LOG.loc[names, ['hypothesis', 'cv', 'std', 'gap']].round(5)\n"
        "\n"
        "def paired_log(ref, other):\n"
        "    \"\"\"Paired difference other - ref over the 15 shared folds of two logged runs, with 2 standard errors.\"\"\"\n"
        "    return paired(dict(folds=LOG.loc[ref, 'folds']), dict(folds=LOG.loc[other, 'folds']))"
    )


def write_notebook(cells, out: Path):
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13.0"},
        },
        "cells": cells,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(cells)} cells -> {out}")
