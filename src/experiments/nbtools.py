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
    "## Group 06 IndomaretLabtekV\n\n"
    "- Mishael Gilland (18224005)\n"
    "- Irghi Satya Priangga (18224041)\n"
    "- Levina Nathania Bunardi (18224057)\n"
    "- Tiara Kusuma Wardhani (18224059)\n"
    "- Riantama Putra (18224061)"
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
