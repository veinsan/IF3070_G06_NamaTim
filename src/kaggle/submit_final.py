"""Write the final submissions with the same classes the final notebooks use (round 7).

    python -m src.kaggle.submit_final cls|reg

The classification fit runs with 2 BLAS threads and the regression fit with the library default, as in the notebooks,
so the files are byte-identical between this script and a notebook run. The sha256 of every uploaded file is kept in output/submissions/submitted.json.
"""
import json
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

from src.kaggle.cv import ROOT
from src.kaggle.final_cls import FinalKNN
from src.kaggle.final_reg import FinalLinReg
from src.kaggle.submit import read, validate, write

NAMES = {"cls": "classification_final", "reg": "regression_final"}
REGISTRY = ROOT / "output" / "submissions" / "submitted.json"


def predictions(task, train, y, test):
    if task == "reg":
        # the uploaded round 5b file was computed with the library's default thread count (blas_threads null in
        # submitted.json); a 60,000-step gradient descent changes in its last bits with the thread split
        return FinalLinReg().fit(train, y).predict(test)
    with threadpool_limits(limits=2):
        return FinalKNN().fit(train, y).predict_proba(test)[:, 1]


def main(task):
    train, y, test, sample = read(task)
    path, digest = write(NAMES[task], task, predictions(task, train, y, test), test, sample)
    saved = pd.read_csv(path, dtype={"id": str})
    validate(saved, sample, task)
    known = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    print(path, len(saved), digest, "| uploaded:", known.get(path.name, {}).get("sha256") == digest)


if __name__ == "__main__":
    main(sys.argv[1])
