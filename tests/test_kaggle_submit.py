import pandas as pd
import pytest

from src.kaggle.cv import DATA
from src.kaggle.submit import OUT, validate

CASES = [("classification_1", "cls"), ("classification_2", "cls"), ("regression_1", "reg"), ("regression_2", "reg")]


@pytest.mark.parametrize("name,task", CASES)
def test_submission_matches_sample(name, task):
    path = OUT / f"{name}.csv"
    if not path.exists() or not (DATA[task] / "sample_submission.csv").exists():
        pytest.skip("submission or Kaggle data not present")
    sub = pd.read_csv(path, dtype={"id": str})
    ss = pd.read_csv(DATA[task] / "sample_submission.csv", dtype={"id": str})
    validate(sub, ss, task)
    assert list(sub["id"]) == list(ss["id"])
