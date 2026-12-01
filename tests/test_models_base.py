import numpy as np

from src.models.base import SaveLoadMixin


class _Dummy(SaveLoadMixin):
    def fit(self, X, y):
        self.coef_ = np.linalg.lstsq(X, y, rcond=None)[0]
        return self

    def predict(self, X):
        return X @ self.coef_


def test_save_load_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20, 3)), rng.normal(size=20)
    model = _Dummy().fit(X, y)
    path = tmp_path / "dummy.pkl"
    model.save(path)
    restored = _Dummy.load(path)
    assert type(restored) is _Dummy
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
