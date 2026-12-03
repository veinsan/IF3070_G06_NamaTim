"""Replay the train-only pricing diagnostic: python -m src.kaggle.audit_reg_market."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import ndtr
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
PRICE_GROUP = {
    **dict.fromkeys(["Gelandang Kiri", "Gelandang Kanan", "Penyerang Sayap Kiri",
                     "Penyerang Sayap Kanan", "Gelandang Serang", "Gelandang Tengah",
                     "Penyerang Tengah"], "attack"),
    "Gelandang Bertahan": "Bek Tengah", "Bek Kiri": "FB", "Bek Kanan": "FB",
}


def price_likelihood(frame, position, train, valid, candidates, column, bandwidth, n_neighbors=100, scale=1.3, floor=.03):
    """Estimate relative price compatibility for each candidate using fold training rows."""
    values = frame[column].to_numpy()
    usable = np.isfinite(values) & (values > 0)
    train = train[usable[train]]
    observed = usable[valid]
    rows = valid[observed]
    age = frame.usia.to_numpy()
    potential = frame.potensi.to_numpy()
    target = frame.target.to_numpy()

    def coordinates(index, rating):
        gap = np.clip(potential[index] - rating, 0, 12)
        return np.column_stack((age[index] * .45, rating * 1.8, gap * .32, position[index]))

    tree = cKDTree(coordinates(train, target[train]))
    likelihood = np.ones(candidates.shape)
    for j in range(candidates.shape[1]):
        rating = candidates[observed, j, None]
        distance, neighbor_index = tree.query(coordinates(rows, rating[:, 0]), k=n_neighbors)
        neighbors = train[neighbor_index]
        slope = np.where(rating >= 72, .24, .14)
        adjusted = np.log(values[neighbors]) + (rating - target[neighbors]) * slope
        weight = np.exp(-.5 * (distance / scale) ** 2)
        weight /= np.maximum(weight.sum(axis=1, keepdims=True), 1e-60)
        error = (np.log(values[rows, None]) - adjusted) / bandwidth
        likelihood[observed, j] = floor + (weight * np.exp(-.5 * error**2)).sum(axis=1)
    return likelihood


def main():
    frame = pd.read_csv(ROOT / "data/t2-if3070-r-2026-2027/train.csv", dtype={"id": str})
    with np.load(ROOT / "output/eda/oof_r4_reg.npz", allow_pickle=True) as archive:
        assert np.array_equal(archive["id"], frame.id) and np.array_equal(archive["y"], frame.target)
        latent = archive["oof"]
    age, potential, target = (frame[col].to_numpy() for col in ["usia", "potensi", "target"])
    roles = frame.posisi_utama.fillna("?")
    position = pd.get_dummies(roles.replace(PRICE_GROUP)).to_numpy() * 2.
    market_present = frame.nilai_pasar.gt(0).to_numpy()
    scores = []
    for seed in range(3):
        for train, valid in KFold(5, shuffle=True, random_state=seed).split(frame):
            estimate = latent[valid, seed, None]
            candidates = np.round(estimate) + np.arange(-3, 4)
            sigma = np.where(roles.iloc[valid].isin(["?", "Kiper"]), .26, .21)[:, None]
            prior = ndtr((candidates + .5 - estimate) / sigma) - ndtr((candidates - .5 - estimate) / sigma)
            outside = ((candidates > potential[valid, None] + 1) |
                       ((age[valid, None] >= 29) & (candidates < potential[valid, None] - 1)))
            prior *= np.where(outside, .06, 1.)
            market = price_likelihood(frame, position, train, valid, candidates, "nilai_pasar", .04)
            clause = price_likelihood(frame, position, train, valid, candidates, "klausul_pelepasan", .18)
            clause_power = np.where(market_present[valid, None], .15, .3)
            fold_scores = []
            for weights in [prior, prior * market**1.8 * clause**clause_power]:
                prediction = np.clip((weights * candidates).sum(1) / weights.sum(1), 47, 91)
                fold_scores.append(np.mean((prediction - target[valid])**2)**.5)
            scores.append(fold_scores)
    scores = np.asarray(scores)
    print("seed means [baseline, pricing]", scores.reshape(3, 5, 2).mean(1))
    print("fold means", scores.mean(0), "folds improved", sum(scores[:, 1] < scores[:, 0]))


if __name__ == "__main__":
    main()
