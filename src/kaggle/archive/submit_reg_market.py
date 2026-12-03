"""Build the experimental CSV from the pricing audit using full-train references."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from src.kaggle.audit_reg_market import PRICE_GROUP, price_likelihood
from src.kaggle.models import LinearRegressionGD
from src.kaggle.prep import RegPrep
from src.kaggle.submit import REG_PREP, read, validate, write


def market_predictions(train, target, test):
    """Fit the audit's latent regression on train and weight its candidates by price."""
    prep = RegPrep(**REG_PREP).fit(train, target)
    model = LinearRegressionGD(penalty="l1", alpha=2e-4, n_iter=20000, tol=1e-7)
    model.fit(prep.transform(train), target.astype(float))
    latent = np.clip(model.predict(prep.transform(test)), 47, 91)[:, None]
    # Stack rows for indexed access only. Reference labels and position levels come from train.
    frame = pd.concat([train.assign(target=target), test], ignore_index=True)
    roles = frame.posisi_utama.fillna("?")
    groups = roles.replace(PRICE_GROUP)
    levels = sorted(groups.iloc[:len(train)].unique())
    position = pd.get_dummies(pd.Categorical(groups, categories=levels)).to_numpy() * 2.
    reference = np.arange(len(train))
    query = np.arange(len(train), len(frame))
    candidates = np.round(latent) + np.arange(-3, 4)
    sigma = np.where(roles.iloc[query].isin(["?", "Kiper"]), .26, .21)[:, None]
    prior = ndtr((candidates + .5 - latent) / sigma) - ndtr((candidates - .5 - latent) / sigma)
    potential = test.potensi.to_numpy()[:, None]
    outside = ((candidates > potential + 1) |
               ((test.usia.to_numpy()[:, None] >= 29) & (candidates < potential - 1)))
    prior *= np.where(outside, .06, 1.)
    market = price_likelihood(frame, position, reference, query, candidates, "nilai_pasar", .04)
    clause = price_likelihood(frame, position, reference, query, candidates, "klausul_pelepasan", .18)
    clause_power = np.where(test.nilai_pasar.gt(0).to_numpy()[:, None], .15, .3)
    weights = prior * market**1.8 * clause**clause_power
    return np.clip((weights * candidates).sum(1) / weights.sum(1), 47, 91)


def main():
    train, target, test, sample = read("reg")
    # one BLAS thread, as in the notebook: the uploaded file (public 0.29583) is reproduced byte for byte
    with threadpool_limits(limits=1, user_api="blas"):
        predictions = market_predictions(train, target, test)
    path, digest = write("regression_market_experimental", "reg", predictions, test, sample)
    saved = pd.read_csv(path, dtype={"id": str})
    validate(saved, sample, "reg")
    assert saved.id.equals(sample.id)
    print(path, len(saved), digest)


if __name__ == "__main__":
    main()
