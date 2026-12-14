"""CLI defaults that silently changed what a reported number means.

Both defects here share a shape: a default that looked harmless, was never
tested, and moved a headline metric by more than any modelling change in this
project. The first is --max-features; the second is the GNN subcommand's split.

--max-features must mean what scikit-learn meant by it, which differed by task.

scikit-learn dropped the "auto" keyword in 1.3 because it was ambiguous: for a
RandomForestClassifier it meant sqrt(n_features), but for a RandomForestRegressor
it meant *every* feature. Collapsing both to "sqrt" underfits a regression on
sparse fingerprints badly -- a random 45 of 2048 mostly-zero bits carries almost
no signal -- and the CLI default is "auto", so every documented regression run
was affected. Measured on ESOL over three scaffold splits, R2 0.616 +- 0.012
with "sqrt" against 0.793 +- 0.004 with every feature.
"""
import numpy as np
import pytest

from caddack.qsar.train_qsar import _parse_max_features


def test_auto_means_every_feature_for_regression():
    assert _parse_max_features("auto", "regression") == 1.0


def test_auto_means_sqrt_for_classification():
    assert _parse_max_features("auto", "classification") == "sqrt"


def test_auto_defaults_to_the_regression_meaning():
    """The default argument matters: a caller that forgets the task gets the
    setting that does not quietly destroy a regression."""
    assert _parse_max_features("auto") == 1.0


@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize("keyword", ["sqrt", "log2"])
def test_explicit_keywords_pass_through_unchanged(keyword, task):
    assert _parse_max_features(keyword, task) == keyword


def test_a_count_becomes_an_int_and_a_fraction_stays_a_float():
    # sklearn reads an int as a number of features and a float as a fraction,
    # so 45 and 0.5 must not be coerced into each other.
    assert _parse_max_features("45") == 45
    assert isinstance(_parse_max_features("45"), int)
    assert _parse_max_features("0.5") == 0.5
    assert isinstance(_parse_max_features("0.5"), float)


def test_one_stays_a_float_meaning_all_features():
    """1 as an int would mean a single feature, which is the opposite."""
    v = _parse_max_features("1.0")
    assert v == 1.0 and isinstance(v, float)


def test_an_unknown_keyword_is_handed_to_sklearn_to_reject():
    assert _parse_max_features("nonsense") == "nonsense"


def test_sqrt_actually_underfits_a_sparse_fingerprint_regression():
    """The behavioural half: not just the mapping, but that it matters.

    A sparse high-dimensional problem where only a handful of columns carry the
    signal. Choosing sqrt(n) columns per split rarely sees them.
    """
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestRegressor

    rng = np.random.default_rng(0)
    n, d = 400, 400
    X = (rng.random((n, d)) < 0.02).astype(float)      # ~2% bits set, as ECFP is
    signal = X[:, :4] @ np.array([3.0, -2.0, 1.5, 2.5])
    y = signal + 0.05 * rng.standard_normal(n)
    Xtr, Xte, ytr, yte = X[:300], X[300:], y[:300], y[300:]

    def r2(max_features):
        m = RandomForestRegressor(n_estimators=120, random_state=0,
                                  max_features=max_features)
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        return 1.0 - ((yte - p) ** 2).sum() / ((yte - yte.mean()) ** 2).sum()

    assert r2(_parse_max_features("auto", "regression")) > r2("sqrt") + 0.05


# --- the GNN CLI must not quietly pick the flattering split ------------------
# train_from_csv defaults to split="random" for backwards compatibility, and the
# train-gnn subcommand did not pass the argument at all, so every CLI run used a
# random split while the rest of the project reports against scaffold splits.
# On ESOL at three epochs that is R2 +0.52 against -0.22 -- the choice decides
# the sign, let alone the value.

def _train_gnn_parser():
    import argparse

    from caddack.gnn.cli_train_gnn import add_cli

    ap = argparse.ArgumentParser()
    add_cli(ap.add_subparsers(dest="cmd"))
    return ap


def test_train_gnn_defaults_to_a_scaffold_split():
    args = _train_gnn_parser().parse_args(["train-gnn", "--csv", "x.csv"])
    assert args.split == "scaffold"


def test_train_gnn_can_ask_for_a_random_split():
    args = _train_gnn_parser().parse_args(
        ["train-gnn", "--csv", "x.csv", "--split", "random"])
    assert args.split == "random"


def test_train_gnn_forwards_the_split_and_reports_it(monkeypatch, capsys):
    """The split has to reach train_from_csv and come back out in the report."""
    import json

    from caddack.gnn import cli_train_gnn

    seen = {}

    def fake_train(**kw):
        seen.update(kw)
        return {"mae": 1.0, "r2": 0.5}

    monkeypatch.setattr(cli_train_gnn, "train_from_csv", fake_train)
    args = _train_gnn_parser().parse_args(
        ["train-gnn", "--csv", "x.csv", "--split", "scaffold"])
    args.func(args)

    assert seen["split"] == "scaffold"
    printed = json.loads(capsys.readouterr().out)
    assert printed["split"] == "scaffold"
