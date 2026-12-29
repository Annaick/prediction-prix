import numpy as np
import pandas as pd
import pytest

from scanopera import data, features


def raw(prices, months, **over):
    base = {"admin1": "A", "market": "M", "latitude": -19.0, "longitude": 47.0, "category": "c",
            "commodity": "Riz", "unit": "KG", "pricetype": "Retail", "currency": "MGA"} | over
    return pd.DataFrame([{**base, "date": f"{m}-15", "price": p} for p, m in zip(prices, months, strict=False)])


def test_month_index_crosses_the_year():
    assert data.parse_month("2025-01") - data.parse_month("2024-12") == 1
    assert data.month_label(data.parse_month("2024-12")) == "2024-12"


def test_clean_keeps_retail_and_one_price_per_month():
    df = pd.concat([raw([100, 110], ["2024-01", "2024-01"]), raw([50], ["2024-01"], pricetype="Producer"),
                    raw([0], ["2024-02"])])
    assert data.clean(df)["price"].tolist() == [110]


def test_clean_rejects_a_file_without_price():
    with pytest.raises(ValueError, match="price"):
        data.clean(raw([1], ["2024-01"]).drop(columns="price"))


def test_targets_match_the_distance_in_months():
    feats = features.build(data.clean(raw([100, 120, 150], ["2024-01", "2024-02", "2024-04"])))
    table = features.add_targets(feats, 3)
    pairs = table[["horizon", "price", "future_price"]].values.tolist()
    assert pairs == [[1, 100, 120], [2, 120, 150], [3, 100, 150]]
    assert table["target"].iloc[0] == pytest.approx(np.log(1.2))


def test_features_do_not_use_the_future():
    months = ["2024-01", "2024-02", "2024-03"]
    a = features.build(data.clean(raw([100, 120, 150], months)))
    b = features.build(data.clean(raw([100, 120, 999], months)))
    pd.testing.assert_frame_equal(a[a.t < a.t.max()], b[b.t < b.t.max()])


def test_with_price_matches_a_full_rebuild():
    other = raw([200, 210], ["2024-01", "2024-02"], market="N")
    third = raw([90, 95], ["2024-01", "2024-02"], market="O")
    full = lambda p: features.build(data.clean(pd.concat([raw([100, p], ["2024-01", "2024-02"]), other, third])))
    pick = lambda f: f[(f.market == "M") & (f.t == f.t.max())]
    moved = features.with_price(pick(full(120)), 130)
    # M reste le prix médian : les variables propres à la série doivent être identiques.
    for col in ("log_price", "change_1m"):
        assert moved[col].iloc[0] == pytest.approx(pick(full(130))[col].iloc[0])
