"""Tests de l'application complète, sur le modèle entraîné."""
import httpx
import pytest

from scanopera import data, service
from scanopera.service import get_forecaster


@pytest.fixture(scope="module")
def client():
    import app
    demo = app.launch(server_name="127.0.0.1", quiet=True)
    with httpx.Client(base_url=demo.local_url, timeout=30) as c:
        yield c
    demo.close()


@pytest.fixture(scope="module")
def known():
    f = get_forecaster()
    product = f.products()[0]
    return {"market": f.markets(product)[0], "product": product}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_interface_and_docs_are_served(client):
    assert "Prédiction prix Madagascar" in client.get("/config").json()["title"]
    assert client.get("/docs").status_code == 200
    assert "/predict" in client.get("/openapi.json").json()["paths"]


def test_model(client):
    response = client.get("/model")
    assert response.status_code == 200
    assert {"modele", "test"} <= response.json().keys()


def test_predict(client, known):
    p = client.post("/predict", json=known).json()
    assert 0 < p["low"] <= p["forecast_price"] <= p["high"]


def test_predict_with_a_given_price(client, known):
    p = client.post("/predict", json=known | {"price": 4321}).json()
    assert p["current_price"] == 4321


@pytest.mark.parametrize("price", [0, -5])
def test_predict_rejects_bad_price(client, known, price):
    assert client.post("/predict", json=known | {"price": price}).status_code == 422


def test_predict_unknown_market(client, known):
    assert client.post("/predict", json=known | {"market": "Nulle part"}).status_code == 404


def test_predict_targets_next_month_by_default(client, known):
    p = client.post("/predict", json=known).json()
    f = get_forecaster()
    assert p["forecast_month"] == f.months(known["market"], known["product"])[0] == data.month_label(service.next_month())


def test_predict_chosen_month(client, known):
    month = get_forecaster().months(known["market"], known["product"])[-1]
    assert client.post("/predict", json=known | {"month": month}).json()["forecast_month"] == month
    assert client.post("/predict", json=known | {"month": "2010-01"}).status_code == 422
    assert client.post("/predict", json=known | {"month": "janvier"}).status_code == 422


def test_default_month_stays_within_reach(known, monkeypatch):
    f = get_forecaster()
    monkeypatch.setattr(service, "next_month", lambda: data.parse_month("2040-01"))
    assert f.predict(known["market"], known["product"])["months_ahead"] == f.max_horizon


def test_series(client, known):
    assert known["product"] in client.get("/series").json()["products"]
    assert known["market"] in client.get("/series", params={"product": known["product"]}).json()["markets"]
