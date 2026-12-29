from scanopera import labels


def test_month_uses_french_name():
    assert labels.month("2026-08") == "août 2026"


def test_unknown_product_keeps_its_name():
    assert labels.product("Produit inconnu") == "Produit inconnu"
