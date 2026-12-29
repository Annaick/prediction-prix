"""Noms français affichés à l'écran. Le modèle et l'API gardent les noms du PAM."""

PRODUCTS = {
    "Rice (local)": "Riz local", "Rice (imported)": "Riz importé", "Maize (crushed)": "Maïs concassé",
    "Cassava (dry)": "Manioc sec", "Cassava (fresh)": "Manioc frais", "Beans (haricot, red)": "Haricots rouges",
    "Beans (haricot, white)": "Haricots blancs", "Beans (niebe, red)": "Niébé rouge", "Beans (niebe, white)": "Niébé blanc",
    "Beans (niebe)": "Niébé", "Beans (pois de cap)": "Pois du Cap", "Groundnuts (Bambara)": "Pois bambara",
    "Oil (vegetable, packaged)": "Huile végétale (emballée)", "Oil (vegetable, imported)": "Huile végétale importée",
    "Oil (vegetable)": "Huile végétale", "Maize": "Maïs", "Sugar": "Sucre", "Wheat flour": "Farine de blé",
    "Fuel (kerosene)": "Pétrole lampant", "Fuel (diesel)": "Gasoil", "Fuel (petrol-gasoline)": "Essence",
}
MONTHS = ("janvier février mars avril mai juin juillet août septembre octobre novembre décembre").split()


def product(name: str) -> str:
    return PRODUCTS.get(name, name)


def unit(name: str) -> str:
    return {"KG": "kg", "L": "litre"}.get(name, name)


def month(label: str) -> str:
    """« 2026-08 » devient « août 2026 »."""
    year, number = label.split("-")
    return f"{MONTHS[int(number) - 1]} {year}"
