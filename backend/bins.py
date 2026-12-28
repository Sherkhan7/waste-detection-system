"""Waste class -> bin mapping. Edit to match your dataset's classes."""

# Colours follow Turkey's zero-waste (Sifir Atik) scheme.
BINS = {
    "paper":   {"name": "Blue bin",   "color": "#2f7de1", "text": "#fff", "accepts": "Paper & cardboard"},
    "plastic": {"name": "Yellow bin", "color": "#f5c518", "text": "#111", "accepts": "Plastic packaging"},
    "glass":   {"name": "Green bin",  "color": "#2e9e5b", "text": "#fff", "accepts": "Glass bottles & jars"},
    "can":     {"name": "Gray bin",   "color": "#9aa0a8", "text": "#111", "accepts": "Metal cans & tins"},
    "organic": {"name": "Brown bin",  "color": "#8b5a2b", "text": "#fff", "accepts": "Food waste"},
    "general": {"name": "Black bin",  "color": "#2b2d31", "text": "#fff", "accepts": "Non-recyclable waste"},
}

# Maps raw model labels (e.g. TACO / COCO-style names) to the classes above.
LABEL_ALIASES = {
    "bottle": "plastic", "plastic bottle": "plastic", "cup": "plastic", "bag": "plastic",
    "metal": "can", "tin": "can", "carton": "paper", "cardboard": "paper",
    "newspaper": "paper", "wine glass": "glass", "jar": "glass",
    "banana": "organic", "apple": "organic", "orange": "organic", "food": "organic",
}


def resolve(label: str) -> dict:
    key = LABEL_ALIASES.get(label.lower(), label.lower())
    if key not in BINS:
        key = "general"
    return {"waste_class": key, "bin": BINS[key], "fact": ""}  # "fact" stays so the API format does not change
