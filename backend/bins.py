"""Waste class -> bin mapping and short facts. Edit to match your dataset's classes."""

# Colours follow Turkey's zero-waste (Sifir Atik) scheme.
BINS = {
    "paper":   {"name": "Blue bin",   "color": "#2f7de1", "text": "#fff", "accepts": "Paper & cardboard"},
    "plastic": {"name": "Yellow bin", "color": "#f5c518", "text": "#111", "accepts": "Plastic packaging"},
    "glass":   {"name": "Green bin",  "color": "#2e9e5b", "text": "#fff", "accepts": "Glass bottles & jars"},
    "can":     {"name": "Gray bin",   "color": "#9aa0a8", "text": "#111", "accepts": "Metal cans & tins"},
    "organic": {"name": "Brown bin",  "color": "#8b5a2b", "text": "#fff", "accepts": "Food waste"},
    "general": {"name": "Black bin",  "color": "#2b2d31", "text": "#fff", "accepts": "Non-recyclable waste"},
}

FACTS = {
    "paper":   "Recycling one tonne of paper saves about 17 trees' worth of fibre.",
    "plastic": "A plastic bottle can take around 450 years to break down.",
    "can":     "Recycling aluminium uses about 95% less energy than making it new.",
    "glass":   "Glass can be recycled again and again without losing quality.",
    "organic": "Food waste in landfill produces methane, a strong greenhouse gas.",
    "general": "Before binning it, ask: can this be reused, repaired or avoided?",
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
    return {"waste_class": key, "bin": BINS[key], "fact": FACTS[key]}
