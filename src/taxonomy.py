"""Domain taxonomy, attribute label spaces, and VW compatibility rules."""

from __future__ import annotations

from typing import Dict, List

MODEL_FAMILIES: List[str] = [
    "amarok",
    "caddy",
    "golf",
    "jetta",
    "passat",
    "polo",
    "scirocco",
    "t-cross",
    "tiguan",
    "touareg",
]

# Exact VW model -> generation folder taxonomy (synced with data/real_cars/)
VALID_GENS_FOR_MODEL: Dict[str, List[str]] = {
    "amarok": [
        "amarok_2010_2022",
        "amarok_2022_2026",
    ],
    "caddy": [
        "caddy_gen1_1979_1992",
        "caddy_gen2_1992_2003",
        "caddy_gen3_2003_2020",
        "caddy_gen4_2020_2026",
    ],
    "golf": [
        "golf_mk1_1974_1983",
        "golf_mk2_1983_1992",
        "golf_mk3_1991_1997",
        "golf_mk4_1997_2003",
        "golf_mk5_2003_2008",
        "golf_mk6_2009_2012",
        "golf_mk7_2012_2019",
        "golf_mk8_2019_2026",
    ],
    "jetta": [
        "jetta_1999_2005",
        "jetta_2005_2010",
        "jetta_2010_2018",
        "jetta_2018_2026",
    ],
    "passat": [
        "passat_b4_1993_1997",
        "passat_b5_1996_2005",
        "passat_b6_2005_2010",
        "passat_b7_2010_2014",
        "passat_b8_2015_2022",
        "passat_b9_2023_2026",
    ],
    "polo": [
        "polo_mk1_1975_1981",
        "polo_mk2_1981_1994",
        "polo_mk3_1994_2001",
        "polo_mk4_2001_2009",
        "polo_mk5_2009_2017",
        "polo_mk6_2017_2026",
    ],
    "scirocco": [
        "scirocco_1974_1981",
        "scirocco_1981_1992",
        "scirocco_2008_2017",
    ],
    "t-cross": [
        "t_cross_gen1_2018_2026",
    ],
    "tiguan": [
        "tiguan_gen1_2007_2016",
        "tiguan_gen2_2016_2024",
        "tiguan_gen3_2024_2026",
    ],
    "touareg": [
        "touareg_2002_2010",
        "touareg_2010_2018",
        "touareg_2018_2026",
    ],
}

GENERATIONS: List[str] = [
    gen for model in MODEL_FAMILIES for gen in VALID_GENS_FOR_MODEL[model]
]

BODY_TYPES: List[str] = [
    "hatchback",
    "sedan",
    "variant_wagon",
    "suv",
    "pickup",
]

PAINT_COLORS: List[str] = [
    "white",
    "black",
    "silver",
    "grey",
    "blue",
    "red",
]

VIEWPOINTS: List[str] = [
    "front",
    "rear",
    "side",
    "three_quarter_front",
    "three_quarter_rear",
]

HEAD_SPECS: Dict[str, List[str]] = {
    "model_family": MODEL_FAMILIES,
    "generation": GENERATIONS,
    "body_type": BODY_TYPES,
    "color": PAINT_COLORS,
    "viewpoint": VIEWPOINTS,
}

HEAD_DISPLAY_NAMES: Dict[str, str] = {
    "model_family": "Model Family",
    "generation": "Generation / Era",
    "body_type": "Body Type",
    "color": "Exterior Paint Color",
    "viewpoint": "Camera Viewpoint (Aux)",
}

# Realistic VW model -> valid body type mapping for hierarchical filtering
VALID_BODY_FOR_MODEL: Dict[str, List[str]] = {
    "amarok": ["pickup"],
    "caddy": ["variant_wagon"],
    "golf": ["hatchback", "variant_wagon"],
    "jetta": ["sedan"],
    "passat": ["sedan", "variant_wagon"],
    "polo": ["hatchback", "sedan"],
    "scirocco": ["hatchback"],
    "t-cross": ["suv"],
    "tiguan": ["suv"],
    "touareg": ["suv"],
}

COLOR_HEX: Dict[str, str] = {
    "white": "#F4F5F7",
    "black": "#1E2228",
    "silver": "#C2C8D0",
    "grey": "#6E7681",
    "blue": "#1F5AA6",
    "red": "#C62828",
}


def _format_gen_label(gen_key: str) -> str:
    parts = gen_key.split("_")
    # Handle t_cross_gen1_2018_present vs golf_mk7_2012_2019
    if gen_key.startswith("t_cross_"):
        model_part = "T-Cross"
        rest = parts[2:]
    else:
        model_part = parts[0].title()
        rest = parts[1:]
    if len(rest) >= 3:
        era = rest[0].upper() if rest[0].startswith("b") else rest[0].title()
        years = f"{rest[1]}–{rest[2].title()}"
        return f"{model_part} {era} ({years})"
    if len(rest) == 2:
        return f"{model_part} ({rest[0]}–{rest[1]})"
    return gen_key.replace("_", " ").title()


GENERATION_LABELS: Dict[str, str] = {
    gen: _format_gen_label(gen) for gen in GENERATIONS
}


def check_viewpoint_ambiguity(viewpoint: str, generation: str) -> str | None:
    """Flag when a rear-only view cannot reliably separate front-facelift differences."""
    if viewpoint in ("rear", "three_quarter_rear") and any(
        tag in generation for tag in ("mk7", "b8", "gen2")
    ):
        return (
            "Rear-angle photo detected: mid-cycle facelift front bumper/headlight "
            "fitment differences may require front-view confirmation."
        )
    return None
