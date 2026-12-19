"""SQLite relational OEM & aftermarket spare-parts compatibility catalog."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.taxonomy import (
    GENERATION_LABELS,
    PAINT_COLORS,
    VALID_BODY_FOR_MODEL,
    VALID_GENS_FOR_MODEL,
)

DEFAULT_DB_PATH = Path("data/autopart_catalog.db")


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_and_seed_database(
    db_path: str | Path = DEFAULT_DB_PATH,
    force_reseed: bool = False,
) -> int:
    """Create the parts schema and seed realistic VW compatible SKUs."""
    db_path = Path(db_path)
    if db_path.exists() and not force_reseed:
        with get_connection(db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM parts").fetchone()[0]
            if count > 0:
                return int(count)

    with get_connection(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS parts")
        conn.execute(
            """
            CREATE TABLE parts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                oem_code TEXT NOT NULL,
                model_family TEXT NOT NULL,
                generation TEXT NOT NULL,
                body_type TEXT NOT NULL,
                color TEXT NOT NULL,
                price_usd REAL NOT NULL,
                in_stock INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        conn.execute(
            "CREATE INDEX idx_parts_lookup ON parts (model_family, generation, body_type, color)"
        )

        rows: List[Tuple[str, str, str, str, str, str, str, str, float, int]] = []
        sku_idx = 1000

        for model, gens in VALID_GENS_FOR_MODEL.items():
            bodies = VALID_BODY_FOR_MODEL[model]
            m_code = model[:3].upper()

            for gen in gens:
                gen_parts = gen.replace("t_cross_", "tcross_").split("_")
                g_short = gen_parts[1].upper() if len(gen_parts) > 1 else gen[:4].upper()
                gen_human = GENERATION_LABELS.get(gen, gen)

                # 1. Mechanical / maintenance parts (body_type='ANY', color='ANY')
                mech_templates = [
                    ("Engine Oil Filter", "maintenance", f"04E-115-561-{g_short}", 16.50),
                    ("Cabin Air Filter (Activated Carbon)", "maintenance", f"5Q0-819-653-{g_short}", 22.00),
                    ("Front Brake Pad Set (OEM Spec)", "braking", f"5Q0-698-151-{g_short}", 68.00),
                    ("Front Wiper Blade Pair", "maintenance", f"5G1-998-002-{g_short}", 31.50),
                    ("LED Headlight Assembly (Left)", "lighting", f"5G1-941-035-{g_short}", 345.00),
                    ("Front Grille & Emblem Trim", "body_exterior", f"5G0-853-651-{g_short}", 129.00),
                ]
                for pname, cat, oem, price in mech_templates:
                    sku_idx += 1
                    rows.append(
                        (
                            f"APV-{m_code}-{g_short}-{sku_idx}",
                            f"VW {model.title()} {gen_human} {pname}",
                            cat,
                            oem,
                            model,
                            gen,
                            "ANY",
                            "ANY",
                            price,
                            1,
                        )
                    )

                # 2. Body-type specific parts (color='ANY')
                for body in bodies:
                    b_short = body[:3].upper()
                    body_templates = [
                        ("Rear Bumper Cover (Primed)", "body_exterior", f"5G6-807-417-{b_short}", 265.00),
                        ("Tail Light Assembly (Right)", "lighting", f"5G0-945-208-{b_short}", 189.00),
                        ("Rear Coil Spring Set", "suspension", f"5Q0-511-115-{b_short}", 118.00),
                    ]
                    for pname, cat, oem, price in body_templates:
                        sku_idx += 1
                        rows.append(
                            (
                                f"APV-{m_code}-{g_short}-{b_short}-{sku_idx}",
                                f"VW {model.title()} {gen_human} ({body.replace('_', ' ').title()}) {pname}",
                                cat,
                                oem,
                                model,
                                gen,
                                body,
                                "ANY",
                                price,
                                1,
                            )
                        )

                    # 3. Color-matched exterior panels & touch-up kits
                    for color in PAINT_COLORS:
                        c_short = color[:3].upper()
                        color_templates = [
                            (f"Pre-Painted Side Mirror Cap ({color.title()})", "body_exterior", f"5G0-857-537-{c_short}", 74.00),
                            (f"OEM Touch-Up Paint Pen ({color.title()})", "body_exterior", f"LST-0P2-{m_code}-{c_short}", 19.90),
                        ]
                        for pname, cat, oem, price in color_templates:
                            sku_idx += 1
                            rows.append(
                                (
                                    f"APV-{m_code}-{g_short}-{b_short}-{c_short}-{sku_idx}",
                                    f"VW {model.title()} {gen_human} {pname}",
                                    cat,
                                    oem,
                                    model,
                                    gen,
                                    body,
                                    color,
                                    price,
                                    1,
                                )
                            )

        conn.executemany(
            """
            INSERT INTO parts (
                sku, name, category, oem_code,
                model_family, generation, body_type, color,
                price_usd, in_stock
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        return len(rows)


def query_compatible_parts(
    model_family: str,
    generation: str,
    body_type: str,
    color: str,
    category: Optional[str] = None,
    limit: int = 20,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Filter compatible spare parts from SQLite using predicted vehicle attributes."""
    init_and_seed_database(db_path)

    query_spec = {
        "model_family": model_family,
        "generation": generation,
        "body_type": body_type,
        "color": color,
        "category": category or "ALL",
    }

    sql = """
        SELECT sku, name, category, oem_code, model_family, generation,
               body_type, color, price_usd, in_stock
        FROM parts
        WHERE model_family = ?
          AND generation = ?
          AND (body_type = ? OR body_type = 'ANY')
          AND (color = ? OR color = 'ANY')
    """
    params: List[Any] = [model_family, generation, body_type, color]

    if category and category != "ALL":
        sql += " AND category = ?"
        params.append(category)

    sql += """
        ORDER BY
            CASE WHEN color = ? THEN 0 ELSE 1 END,
            CASE WHEN body_type = ? THEN 0 ELSE 1 END,
            category,
            price_usd ASC
        LIMIT ?
    """
    params.extend([color, body_type, limit])

    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

    return {
        "query": query_spec,
        "match_count": len(rows),
        "parts": rows,
    }


def evaluate_part_lookup_precision_at_k(
    predictions: List[Dict[str, str]],
    ground_truths: List[Dict[str, str]],
    k: int = 5,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> float:
    """Compute Part Lookup Precision@K across a batch of test predictions.

    For each sample, retrieves the top-K SKUs for the predicted attributes and
    checks what fraction of those SKUs are truly compatible with the ground-truth
    (model_family, generation, body_type, color) tuple.
    """
    if not predictions or len(predictions) != len(ground_truths):
        return 0.0

    precisions: List[float] = []
    for pred, gt in zip(predictions, ground_truths):
        res = query_compatible_parts(
            model_family=pred["model_family"],
            generation=pred["generation"],
            body_type=pred["body_type"],
            color=pred["color"],
            limit=k,
            db_path=db_path,
        )
        retrieved = res["parts"]
        if not retrieved:
            precisions.append(0.0)
            continue

        hits = 0
        for part in retrieved:
            model_ok = part["model_family"] == gt["model_family"]
            gen_ok = part["generation"] == gt["generation"]
            body_ok = gt["body_type"] == "ANY" or part["body_type"] in ("ANY", gt["body_type"])
            color_ok = gt["color"] == "ANY" or part["color"] in ("ANY", gt["color"])
            if model_ok and gen_ok and body_ok and color_ok:
                hits += 1
        precisions.append(hits / len(retrieved))

    return float(sum(precisions) / len(precisions))
