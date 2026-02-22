# ---------------------------------------------------------
# DIN RULE ENGINE (Upgraded – Deterministic First)
# ---------------------------------------------------------

def flatten_level3_nodes(din_structure: dict) -> dict:
    level3_nodes = {}

    def recurse(node):
        if "children" in node:
            for key, child in node["children"].items():
                if child.get("level") == 3:
                    level3_nodes[key] = child
                recurse(child)

    recurse(din_structure["hierarchy"]["300"])
    return level3_nodes


# ---------------------------------------------------------
# 1️⃣ HARD DETERMINISTIC CLASSIFICATION
# ---------------------------------------------------------

def deterministic_kg_from_features(row: dict) -> str | None:
    """
    Strict mapping when classification is 100% logically deducible.
    """

    is_ext = bool(row.get("IsExternal"))
    load = bool(row.get("LoadBearing"))
    typ = (row.get("Type") or "").lower()

    # Exterior
    if is_ext:
        if "stütze" in typ or "column" in typ:
            return "333"
        if load:
            return "331"
        return "332"

    # Interior
    if not is_ext:
        if "stütze" in typ or "column" in typ:
            return "343"
        if load:
            return "341"
        return "342"

    return None


# ---------------------------------------------------------
# 2️⃣ ONTOLOGY FILTER
# ---------------------------------------------------------

def filter_possible_kgs(row: dict, level3_nodes: dict) -> list:
    """
    Strict filtering based on:
    - location (lage)
    - load bearing (tragend)
    - type
    """

    candidates = []

    for kg, meta in level3_nodes.items():

        # Location check
        if meta.get("lage") == "außen" and not row.get("IsExternal"):
            continue
        if meta.get("lage") == "innen" and row.get("IsExternal"):
            continue

        # Load bearing check
        if "tragend" in meta:
            if bool(meta["tragend"]) != bool(row.get("LoadBearing")):
                continue

        # Type check (if defined)
        if meta.get("typ") == "wand":
            if "wall" not in str(row.get("Type", "")).lower():
                continue

        candidates.append(kg)

    return candidates


# ---------------------------------------------------------
# 3️⃣ VALIDATE ML OUTPUT
# ---------------------------------------------------------

def validate_ml_prediction(
    row: dict,
    ml_prediction: str,
    level3_nodes: dict
):
    """
    Returns:
        final_prediction,
        prediction_source,
        confidence_override (optional)
    """

    # Step 1: Deterministic override
    deterministic = deterministic_kg_from_features(row)
    if deterministic:
        return deterministic, "RULE_DETERMINISTIC", 1.0

    # Step 2: Ontology filtering
    candidates = filter_possible_kgs(row, level3_nodes)

    if candidates and ml_prediction not in candidates:

        # Single valid option → auto-fix
        if len(candidates) == 1:
            return candidates[0], "RULE_ONTOLOGY", 1.0

        # Multiple → needs LLM
        return None, "NEEDS_LLM", None

    # ML valid
    return ml_prediction, "ML_VALIDATED", None