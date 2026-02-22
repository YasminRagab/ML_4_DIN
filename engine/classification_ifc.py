import pandas as pd
from .din_rule_engine import deterministic_kg_from_features


# ---------------------------------------------------------
# DIN HIERARCHY
# ---------------------------------------------------------

def kg_level1(kg):
    if kg is None:
        return None
    s = str(kg).strip()
    if not s.isdigit():
        return None
    s = s.zfill(3)
    return int(s[0]) * 100


def kg_level2(kg):
    if kg is None:
        return None
    s = str(kg).strip()
    if not s.isdigit():
        return None
    s = s.zfill(3)
    return int(s[:2]) * 10


def apply_din_hierarchy(df: pd.DataFrame) -> pd.DataFrame:

    df["KG_Level3"] = df["KG_Level3"].astype(str)

    df["KG_Level2"] = (
        df["KG_Level3"]
        .apply(kg_level2)
        .astype("Int64")
    )

    df["KG_Level1"] = (
        df["KG_Level3"]
        .apply(kg_level1)
        .astype("Int64")
    )

    return df


# ---------------------------------------------------------
# ASSIGNMENT MODE CONTROL
# ---------------------------------------------------------

def should_overwrite(existing_assignment_mode: str | None) -> bool:
    """
    Manual  → never overwrite
    Ignore  → never overwrite
    Others  → overwrite allowed
    """

    if not existing_assignment_mode:
        return True

    mode = str(existing_assignment_mode).strip()

    if mode in ["Manual", "Ignore"]:
        return False

    return True


def should_skip(existing_assignment_mode: str | None) -> bool:
    if not existing_assignment_mode:
        return False

    return str(existing_assignment_mode).strip() == "Ignore"


# ---------------------------------------------------------
# OPTIONAL: HARD RULE FIRST PASS
# ---------------------------------------------------------

def apply_deterministic_override(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply strict deterministic rule before ML if needed.
    """

    for i, row in df.iterrows():
        deterministic = deterministic_kg_from_features(row.to_dict())
        if deterministic:
            df.at[i, "KG_Level3"] = deterministic
            df.at[i, "PredictionSource"] = "RULE_DETERMINISTIC"
            df.at[i, "Confidence"] = 1.0

    return df