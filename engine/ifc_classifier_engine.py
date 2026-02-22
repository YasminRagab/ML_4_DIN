from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import ifcopenshell
from joblib import load

from .din_structure import load_din_structure
from .llm_validator import build_llm_prompt, classify_with_llm
from engine.assignment_mode_handler import AssignmentMode

from .din_rule_engine import flatten_level3_nodes, filter_possible_kgs
from .feature_extraction import extract_wall_features
from .classification_ifc import apply_din_hierarchy, should_overwrite
from .write_back import (
    upsert_pset_din276,
    get_existing_pset,
    read_pset_property,
    ensure_owner_history,
    manual_ensure_ifc_classification,
    manual_ensure_classification_reference,
    manual_assign_batch,
)


# ---------------------------------------------------------
# JSON CLASSIFIER
# ---------------------------------------------------------

def classify_json(json_path: str | Path, models_dir: str | Path):

    json_path = Path(json_path)
    models_dir = Path(models_dir)

    data = json.loads(json_path.read_text(encoding="utf-8"))

    rows = []
    for guid, props in data.items():
        row = props.copy()
        row["ifc_guid"] = guid
        rows.append(row)

    df = pd.DataFrame(rows)

    enc_data = load(models_dir / "enc_data.joblib")
    lgbm_model = load(models_dir / "Lgbm_model.joblib")
    feature_columns = json.loads(
        (models_dir / "feature_columns.json").read_text()
    )

    for col in feature_columns:
        if col not in df.columns:
            df[col] = None

    X = enc_data.transform(df[feature_columns])
    df["KG_Level3"] = lgbm_model.predict(X).astype(str)

    df = apply_din_hierarchy(df)

    return df.to_dict(orient="records")


# ---------------------------------------------------------
# REVIT JSON CLASSIFIER
# ---------------------------------------------------------

def classify_from_revit_json(data):

    models_dir = Path("models")

    enc_data = load(models_dir / "enc_data.joblib")
    lgbm_model = load(models_dir / "Lgbm_model.joblib")
    feature_columns = json.loads(
        (models_dir / "feature_columns.json").read_text()
    )

    df = pd.DataFrame(data)

    for col in feature_columns:
        if col not in df.columns:
            df[col] = None

    X = enc_data.transform(df[feature_columns])
    df["KG_Level3"] = lgbm_model.predict(X).astype(str)

    df = apply_din_hierarchy(df)

    return df[[
        "ifc_guid",
        "KG_Level1",
        "KG_Level2",
        "KG_Level3"
    ]].to_dict(orient="records")


# ---------------------------------------------------------
# MAIN IFC CLASSIFIER
# ---------------------------------------------------------

def classify_ifc(
    ifc_in: str | Path,
    ifc_out: str | Path,
    models_dir: str | Path,
    pset_name: str = "Pset_DIN276",
    confidence_threshold: float = 0.6,
    default_assignment_mode: str = "ML_Automatic",
    use_llm: bool = False,
    write_classification_relationship: bool = True,
):

    ifc_in = Path(ifc_in)
    ifc_out = Path(ifc_out)
    models_dir = Path(models_dir)

    # ---------------- Load ML ----------------
    enc_data = load(models_dir / "enc_data.joblib")
    lgbm_model = load(models_dir / "Lgbm_model.joblib")
    feature_columns = json.loads(
        (models_dir / "feature_columns.json").read_text()
    )

    # ---------------- Open IFC ----------------
    model = ifcopenshell.open(str(ifc_in))
    walls = model.by_type("IfcWall") + model.by_type("IfcWallStandardCase")
    elem_by_guid = {w.GlobalId: w for w in walls}

    # ---------------- Extract features ----------------
    df = extract_wall_features(model)

    for col in feature_columns:
        if col not in df.columns:
            df[col] = None

    # ---------------- ML Prediction ----------------
    X = enc_data.transform(df[feature_columns])
    df["KG_Level3"] = lgbm_model.predict(X).astype(str)

    if hasattr(lgbm_model, "predict_proba"):
        df["Confidence"] = lgbm_model.predict_proba(X).max(axis=1)
    else:
        df["Confidence"] = None

    df["PredictionSource"] = "ML"
    df["AssignmentMode"] = default_assignment_mode
    df["NeedsReview"] = False

    # -------------------------------------------------
    # REVIEW LOGIC (NO IGNORE ANYMORE)
    # -------------------------------------------------

    for i, row in df.iterrows():

        confidence = row.get("Confidence")

        if confidence is not None and confidence < confidence_threshold:
            df.at[i, "AssignmentMode"] = "Review"
            df.at[i, "PredictionSource"] = "ML_LowConfidence"
            df.at[i, "NeedsReview"] = True

    # ---------------- Apply hierarchy ----------------
    df = apply_din_hierarchy(df)

    # -------------------------------------------------
    # WRITE BACK TO IFC (ALWAYS WRITE)
    # -------------------------------------------------

    written = 0

    for _, row in df.iterrows():

        guid = row["ifc_guid"]
        el = elem_by_guid.get(guid)
        if el is None:
            continue

        upsert_pset_din276(
            model,
            el,
            row,
            pset_name,
            model_name="LightGBM",
            method_name="IFC->Features->ML",
        )

        written += 1

    # ---------------- Classification relationship ----------------
    if write_classification_relationship:

        owner_history = ensure_owner_history(model)
        din276_cls = manual_ensure_ifc_classification(
            model,
            "DIN 276",
            "DIN 276",
            "DIN 276:2018-12",
        )

        kg_to_elements = {}
        for _, row in df.iterrows():
            kg = row["KG_Level3"]
            guid = row["ifc_guid"]
            el = elem_by_guid.get(guid)
            if el and kg:
                kg_to_elements.setdefault(str(kg), []).append(el)

        for kg, elements in kg_to_elements.items():

            ref = manual_ensure_classification_reference(
                model,
                din276_cls,
                kg,
                ref_name=f"DIN276 {kg}",
            )

            manual_assign_batch(
                model,
                ref,
                elements,
                owner_history=owner_history,
            )

    model.write(str(ifc_out))

    # ---------------- Summary ----------------

    ml_count = int((df["PredictionSource"] == "ML").sum())
    review_count = int((df["NeedsReview"] == True).sum())

    avg_conf = (
        float(df["Confidence"].mean())
        if df["Confidence"].notna().any()
        else None
    )

    distribution = df["KG_Level3"].value_counts().to_dict()

    elements = df[["ifc_guid", "KG_Level3", "NeedsReview"]].rename(
        columns={"KG_Level3": "Predicted_KG"}
    ).to_dict(orient="records")

    csv_path = ifc_out.with_suffix(".csv")
    df.to_csv(csv_path, index=False)

    return {
        "walls_total": int(len(df)),
        "written": int(written),
        "ml_count": ml_count,
        "review_count": review_count,
        "avg_confidence": avg_conf,
        "distribution": distribution,
        "elements": elements,
        "csv_output": str(csv_path),
        "output": str(ifc_out),
    }