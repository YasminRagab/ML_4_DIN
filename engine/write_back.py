from __future__ import annotations

import pandas as pd
import ifcopenshell
import ifcopenshell.api

# ---------------- PSET WRITE ----------------

def get_existing_pset(element, pset_name: str):
    for rel in getattr(element, "IsDefinedBy", []) or []:
        prop_def = getattr(rel, "RelatingPropertyDefinition", None)
        if prop_def and prop_def.is_a("IfcPropertySet") and prop_def.Name == pset_name:
            return prop_def
    return None

def read_pset_property(pset, prop_name: str):
    # IfcOpenShell stores properties in HasProperties; we can read by name
    if pset is None:
        return None
    for p in getattr(pset, "HasProperties", []) or []:
        if getattr(p, "Name", None) == prop_name:
            val = getattr(p, "NominalValue", None)
            return getattr(val, "wrappedValue", val)
    return None

def upsert_pset_din276(
    ifc_model,
    element,
    row: pd.Series,
    pset_name: str,
    model_name: str,
    method_name: str,
):
    existing_pset = get_existing_pset(element, pset_name)
    if existing_pset is None:
        pset = ifcopenshell.api.run("pset.add_pset", ifc_model, product=element, name=pset_name)
    else:
        pset = existing_pset

    props = {
        "KG_Level1": None if pd.isna(row.get("KG_Level1")) else int(row.get("KG_Level1")),
        "KG_Level2": None if pd.isna(row.get("KG_Level2")) else int(row.get("KG_Level2")),
        "KG_Level3": str(row.get("KG_Level3")) if row.get("KG_Level3") is not None else None,
        "NeedsReview": row.get("NeedsReview", False),
        "Confidence": None if row.get("Confidence") is None else float(row.get("Confidence")),
        "PredictionSource": str(row.get("PredictionSource") or "ML"),
        "AssignmentMode": str(row.get("AssignmentMode") or "ML_Automatic"),
        "DIN276_Model": model_name,
        "DIN276_Method": method_name,
    }

    ifcopenshell.api.run("pset.edit_pset", ifc_model, pset=pset, properties=props)
    return pset

# ---------------- IFC CLASSIFICATION WRITE (manual, IFC2X3-safe) ----------------

def ensure_owner_history(ifc_model):
    oh = ifc_model.by_type("IfcOwnerHistory")
    return oh[0] if oh else None

def manual_ensure_ifc_classification(ifc_model, name: str, source: str, edition: str):
    for c in ifc_model.by_type("IfcClassification"):
        if getattr(c, "Name", None) == name:
            return c
    return ifc_model.create_entity(
        "IfcClassification",
        Source=source,
        Edition=edition,
        EditionDate=None,
        Name=name,
    )

def manual_ensure_classification_reference(ifc_model, classification, code, ref_name=None):

    code = str(code)
    schema = ifc_model.schema.upper()

    for r in ifc_model.by_type("IfcClassificationReference"):
        if getattr(r, "ReferencedSource", None) == classification:
            if (
                getattr(r, "ItemReference", None) == code
                or getattr(r, "Identification", None) == code
            ):
                return r

    if schema.startswith("IFC4"):
        # IFC4 uses Identification
        return ifc_model.create_entity(
            "IfcClassificationReference",
            ReferencedSource=classification,
            Identification=code,
            Name=(ref_name or code),
        )
    else:
        # IFC2X3 uses ItemReference
        return ifc_model.create_entity(
            "IfcClassificationReference",
            ReferencedSource=classification,
            ItemReference=code,
            Name=(ref_name or code),
        )

def manual_already_assigned(element, reference):
    for rel in getattr(element, "HasAssociations", []) or []:
        if rel.is_a("IfcRelAssociatesClassification") and getattr(rel, "RelatingClassification", None) == reference:
            return True
    return False

def manual_assign_batch(ifc_model, reference, elements, owner_history=None):
    elements = [e for e in elements if e is not None]
    if not elements:
        return None
    elements = [e for e in elements if not manual_already_assigned(e, reference)]
    if not elements:
        return None

    return ifc_model.create_entity(
        "IfcRelAssociatesClassification",
        GlobalId=ifcopenshell.guid.new(),
        OwnerHistory=owner_history,
        Name="DIN 276 Classification",
        Description=None,
        RelatedObjects=elements,
        RelatingClassification=reference,
    )
