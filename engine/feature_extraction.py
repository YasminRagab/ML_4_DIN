from __future__ import annotations

import pandas as pd
import ifcopenshell
import ifcopenshell.util.element


def to_float(x):
    if x is None:
        return None
    if isinstance(x, str):
        x = x.replace(",", ".").strip()
    try:
        return float(x)
    except Exception:
        return None


def to_bool(x):
    if x is None:
        return None
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    if isinstance(x, str):
        v = x.strip().lower()
        if v in ["true", "yes", "1", "bearing", "tragend", "ja", "außen", "aussen", "external"]:
            return True
        if v in ["false", "no", "0", "non-bearing", "nicht tragend", "nein", "innen", "internal"]:
            return False
    return None


def get_first(psets: dict, keys):
    for _, props in psets.items():
        if not isinstance(props, dict):
            continue
        for k in keys:
            if k in props and props[k] is not None:
                return props[k]
    return None


def pick_qto_value(qtos: dict, qto_names, prop_names):
    for qto_name in qto_names:
        qto = qtos.get(qto_name, {})
        if not isinstance(qto, dict):
            continue
        for p in prop_names:
            val = qto.get(p)
            if val is not None:
                return val
    return None


def get_openings_of_wall(wall):
    openings = []
    for rel in getattr(wall, "HasOpenings", []) or []:
        opening = getattr(rel, "RelatedOpeningElement", None)
        if opening:
            openings.append(opening)
    return openings


def get_fillings_of_opening(opening):
    fillings = []
    for rel in getattr(opening, "HasFillings", []) or []:
        elem = getattr(rel, "RelatedBuildingElement", None)
        if elem:
            fillings.append(elem)
    return fillings


def host_flags_for_wall(wall):
    has_door = False
    has_window = False
    for opening in get_openings_of_wall(wall):
        for filling in get_fillings_of_opening(opening):
            if filling.is_a("IfcDoor"):
                has_door = True
            elif filling.is_a("IfcWindow"):
                has_window = True
            if has_door and has_window:
                return True, True
    return has_door, has_window


def extract_wall_features(ifc_model) -> pd.DataFrame:
    walls = ifc_model.by_type("IfcWall") + ifc_model.by_type("IfcWallStandardCase")

    rows = []
    for wall in walls:
        psets = ifcopenshell.util.element.get_psets(wall)
        qtos = ifcopenshell.util.element.get_psets(wall, qtos_only=True)

        container = ifcopenshell.util.element.get_container(wall)
        level = container.Name if container else None

        length = pick_qto_value(qtos, ["Qto_WallBaseQuantities", "BaseQuantities"], ["Length"])
        height = pick_qto_value(qtos, ["Qto_WallBaseQuantities", "BaseQuantities"], ["Height"])
        width = pick_qto_value(qtos, ["Qto_WallBaseQuantities", "BaseQuantities"], ["Width"])
        area = pick_qto_value(qtos, ["Qto_WallBaseQuantities", "BaseQuantities"], ["NetSideArea", "GrossSideArea"])
        vol = pick_qto_value(qtos, ["Qto_WallBaseQuantities", "BaseQuantities"], ["NetVolume", "GrossVolume"])

        if length is None:
            length = get_first(psets, ["Länge", "Length"])
        if height is None:
            height = get_first(psets, ["Nicht verknüpfte Höhe", "Unconnected Height", "Height"])
        if width is None:
            width = get_first(psets, ["Breite", "Width"])
        if area is None:
            area = get_first(psets, ["Area", "Fläche", "Nettofläche", "Bruttofläche"])
        if vol is None:
            vol = get_first(psets, ["Volume", "Volumen", "Nettovolumen", "Bruttovolumen"])

        loadbearing = psets.get("Pset_WallCommon", {}).get("LoadBearing")
        if loadbearing is None:
            loadbearing = get_first(psets, ["Tragwerksverwendung", "LoadBearing"])

        isexternal = psets.get("Pset_WallCommon", {}).get("IsExternal")
        if isexternal is None:
            isexternal = get_first(psets, ["H_OQ_Funktion Außen", "IsExternal"])

        has_door, has_window = host_flags_for_wall(wall)

        rows.append({
            "ifc_guid": wall.GlobalId,
            "Name": wall.Name,
            "Type": wall.ObjectType,
            "Level": level,
            "Length": to_float(length),
            "Height": to_float(height),
            "Width": to_float(width),
            "Area": to_float(area),
            "Volume": to_float(vol),
            "material_class": get_first(psets, ["material_class", "Material", "Tragendes Material"]),
            "cs_layers": to_float(get_first(psets, ["cs_layers"])),
            "cs_function": get_first(psets, ["cs_function"]),
            "LoadBearing": to_bool(loadbearing),
            "IsExternal": to_bool(isexternal),
            "Does_Host_Door": has_door,
            "Does_Host_Window": has_window,
        })

    return pd.DataFrame(rows)
