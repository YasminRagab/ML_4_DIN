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

def kg_level1(kg_level3: str | int | None):
    if kg_level3 is None:
        return None
    s = str(kg_level3).strip()
    if not s.isdigit():
        return None
    s = s.zfill(3)
    return int(s[0]) * 100

def kg_level2(kg_level3: str | int | None):
    if kg_level3 is None:
        return None
    s = str(kg_level3).strip()
    if not s.isdigit():
        return None
    s = s.zfill(3)
    return int(s[:2]) * 10