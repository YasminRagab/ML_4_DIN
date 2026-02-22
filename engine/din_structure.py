import json
from pathlib import Path
from config.settings import settings

def load_din_structure():
    path = settings.PROJECT_ROOT / "config" / "din276_structure.json"
    return json.loads(path.read_text(encoding="utf-8"))
