from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Settings:
    # Project root = folder containing this file -> config/
    PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

    MODELS_DIR: Path = PROJECT_ROOT / "models"
    DATA_DIR: Path = PROJECT_ROOT / "data"
    INPUT_DIR: Path = DATA_DIR / "input"
    OUTPUT_DIR: Path = DATA_DIR / "output"
    LOG_DIR: Path = DATA_DIR / "logs"

    # DIN / output naming
    PSET_NAME: str = "Pset_DIN276"
    CLASS_SYSTEM_NAME: str = "DIN 276"
    CLASS_SYSTEM_SOURCE: str = "DIN 276"
    CLASS_SYSTEM_EDITION: str = "DIN 276:2018-12"

    # Defaults
    DEFAULT_ASSIGNMENT_MODE: str = "ML_Automatic"  # ML_Automatic | Manual | Ignore | LayerBased
    DEFAULT_PREDICTION_SOURCE: str = "ML"
    DEFAULT_MODEL_NAME: str = "LightGBM"
    DEFAULT_METHOD_NAME: str = "IFC->Features->ML"

settings = Settings()
