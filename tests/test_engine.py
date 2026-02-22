from pathlib import Path
from config.settings import settings
from engine import classify_ifc

def test_engine_runs():
    sample_ifc = Path("tests/sample_ifc/sample.ifc")
    out_ifc = Path("tests/sample_ifc/sample_classified.ifc")

    if not sample_ifc.exists():
        # allow test to be skipped if sample not provided
        return

    out_ifc.parent.mkdir(parents=True, exist_ok=True)

    result = classify_ifc(
        ifc_in=sample_ifc,
        ifc_out=out_ifc,
        models_dir=settings.MODELS_DIR,
        write_classification_relationship=False,  # keep tests fast
    )

    assert Path(result["output"]).exists()
