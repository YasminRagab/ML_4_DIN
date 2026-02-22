from pathlib import Path
from config.settings import settings
from engine import classify_ifc

def main():
    # Example local paths:
    ifc_in = settings.INPUT_DIR / "SU_HPP_LP5_B_ARC_detached.ifc"
    ifc_out = settings.OUTPUT_DIR / "SU_HPP_LP5_B_ARC_detached_classified.ifc"

    settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result = classify_ifc(
        ifc_in=ifc_in,
        ifc_out=ifc_out,
        models_dir=settings.MODELS_DIR,
        pset_name=settings.PSET_NAME,
        model_name=settings.DEFAULT_MODEL_NAME,
        method_name=settings.DEFAULT_METHOD_NAME,
        prediction_source=settings.DEFAULT_PREDICTION_SOURCE,
        default_assignment_mode=settings.DEFAULT_ASSIGNMENT_MODE,
        write_classification_relationship=True,
        class_system_name=settings.CLASS_SYSTEM_NAME,
        class_system_source=settings.CLASS_SYSTEM_SOURCE,
        class_system_edition=settings.CLASS_SYSTEM_EDITION,
    )

    print("Done:")
    for k, v in result.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
