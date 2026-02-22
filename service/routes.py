from pathlib import Path
from flask import Blueprint, request, send_file, jsonify, render_template
from config.settings import settings
from engine import classify_ifc
from engine.ifc_classifier_engine import classify_json, classify_from_revit_json
import logging
import pandas as pd

logger = logging.getLogger(__name__)
bp = Blueprint("api", __name__)


# ---------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------

@bp.route("/", methods=["GET"])
def index():
    return render_template("index.html")


# ---------------------------------------------------------
# IFC / JSON CLASSIFICATION
# ---------------------------------------------------------

@bp.route("/classify", methods=["POST"])
def classify():
    try:

        if "file" not in request.files:
            return jsonify({"status": "error", "message": "Missing file"}), 400

        f = request.files["file"]
        filename = f.filename.lower()

        settings.INPUT_DIR.mkdir(parents=True, exist_ok=True)
        settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        input_path = settings.INPUT_DIR / f.filename
        f.save(input_path)

        # -------------------------------------------------
        # IFC FILE
        # -------------------------------------------------
        if filename.endswith(".ifc"):

            output_path = settings.OUTPUT_DIR / (input_path.stem + "_classified.ifc")

            result = classify_ifc(
                ifc_in=input_path,
                ifc_out=output_path,
                models_dir=settings.MODELS_DIR,
                use_llm=False,
            )

            # CSV Export
            csv_path = output_path.with_suffix(".csv")
            df = pd.DataFrame(result.get("elements", []))
            if not df.empty:
                df.to_csv(csv_path, index=False)

            return jsonify({
                "status": "success",
                "summary": {
                    "walls_total": result["walls_total"],
                    "ml_count": result.get("ml_count", 0),
                    "rule_count": result.get("rule_count", 0),
                    "review_count": result.get("review_count", 0),
                    "llm_count": result.get("llm_count", 0),
                    "avg_confidence": round(result.get("avg_confidence", 0), 3)
                    if result.get("avg_confidence") else None,
                    "distribution": result["distribution"],
                },
                "elements": result.get("elements", []),
                "ifc_download": str(output_path.name),
                "csv_download": str(csv_path.name),
            })

        # -------------------------------------------------
        # JSON FILE
        # -------------------------------------------------
        elif filename.endswith(".json"):

            result = classify_json(
                json_path=input_path,
                models_dir=settings.MODELS_DIR,
            )

            return jsonify({
                "status": "success",
                "summary": {
                    "total_elements": len(result),
                    "results": result
                }
            })

        else:
            return jsonify({
                "status": "error",
                "message": "Unsupported file type. Use .ifc or .json"
            }), 400

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


# ---------------------------------------------------------
# DOWNLOAD IFC
# ---------------------------------------------------------

@bp.route("/download-ifc/<filename>")
def download_ifc(filename):
    file_path = settings.OUTPUT_DIR / filename
    return send_file(file_path, as_attachment=True)


# ---------------------------------------------------------
# DOWNLOAD CSV
# ---------------------------------------------------------

@bp.route("/download-csv/<filename>")
def download_csv(filename):
    file_path = settings.OUTPUT_DIR / filename
    return send_file(file_path, as_attachment=True)


# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------

@bp.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


# ---------------------------------------------------------
# REVIT API ENDPOINT
# ---------------------------------------------------------

@bp.route("/classify-revit", methods=["POST"])
def classify_revit():
    try:
        data = request.json
        result = classify_from_revit_json(data)

        return jsonify({
            "status": "success",
            "results": result
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500