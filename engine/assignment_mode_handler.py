# engine/assignment_mode_handler.py

from enum import Enum

class AssignmentMode(str, Enum):
    ML_Automatic = "ML_Automatic"
    Manual = "Manual"
    LayerBased = "LayerBased"
    Review = "Review"

def process_element(element, mode, manual_kg=None, classifier=None):
    
    if mode == AssignmentMode.Ignore:
        return None

    if mode == AssignmentMode.Manual:
        return {
            "KG": manual_kg,
            "confidence": 1.0,
            "prediction_source": "Manual"
        }

    if mode == AssignmentMode.ML_Automatic:
        return classifier.classify(element)

    if mode == AssignmentMode.LayerBased:
        return process_layers(element, classifier)

    raise ValueError("Invalid AssignmentMode")

def process_layers(element, classifier):
    results = []

    if not hasattr(element, "layers"):
        return classifier.classify(element)

    for layer in element.layers:
        result = classifier.classify(layer)
        results.append(result)

    return {
        "layer_results": results,
        "prediction_source": "LayerBased"
    }