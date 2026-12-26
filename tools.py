"""Custom tools for the AfyaPlus agent."""

from langchain_core.tools import tool


@tool
def calculate_medication_volume(
    weight_kg: float, dose_mg_per_kg: float, concentration_mg_per_ml: float
) -> str:
    """Calculate the volume in ml for a weight-based liquid medication dose.

    Use this whenever a question asks how much of a syrup or mixture to give.
    weight_kg is the patient weight, dose_mg_per_kg the prescribed dose per
    kilogram of body weight, and concentration_mg_per_ml how many milligrams
    of drug are in each millilitre of the mixture. Example: syrup labelled
    "120 mg per 5 ml" means concentration_mg_per_ml is 24, not 120.
    """
    try:
        if weight_kg <= 0 or dose_mg_per_kg <= 0 or concentration_mg_per_ml <= 0:
            return "Error: weight, dose and concentration must all be positive numbers."
        total_mg = weight_kg * dose_mg_per_kg
        volume_ml = total_mg / concentration_mg_per_ml
        return f"{total_mg:.1f} mg total dose, which is {volume_ml:.2f} ml of the mixture."
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        return f"Calculation failed: {exc}"
