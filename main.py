# ======================================================================
# File        : main.py
# Project     : AI-Based Smart Operations System (IESCO Power-Fault Repair Crew)
# Module      : Main entry point - console menu that loads Modules 1 to 4
# Name        : Shaheer  |  Partner: <partner name>
# Roll No     : RBSCS2258421  |  Partner roll no: <partner roll no>
# Course Code : <course code>  (Artificial Intelligence Lab, BSCS 4th, Fall-2026)
# Group Code  : <group code>
# ======================================================================
"""Console menu for the whole project. Run:  python main.py"""

import os
import sys
import runpy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)                      # so the CSV/ folder is always found
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def run_script(filename):
    """Run a module that is written as a plain script (Modules 1 and 2)."""
    try:
        runpy.run_path(os.path.join(BASE_DIR, filename), run_name="__main__")
    except Exception as error:          # the menu must never crash
        print(f"\n{filename} stopped with an error: {error}")


def run_function(module_name, function_name, *args):
    """Import a module lazily and call one of its functions, reporting any error."""
    try:
        module = __import__(module_name)
        return getattr(module, function_name)(*args)
    except Exception as error:
        print(f"\n{module_name} stopped with an error: {error}")
        return None


def prediction_service():
    """Requirement 9: predict one user-entered record with the saved model."""
    try:
        import Module3_neural_network as m3
        m3.prediction_service()
    except Exception as error:
        print("\nPrediction service error:", error)


def main():
    """Show the menu until the user chooses 0."""
    actions = {
        "1": lambda: run_script("Module1_agent_search.py"),
        "2": lambda: run_script("Module2_data_ml.py"),
        "3": lambda: run_function("Module3_neural_network", "run_module3"),
        "4": lambda: run_function("Module4_integrated_system", "run_module4"),
        "5": prediction_service,
    }
    while True:
        print("\n" + "=" * 60)
        print(" AI-BASED SMART OPERATIONS SYSTEM - IESCO Repair Crew")
        print("=" * 60)
        print(" 1) Module 1 - Agent & Search (BFS, DFS, A*)")
        print(" 2) Module 2 - Data & Machine Learning (run this FIRST: creates the CSV)")
        print(" 3) Module 3 - Neural Networks & Evaluation (trains + saves the model)")
        print(" 4) Module 4 - Integrated Smart System (routing, re-planning, experiments)")
        print(" 5) Prediction service (predict risk for a new record)")
        print(" 0) Exit")
        try:
            choice = input("Choose an option: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if choice == "0":
            break
        action = actions.get(choice)
        if action is None:
            print("Invalid choice. Please enter a number from 0 to 5.")
            continue
        action()


if __name__ == "__main__":
    main()
