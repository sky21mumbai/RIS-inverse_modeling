"""
End-to-End Design Validation Script.
Validates inverse design output via Forward Predictor self-checking and CST simulation wrapper.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import argparse
import numpy as np

from inverse_design.generate_candidates import CandidateGenerator
from inverse_design.rank_candidates import CandidateRanker
from inverse_design.validate_design import DesignValidator
from models.forward_model.inference import ForwardPredictor
from utils.visualization import plot_s11_comparison


def main():
    parser = argparse.ArgumentParser(description="Validate inverse design performance.")
    parser.add_argument("--candidate_path", type=str, default="experiments/results/best_candidate.npy")
    parser.add_argument("--cst_project", type=str, default=None, help="Optional CST project file.")
    args = parser.parse_args()

    responses_path = "data/processed/responses.npy"
    if not os.path.exists(responses_path):
        os.system("python scripts/prepare_dataset.py")

    responses = np.load(responses_path)
    target_s11 = responses[0]

    generator = CandidateGenerator()
    forward_pred = ForwardPredictor()
    ranker = CandidateRanker(forward_predictor=forward_pred)

    validator = DesignValidator(generator=generator, ranker=ranker)

    print("Running end-to-end design validation pipeline...")
    results = validator.run_validation_pipeline(target_s11=target_s11, num_candidates=10, cst_project_path=args.cst_project)

    print(f"Predicted MSE : {results['predicted_mse']:.6f}")
    print(f"CST MSE       : {results['cst_mse']:.6f}")
    print(f"Threshold (<0.03) Passed: {results['passed_threshold']}")


if __name__ == "__main__":
    main()
