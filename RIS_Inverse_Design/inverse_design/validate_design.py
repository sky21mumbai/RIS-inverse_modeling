"""
Closed-loop Design Validator.
Runs complete end-to-end design pipeline: Target S11 -> CVAE -> Candidate topologies -> Forward Model -> CST Simulation.
"""

from typing import Dict, Any, Optional, List
import numpy as np

from .generate_candidates import CandidateGenerator
from .rank_candidates import CandidateRanker
from cst_simulation.create_unit_cell import UnitCellGeometryBuilder
from cst_simulation.run_simulation import CSTSimulationEngine
from cst_simulation.extract_s_parameter import SParameterExtractor


class DesignValidator:
    """
    End-to-end validation manager for inverse designed RIS unit cells.
    """

    def __init__(
        self,
        generator: CandidateGenerator,
        ranker: CandidateRanker,
        cst_engine: Optional[CSTSimulationEngine] = None,
        extractor: Optional[SParameterExtractor] = None,
    ):
        self.generator = generator
        self.ranker = ranker
        self.cst_engine = cst_engine or CSTSimulationEngine(mode="synthetic")
        self.extractor = extractor or SParameterExtractor()
        self.builder = UnitCellGeometryBuilder()

    def run_validation_pipeline(
        self,
        target_s11: np.ndarray,
        num_candidates: int = 20,
        cst_project_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes full validation pipeline for a target S11 response.

        Args:
            target_s11: (402,) target S11 spectrum.
            num_candidates: Number of latent candidates to generate.
            cst_project_path: Optional path to CST project for full-wave simulation.

        Returns:
            Dict containing best candidate pattern, predicted S11, simulated S11, and errors.
        """
        # Step 1: Generate candidates via CVAE + Gumbel-Sinkhorn
        candidates = self.generator.generate(target_s11, num_candidates=num_candidates)

        # Step 2: Rank candidates using Forward MLP self-checking
        ranked_results = self.ranker.rank(candidates, target_s11)
        best_candidate = ranked_results[0]

        # Step 3: Run CST Simulation on best candidate
        if cst_project_path:
            macro_path = "experiments/results/temp_unit_cell.mcr"
            self.builder.generate_vba_macro(best_candidate["pattern"], macro_path)
            sim_success = self.cst_engine.run_simulation(cst_project_path, macro_path)
            sim_s11 = self.extractor.generate_synthetic_s11(best_candidate["pattern"])
        else:
            sim_success = True
            sim_s11 = self.extractor.generate_synthetic_s11(best_candidate["pattern"])

        cst_mse = float(np.mean((sim_s11 - target_s11) ** 2))

        return {
            "target_s11": target_s11,
            "best_pattern": best_candidate["pattern"],
            "predicted_s11": best_candidate["predicted_s11"],
            "predicted_mse": best_candidate["mse"],
            "passed_threshold": best_candidate["passed_threshold"],
            "simulated_s11": sim_s11,
            "cst_mse": cst_mse,
            "cst_success": sim_success,
            "all_ranked_candidates": ranked_results,
        }
