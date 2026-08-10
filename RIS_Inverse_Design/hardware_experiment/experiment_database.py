"""
Physical Experiment Database Manager.

Stores, queries, and archives RIS fabrication parameters, CST simulation results,
AI predictions, physical VNA chamber measurements, and error statistics in SQLite database.
"""

import os
import sqlite3
import json
from typing import Dict, Any, List, Optional
import numpy as np


class RISExperimentDatabase:
    """
    Database interface for managing physical hardware validation records.
    """

    def __init__(self, db_path: str = "hardware_experiment/experiment_records.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    design_id TEXT NOT NULL,
                    binary_topology TEXT NOT NULL,
                    substrate_parameters TEXT NOT NULL,
                    fabrication_parameters TEXT NOT NULL,
                    cst_response TEXT,
                    vna_response TEXT,
                    ai_prediction TEXT,
                    measurement_error_mse REAL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    def insert_experiment_record(
        self,
        experiment_id: str,
        design_id: str,
        binary_topology: np.ndarray,
        substrate_params: Dict[str, Any],
        fab_params: Dict[str, Any],
        cst_response: Optional[np.ndarray] = None,
        vna_response: Optional[np.ndarray] = None,
        ai_prediction: Optional[np.ndarray] = None,
        measurement_error_mse: float = 0.0,
    ):
        """Inserts physical experiment record into database."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    experiment_id, design_id, binary_topology, substrate_parameters,
                    fabrication_parameters, cst_response, vna_response, ai_prediction, measurement_error_mse
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    experiment_id,
                    design_id,
                    json.dumps(binary_topology.tolist()),
                    json.dumps(substrate_params),
                    json.dumps(fab_params),
                    json.dumps(cst_response.tolist()) if cst_response is not None else None,
                    json.dumps(vna_response.tolist()) if vna_response is not None else None,
                    json.dumps(ai_prediction.tolist()) if ai_prediction is not None else None,
                    float(measurement_error_mse),
                ),
            )
            conn.commit()

    def query_experiments(self) -> List[Dict[str, Any]]:
        """Queries all stored experiment records."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM experiments ORDER BY timestamp DESC")
            rows = cursor.fetchall()
            return [dict(r) for r in rows]
