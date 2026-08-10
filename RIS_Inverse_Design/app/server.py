"""
Lightweight HTTP Web API Server for RIS AI Inverse Design Platform.

Serves static web files (app/index.html, app/app.js) and exposes POST /api/generate API.
"""

import os
import sys
import json
import argparse
from http.server import HTTPServer, SimpleHTTPRequestHandler
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from inverse_design.binary_generator import BinaryCandidateGenerator
from inverse_design.rank_candidates import CandidateRanker
from models.forward_model.inference import ForwardPredictor

GLOBAL_GENERATOR = None
GLOBAL_RANKER = None


class RISDemoRequestHandler(SimpleHTTPRequestHandler):
    """
    HTTP Request Handler serving static frontend and API endpoints.
    """

    def __init__(self, *args, **kwargs):
        app_dir = os.path.abspath(os.path.dirname(__file__))
        super().__init__(*args, directory=app_dir, **kwargs)

    def do_POST(self):
        if self.path == "/api/generate":
            content_length = int(self.headers.get("Content-Length", 0))
            body_bytes = self.rfile.read(content_length)
            payload = json.loads(body_bytes.decode("utf-8"))

            target_s11 = np.array(payload.get("target_s11"), dtype=np.float32)
            num_candidates = payload.get("num_candidates", 100)
            substrate_er = payload.get("substrate_er", 2.65)
            substrate_h = payload.get("substrate_h", 1.5)
            enforce_fab = payload.get("enforce_fab_constraints", True)

            # Generate candidate binary topologies
            candidates = GLOBAL_GENERATOR.generate_binary(
                target_s11=target_s11, num_candidates=num_candidates, batch_size=128
            )

            # Filter isolated pixels if fabrication constraints are enforced
            if enforce_fab:
                filtered_candidates = []
                for pat in candidates:
                    grid = pat.reshape(8, 4)
                    isolated = 0
                    for r in range(8):
                        for c in range(4):
                            if grid[r, c] == 1:
                                n_cnt = 0
                                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                                    nr, nc = r + dr, c + dc
                                    if 0 <= nr < 8 and 0 <= nc < 4:
                                        n_cnt += grid[nr, nc]
                                if n_cnt == 0:
                                    isolated += 1
                    if isolated <= 1:
                        filtered_candidates.append(pat)
                if len(filtered_candidates) > 0:
                    candidates = np.array(filtered_candidates, dtype=np.uint8)

            # Rank candidates
            top_ranked, _ = GLOBAL_RANKER.rank_candidates(
                candidates=candidates, target_s11=target_s11, top_k=5, diversity_weight=0.05
            )

            response_data = {
                "status": "success",
                "count": len(top_ranked),
                "top_candidates": top_ranked,
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response_data).encode("utf-8"))

        elif self.path == "/api/upload_s1p":
            content_length = int(self.headers.get("Content-Length", 0))
            body_bytes = self.rfile.read(content_length)
            lines = body_bytes.decode("utf-8", errors="ignore").splitlines()

            freqs, reals, imags = [], [], []
            for line in lines:
                line_str = line.strip()
                if not line_str or line_str.startswith("#") or line_str.startswith("!"):
                    continue
                parts = line_str.split()
                if len(parts) >= 3:
                    try:
                        f_ghz = float(parts[0])
                        if f_ghz > 1e6:
                            f_ghz = f_ghz / 1e9
                        freqs.append(f_ghz)
                        reals.append(float(parts[1]))
                        imags.append(float(parts[2]))
                    except ValueError:
                        continue

            if len(freqs) > 0:
                freq_grid = np.linspace(4.0, 20.0, 201)
                i_real = np.interp(freq_grid, freqs, reals)
                i_imag = np.interp(freq_grid, freqs, imags)
                target_s11 = np.concatenate([i_real, i_imag]).astype(np.float32)

                cands = GLOBAL_GENERATOR.generate_binary(target_s11=target_s11, num_candidates=100)
                top_ranked, _ = GLOBAL_RANKER.rank_candidates(candidates=cands, target_s11=target_s11, top_k=5)

                response_data = {"status": "success", "top_candidates": top_ranked}
            else:
                response_data = {"status": "error", "message": "Failed to parse Touchstone file"}

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response_data).encode("utf-8"))
        else:
            self.send_error(404, "Endpoint not found")


def run_demo_server(
    cvae_ckpt: str = "experiments/checkpoints/cvae/best_cvae.pt",
    forward_ckpt: str = "experiments/checkpoints/forward_model/best_forward_model.pt",
    port: int = 8000,
):
    global GLOBAL_GENERATOR, GLOBAL_RANKER

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    print("=" * 60)
    print(f"INITIALIZING RIS AI DEMO SERVER ON DEVICE: {device}")
    print("=" * 60)

    forward_predictor = ForwardPredictor(checkpoint_path=forward_ckpt, device=device)
    GLOBAL_GENERATOR = BinaryCandidateGenerator(checkpoint_path=cvae_ckpt, device=device)
    GLOBAL_RANKER = CandidateRanker(forward_predictor=forward_predictor, device=device)

    server_address = ("", port)
    httpd = HTTPServer(server_address, RISDemoRequestHandler)

    print(f"✓ RIS AI Web App running live at: http://localhost:{port}/")
    print("=" * 60)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server.")
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RIS AI Demo Web Server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cvae_ckpt", type=str, default="experiments/checkpoints/cvae/best_cvae.pt")
    parser.add_argument("--forward_ckpt", type=str, default="experiments/checkpoints/forward_model/best_forward_model.pt")
    args = parser.parse_args()

    run_demo_server(cvae_ckpt=args.cvae_ckpt, forward_ckpt=args.forward_ckpt, port=args.port)
