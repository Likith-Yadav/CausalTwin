from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.data.loader import preprocess_telemetry_and_events
from app.data.scenarios import get_scenario
from app.engine.causal_discovery import discover_causal_graph
from app.engine.oracle import evaluate_oracle_fix_rate
from app.engine.pipeline import _evaluate_against_ground_truth, run_full_pipeline
from app.models import AnalysisOptions

SEEDS = [7, 13, 21, 33, 42, 77, 99, 123]


def main() -> None:
    opts_on = AnalysisOptions()
    opts_off = AnalysisOptions(respect_domain_tiers=False)

    results: dict[str, dict] = {"seeds": SEEDS, "scenarios": {}}

    for scen in ["cnc_turbine", "ev_battery", "cloud_k8s"]:
        print(f"Benchmarking {scen} across {len(SEEDS)} seeds (tiers ON vs OFF)...", flush=True)
        tier_stats: dict[str, dict] = {}
        for key, opts in [("with_tiers", opts_on), ("without_tiers", opts_off)]:
            precs, recs, f1s, shds = [], [], [], []
            for sd in SEEDS:
                bundle = get_scenario(scen, n_steps=600, seed=sd)
                feature_cols = [c for c in bundle.node_meta if c != bundle.target_node]
                df_clean, _, _, _ = preprocess_telemetry_and_events(
                    bundle.df, feature_cols, bundle.target_node
                )
                disc = discover_causal_graph(
                    df=df_clean,
                    node_meta=bundle.node_meta,
                    target_node=bundle.target_node,
                    alpha=opts.alpha,
                    max_lag=opts.max_lag,
                    use_nonlinear=opts.use_nonlinear,
                    respect_domain_tiers=opts.respect_domain_tiers,
                    n_bootstrap=opts.n_bootstrap,
                )
                gt = _evaluate_against_ground_truth(disc["causal_edges"], bundle.ground_truth_edges)
                assert gt is not None
                precs.append(gt.precision)
                recs.append(gt.recall)
                f1s.append(gt.f1)
                shds.append(gt.shd)

            tier_stats[key] = {
                "precision_mean": round(float(np.mean(precs)), 3),
                "precision_std": round(float(np.std(precs)), 3),
                "recall_mean": round(float(np.mean(recs)), 3),
                "recall_std": round(float(np.std(recs)), 3),
                "f1_mean": round(float(np.mean(f1s)), 3),
                "f1_std": round(float(np.std(f1s)), 3),
                "shd_mean": round(float(np.mean(shds)), 2),
                "shd_std": round(float(np.std(shds)), 2),
            }
            print(
                f"  {key:13s}: Prec={tier_stats[key]['precision_mean']:.2f}±{tier_stats[key]['precision_std']:.2f} | "
                f"Rec={tier_stats[key]['recall_mean']:.2f}±{tier_stats[key]['recall_std']:.2f} | "
                f"F1={tier_stats[key]['f1_mean']:.2f}±{tier_stats[key]['f1_std']:.2f} | "
                f"SHD={tier_stats[key]['shd_mean']:.1f}",
                flush=True,
            )

        # Full pipeline + True Simulator Oracle Fix Rate across 10 failing incidents (seed=42)
        bundle = get_scenario(scen, n_steps=600, seed=42)
        sess = run_full_pipeline(bundle, opts_on)
        oracle_eval = evaluate_oracle_fix_rate(
            bundle=bundle,
            scm=sess.scm,
            baseline_vs_causal=sess.analysis.baseline_vs_causal,
            target_risk=0.20,
            max_cases=10,
        )
        print(f"  Oracle check : {oracle_eval['summary']}", flush=True)

        results["scenarios"][scen] = {
            "name": bundle.name,
            "with_tiers": tier_stats["with_tiers"],
            "without_tiers": tier_stats["without_tiers"],
            "oracle_validation": oracle_eval,
        }

    out_path = BACKEND_DIR / "app" / "data" / "benchmarks.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved benchmarks to {out_path}", flush=True)


if __name__ == "__main__":
    main()
