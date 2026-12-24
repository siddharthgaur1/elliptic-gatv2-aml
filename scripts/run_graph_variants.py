"""Do edge dropout or neighbour sampling help the graph models? (issue #3)

Each variant trains like the committed runs unless VARIANTS says otherwise: same split, 800-epoch
budget, patience 15, seeds 0-3. Edges are only dropped while training; validation and test use
the full graph.

Usage: python -m scripts.run_graph_variants [--only NAME ...]    # skips finished runs
       python -m scripts.run_graph_variants --table
Writes results/variants/<variant>/seed<N>.json and results/variants/table.md.
"""
import argparse
import json
import statistics
import tempfile
from pathlib import Path

OUT = Path("results/variants")
SEEDS = [0, 1, 2, 3]
VARIANTS = {
    "gcn-dropedge": {"model_name": "gcn", "drop_edge": 0.5},
    "gcn-fanout1": {"model_name": "gcn", "fanout": 1},
    "sage": {"model_name": "sage"},
    "sage-dropedge": {"model_name": "sage", "drop_edge": 0.5},
    "sage-fanout1": {"model_name": "sage", "fanout": 1},
    # Controls: is a low score only a run that stopped too soon?
    "gcn-patience100": {"model_name": "gcn", "patience": 100},
    "sage-dropedge-patience100": {"model_name": "sage", "drop_edge": 0.5, "patience": 100},
    "gatv2-dropedge": {"model_name": "gatv2", "drop_edge": 0.5},
    "mlp-patience100": {"model_name": "mlp", "patience": 100},
    "sage-patience100": {"model_name": "sage", "patience": 100},
    # A GATv2 epoch takes about 15 s on 2 CPU cores, so this one has a smaller budget.
    "gatv2-patience100": {"model_name": "gatv2", "patience": 100, "epochs": 300},
}
COMMITTED = ["rf", "mlp", "gcn", "gatv2"]
METRICS = ["illicit_precision", "illicit_recall", "illicit_f1"]


def run(names, seeds):
    from src.train import train_model

    for name in names:
        for seed in seeds:
            path = OUT / name / f"seed{seed}.json"
            if path.exists():
                continue
            with tempfile.TemporaryDirectory() as tmp:  # the weights are not kept
                info = train_model(seed=seed, out_dir=tmp, verbose=False, **{"epochs": 800, **VARIANTS[name]})[2]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(info, indent=2))
            print(name, seed, info["best_epoch"], info["best_val_illicit_f1"], info["test_metrics"], flush=True)


def load():
    runs = {}
    for name in COMMITTED:
        files = [Path("results") / f"{name}_run.json"]
        files += [Path("results/seeds") / f"seed{s}" / f"{name}_run.json" for s in SEEDS[1:]]
        runs[name] = [json.loads(f.read_text()) for f in files]
    for name in VARIANTS:
        files = [OUT / name / f"seed{s}.json" for s in SEEDS]
        if all(f.exists() for f in files):  # a half-finished variant is left out
            runs[name] = [json.loads(f.read_text()) for f in files]
    return runs


def table(runs):
    def cell(values):
        return f"{statistics.fmean(values):.3f} ± {statistics.stdev(values):.3f}"

    lines = ["| Model | Illicit-P | Illicit-R | Illicit-F1 | Illicit-F1 per seed (0, 1, 2, 3) | Val F1 |",
             "|---|---|---|---|---|---|"]
    order = sorted(runs, key=lambda n: -statistics.fmean(r["test_metrics"]["illicit_f1"] for r in runs[n]))
    for name in order:
        scores = [r["test_metrics"] for r in runs[name]]
        val = [r["best_val_illicit_f1"] for r in runs[name] if "best_val_illicit_f1" in r]
        cells = [cell([s[m] for s in scores]) for m in METRICS]
        lines.append(f"| {name} | " + " | ".join(cells) + " | "
                     + ", ".join(f"{s['illicit_f1']:.3f}" for s in scores)
                     + f" | {cell(val) if val else '–'} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--table", action="store_true", help="only rebuild the table")
    args = parser.parse_args()
    if not args.table:
        run(args.only, args.seeds)
    OUT.mkdir(parents=True, exist_ok=True)
    text = table(load())
    (OUT / "table.md").write_text(text, encoding="utf-8")
    print(text)
