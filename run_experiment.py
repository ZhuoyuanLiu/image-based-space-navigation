"""Refit the four main experiments from the released image measurements."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def stars(out, fold=None):
    from experiments import star_geometry as model
    model.cv2.setNumThreads(4)
    data = DATA / "stars"
    views = json.loads((data / "views.json").read_text())
    systems = [row["system"] for row in views]
    xyz = np.array([row["xyz"] for row in views])
    ds = dict(np.load(data / "descriptors.npz", allow_pickle=False))
    pairs = model.appearance_pairs(ds)
    records = []
    for number, system in enumerate(dict.fromkeys(systems), 1):
        if fold is not None and number != fold:
            continue
        test = [i for i, s in enumerate(systems) if s == system]
        train = [i for i, s in enumerate(systems) if s != system]
        folder = out / f"fold_{number:02}"
        folder.mkdir(exist_ok=True)
        cal = dict(np.load(data / f"calibration_reference_V{min(train)+1:02}.npz"))
        fitted = model.fit_map(ds, pairs, train, xyz[train], systems, cal, folder)
        for i in test:
            estimate = model.localize(ds, pairs, i, fitted, cal)
            error = np.linalg.norm(np.array(estimate["coordinate_ly"]) - xyz[i]) if estimate["valid"] else None
            records.append(dict(system=system, view=views[i]["view_id"], valid=estimate["valid"], error_ly=error))
    write_csv(out / "predictions.csv", records)
    print(f"{sum(row['valid'] for row in records)}/{len(records)} valid views")


def black_hole(out, steps, device):
    from experiments import black_hole as model
    import torch
    torch.set_num_threads(4)
    model.cv2.setNumThreads(4)
    groups = json.loads((DATA / "black_hole/groups.json").read_text())
    ids = np.array([r["group"] for r in groups])
    xyz = np.array([r["xyz"] for r in groups])
    sessions = np.array([r["session"] for r in groups])
    with np.load(DATA / "black_hole/features.npz", allow_pickle=False) as features:
        records, splits = model.evaluate(features, ids, xyz, sessions, steps, torch.device(device))
    write_csv(out / "predictions.csv", records)
    (out / "splits.json").write_text(json.dumps(splits, indent=2))


def orbits(out):
    from experiments import orbit_model as model
    folder = DATA / "orbits"
    a = read_csv(folder / "A.csv")
    others = read_csv(folder / "BC.csv")
    bodies = {}
    for body in "ABC":
        rows = a if body == "A" else [row for row in others if row["planet"] == body]
        bodies[body] = dict(t=np.array([float(row["hours"]) for row in rows]),
                            g=np.array([int(row["group"]) for row in rows]),
                            pixels=np.array([[float(row["x_px"]), float(row["y_px"])] for row in rows]),
                            sigma=.20 if body == "A" else .35)
    bodies["A"]["ranges"] = np.array([float(row["hud_range_ls"]) for row in a])
    seed = np.array(json.loads((folder / "preliminary_start.json").read_text()))
    solution = model.solve(seed, bodies, "all_ranges")
    full = model.details(solution.x, bodies)
    train, test = {}, {}
    for label, body in bodies.items():
        held = np.zeros(len(body["t"]), dtype=bool)
        for group in range(3):
            held[np.flatnonzero(body["g"] == group)[4::5]] = True
        train[label] = {k: v[~held] if isinstance(v,np.ndarray) else v for k,v in body.items()}
        test[label] = {k: v[held] if isinstance(v,np.ndarray) else v for k,v in body.items()}
    conditional = model.solve(solution.x, train, "all_ranges")
    prediction = model.predict_joint(conditional.x, test)
    full["conditional_holdout"] = {k: dict(count=len(v["t"]), pixel_rms=float(np.sqrt(np.mean((prediction[k][0]-v["pixels"])**2)))) for k,v in test.items()}
    (out / "fit.json").write_text(json.dumps(full, indent=2))
    print({k: round(v["period_hours"], 4) for k,v in full["orbits"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["stars","black-hole","moon","orbits"])
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    parser.add_argument("--fold", type=int, choices=range(1,13), help="Run one stellar system holdout")
    parser.add_argument("--steps", type=int, default=520, help="MLP training steps")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    out = args.output / args.experiment
    out.mkdir(parents=True, exist_ok=True)
    if args.experiment == "moon":
        from experiments import moon
        moon.evaluate(DATA / "moon", out)
    elif args.experiment == "stars":
        stars(out,args.fold)
    elif args.experiment == "black-hole":
        black_hole(out,args.steps,args.device)
    else:
        orbits(out)


if __name__ == "__main__":
    main()
