"""Rebuild a numbered table or figure in Position and Orbit Estimation from Space Images."""
import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from run_experiment import DATA, ROOT, read_csv

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def save_plot(figure, folder, name, extension="pdf"):
    path = folder / f"{name}.{extension}"
    figure.savefig(path, dpi=240, bbox_inches="tight", pad_inches=.035, facecolor="white")
    plt.close(figure)
    return path


def scenes(folder, deck):
    if deck is None:
        raise ValueError("Figure 1 needs --deck and the original presentation.")
    figure, panels = plt.subplots(2, 2, figsize=(7, 4.15))
    titles = ["(a) Stellar parallax", "(b) Black-hole field",
              "(c) Lunar limb and sky", "(d) Planet tracking"]
    with ZipFile(deck) as archive:
        for number, (panel, title) in enumerate(zip(panels.flat, titles), 1):
            panel.imshow(Image.open(BytesIO(archive.read(f"ppt/media/image{number}.jpeg"))))
            panel.set_title(title, loc="left", fontsize=9, pad=2)
            panel.axis("off")
    figure.subplots_adjust(wspace=.03, hspace=.14)
    return save_plot(figure, folder, "figure1")


def coverage(folder):
    figure, axes = plt.subplots(1, 2, figsize=(7, 2.55), layout="constrained")
    rows = read_csv(DATA / "black_hole/predictions.csv")
    rows = [r for r in rows if r["protocol"] == "interleaved" and r["method"] == "train_mean"]
    for j, session in enumerate(dict.fromkeys(row["session"] for row in rows)):
        points = [r for r in rows if r["session"] == session]
        axes[0].scatter([float(r["reference_x_km"]) for r in points],
                        [float(r["reference_y_km"]) for r in points],
                        s=12, marker=["o","s","^","D","v","x","+"][j], label=str(j+1))
    axes[0].set(xlabel="Reference x (km)", ylabel="Reference y (km)",
                title="(a) Black-hole capture sessions")
    axes[0].legend(ncol=4, fontsize=6, title="Session", title_fontsize=6, frameon=False)
    rows = read_csv(DATA / "orbits/A.csv") + read_csv(DATA / "orbits/BC.csv")
    for j, planet in enumerate("ABC"):
        times = [float(r["hours"]) for r in rows if r.get("planet", r.get("target")) == planet]
        axes[1].scatter(times, [j]*len(times), marker="|", s=80, linewidth=.85)
    axes[1].set(xlabel="Time since reference epoch (h)", yticks=[0,1,2],
                yticklabels=["A","B","C"], ylim=(-.55,2.55), title="(b) Accepted orbit measurements")
    return save_plot(figure, folder, "figure2")


def framework(folder):
    figure, ax = plt.subplots(figsize=(7.1, 2.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    columns = [.02, .38, .78]
    for x, label in zip(columns, ["Image measurement","Reference and estimator","Recovered state"]):
        ax.text(x, .93, label, weight="bold", fontsize=10)
    rows = [
        ("Star centroids and patches","Surveyed centers → 3D map","Galactic position"),
        ("Forward brightness and color","Rear sky + range → appearance field","Black-hole position"),
        ("Limb and stellar bearings","Radius + anchors → geometry","Latitude, longitude, height"),
        ("Timed moving-point tracks","Measured length → Kepler fit","Planetary elements"),
    ]
    for j, row in enumerate(rows):
        y = .75 - .205*j
        ax.axhline(y+.09, xmin=.02, xmax=.99, lw=.5, color="#cad0d4")
        for x, value in zip(columns, row):
            ax.text(x, y, value, fontsize=8.3, va="center")
        for x in [.345, .748]:
            ax.text(x, y, "→", ha="center", va="center", color="#1c6280", fontsize=12)
    return save_plot(figure, folder, "figure3")


def matches(folder, moon_images):
    if moon_images is None:
        raise ValueError("Figure 4 needs --moon-images pointing to the directory containing the N18 and N19 captures.")
    labels = read_csv(DATA / "moon/labels.csv")
    pairs = json.loads((DATA / "moon/star_pairs.json").read_text())
    pair = next(p for p in pairs if labels[p["i"]]["id"] == "N18" and labels[p["j"]]["id"] == "N19")
    source, target = (np.array(pair[k]) for k in ("source", "target"))
    subset = np.argsort(source[:,0])[np.linspace(0, len(source)-1, 12, dtype=int)]
    figure, panels = plt.subplots(1, 2, figsize=(14, 4.9), layout="constrained")
    for ax, index, points in zip(panels, (pair["i"], pair["j"]), (source,target)):
        label = labels[index]
        with Image.open(moon_images / label["filename"]) as image:
            frame = np.array(image.convert("RGB"))
        ax.imshow(np.clip(frame*1.4, 0, 255).astype(np.uint8))
        ax.scatter(*points.T, s=14, facecolors="none", edgecolors="#5ee5ef", linewidths=.65)
        for number, point in enumerate(points[subset],1):
            right_edge = point[0] > frame.shape[1]-120
            ax.annotate(str(number), point, xytext=(-7 if right_edge else 7,5),
                        textcoords="offset points", ha="right" if right_edge else "left",
                        color="white", fontsize=8, bbox={"facecolor":"#172d47","edgecolor":"none","pad":1.5})
        ax.set_title(f'{label["id"]} · {label["filename"]}', fontsize=11)
        ax.axis("off")
    figure.suptitle(f'Anonymous star matches · {pair["count"]} points, 12 numbered across both views', fontsize=15)
    return save_plot(figure, folder, "figure4", "jpg")


def table(number):
    if number == 1:
        return [
            ["Symbol", "Meaning"],
            ["u, X, c", "Pixel position, three-dimensional point, camera center"],
            ["Kc, R, π", "Camera calibration, world-to-camera rotation, perspective division"],
            ["q, F, y, C", "Trial position, predicted and measured feature maps, candidate positions"],
            ["b, h, α", "Moon radius (km), altitude (km), angular radius"],
            ["r, a, e, Q", "Star-centered position, semimajor axis, eccentricity, orbital plane orientation"],
            ["t, t₀, P, M₀, M, E", "Time, epoch, period, initial and current mean anomaly, eccentric anomaly"],
            ["μ, n, n₀, i", "Gravitational parameter, orbit and reference normals, inclination"],
        ]
    if number == 2:
        stars = json.loads((DATA / "stars/views.json").read_text())
        moon = read_csv(DATA / "moon/labels.csv")
        counts = {"A":len(read_csv(DATA / "orbits/A.csv"))}
        for planet in "BC":
            counts[planet] = sum(r["planet"] == planet for r in read_csv(DATA / "orbits/BC.csv"))
        groups = json.loads((DATA / "black_hole/groups.json").read_text())
        shell = json.loads((DATA / "black_hole/shell.json").read_text())
        return [
            ["Experiment","Observations","Physical references and evaluation"],
            ["Interstellar",f'{len(stars)} views of {len({r["system"] for r in stars})} systems',"Training camera positions, grouped system holdouts"],
            ["Black hole",f'{len(groups)} positions × 4 views, plus {shell["results"]["leave_one_out"]["shell_appearance"]["count"]} shell positions',"Rear sky and displayed range, clean forward queries"],
            ["Moon",f"{len(moon)} flight images over two passes","Six anchors, 18 geographic labels and 25 altitude labels for scoring"],
            ["Planets","60 cockpit images and 9 maps",f'{counts["A"]} / {counts["B"]} / {counts["C"]} selected A / B / C points'],
        ]
    if number == 3:
        stars = read_csv(DATA / "stars/system_errors.csv")
        bh = read_csv(DATA / "black_hole/predictions.csv")
        moon = read_csv(DATA / "moon/predictions.csv")
        labels = read_csv(DATA / "moon/labels.csv")
        hold = json.loads((DATA / "orbits/heldout.json").read_text())
        def stellar(key):
            return mean(float(row[key]) for row in stars)
        def feature(protocol, method):
            return median(float(row["xyz_error_km"]) for row in bh if row["protocol"] == protocol and row["method"] == method)
        ref_altitude = median(float(row["hud_altitude_km"]) for row in labels if row["id"].startswith("O") and row["hud_altitude_km"])
        later = [r for r in labels if r["id"].startswith("N")]
        limb = median(abs(float(r["limb_altitude_km"])-float(r["hud_altitude_km"])) for r in later)
        constant = median(abs(ref_altitude-float(r["hud_altitude_km"])) for r in later)
        output = [["Task","Estimator and error","Comparators and errors"],
                  ["Stars, system mean (ly)",f"3D map {stellar('geometry'):.3f}",f"Training mean {stellar('baseline'):.3f}, ridge {stellar('stellar'):.3f}, compact NeRF {stellar('nerf'):.3f}"]]
        for protocol in ["interleaved","session_holdout"]:
            output.append([f"Black hole, {protocol} median (km)",f"MLP {feature(protocol,'full_frame_neural'):.1f}",
                           f"Linear {feature(protocol,'full_frame_linear'):.1f}, nearest {feature(protocol,'full_frame_nearest'):.1f}, training mean {feature(protocol,'train_mean'):.1f}"])
        surface = median(float(r["surface_error_km"]) for r in moon)
        motion = median(float(r["motion_baseline_surface_error_km"]) for r in moon)
        output.extend([["Moon surface, median (km)",f"Stars and limb {surface:.3f}",f"Constant motion {motion:.3f}"],
                       ["Moon altitude, median (km)",f"Limb {limb:.3f}",f"Constant altitude {constant:.3f}"],
                       ["Orbits, withheld coordinate RMS (pixels)",", ".join(f'{p} {hold[p]["pixel_rms"]:.3f}' for p in "ABC"),"11 / 7 / 4 held points, conditional on track selection and initialization"]])
        return output
    controls = read_csv(DATA / "orbits/scale_controls.csv")
    ref = json.loads((DATA / "orbits/journal_reference.json").read_text())
    rows = [["Planet","Period (h)","Semimajor axis (km)","Fitted eccentricity","Journal eccentricity","Inclination (deg)"]]
    for row in controls:
        if row["method"] == "target_ranges":
            planet = row["planet"]
            rows.append([planet,f'{float(row["period_hours"]):.4f}',
                         f'{float(row["semimajor_axis_AU"])*149597870.7:,.0f}',
                         f'{float(row["eccentricity"]):.6f}', f'{ref[planet]["journal_eccentricity"]:.6f}',
                         f'{float(row["inclination_camera_deg"]):.3f}'])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("item", choices=[f"{kind}{i}" for kind in ("figure","table") for i in range(1,5)])
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "exhibits")
    parser.add_argument("--deck", type=Path)
    parser.add_argument("--moon-images", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    number = int(args.item[-1])
    if args.item.startswith("table"):
        path = args.output / f"{args.item}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(table(number))
    else:
        try:
            if number == 1:
                path = scenes(args.output, args.deck)
            elif number == 2:
                path = coverage(args.output)
            elif number == 3:
                path = framework(args.output)
            else:
                path = matches(args.output, args.moon_images)
        except (ValueError, FileNotFoundError, KeyError) as error:
            parser.error(str(error))
    print(path)


if __name__ == "__main__":
    main()
