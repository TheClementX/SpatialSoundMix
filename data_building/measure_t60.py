"""
measure_t60.py

Measures the reverberation time (T60) of the HM3D scenes, with the exact settings of
build_dataset_script_cl.py (materials, DEFAULT_ABSORPTION, MAX_DISTANCE). The dataset
does not keep its RIRs, but T60 is a property of the room, so fresh RIRs traced at
random listener / source positions in each scene measure it. Run from data_building/:

    python measure_t60.py                        # every scene, 10 placements each
    python measure_t60.py --scenes 0 20 --placements 20
    python measure_t60.py --scores ../loss_distribution/train/per_scene.csv

T60 comes from Schroeder backward integration: the energy decay curve of each RIR is
fitted between -5 and -25 dB (T20) and extended to 60 dB of decay, per octave band
(125 Hz - 4 kHz) and broadband. "T60 mid" is the mean of the 500 Hz and 1 kHz bands,
the usual single-number reverberation time. Values are medians over placements and
both ears.

Each scene runs in its own process (a habitat-sim crash skips the scene) and is saved
as it finishes, so an interrupted run resumes. Written to --out (default t60/):
    scene_<i>.json   every placement's T60s
    t60_scenes.csv   per scene median T60s, worst (longest) first
"""

import argparse
import csv
import json
import multiprocessing as mp
import os

import numpy as np
import scipy.signal as ss

import build_dataset_script_cl as cfg

OCTAVE_BANDS = (125, 250, 500, 1000, 2000, 4000)


def schroeder_t60(rir: np.ndarray, sample_rate: float, fit_db: tuple = (-5.0, -25.0)) -> float:
    """T60 of one mono RIR: line fit to the energy decay curve between fit_db,
    extended to 60 dB of decay. NaN if the RIR does not decay that far before it ends."""
    start = int(np.argmax(np.abs(rir)))  #from the direct sound on
    energy = rir[start:] ** 2
    edc = np.cumsum(energy[::-1])[::-1]
    if edc[0] <= 0:
        return float("nan")
    #an RIR cut off early ends its decay curve with a false plunge to -inf, which
    #biases the fit short: require the energy itself to have decayed well past fit_db
    window = max(1, int(0.01 * sample_rate))
    envelope = np.convolve(energy, np.ones(window) / window, mode="valid")
    if len(envelope) == 0 or 10.0 * np.log10(envelope[-1] / envelope.max() + 1e-30) > fit_db[1] - 10.0:
        return float("nan")
    edc_db = 10.0 * np.log10(edc / edc[0] + 1e-30)
    hi, lo = fit_db
    fit = np.flatnonzero((edc_db <= hi) & (edc_db >= lo))
    if len(fit) < 10 or edc_db[-1] > lo:
        return float("nan")
    slope, _ = np.polyfit(fit / sample_rate, edc_db[fit], 1)  #dB per second
    return float(-60.0 / slope) if slope < 0 else float("nan")


FIT_DB = (-5.0, -25.0)


def rir_t60s(rir: np.ndarray, sample_rate: float) -> dict:
    """Broadband and octave band T60s of a mono RIR."""
    out = {"broadband": schroeder_t60(rir, sample_rate, FIT_DB)}
    for fc in OCTAVE_BANDS:
        if fc * np.sqrt(2) >= sample_rate / 2:
            continue
        sos = ss.butter(4, [fc / np.sqrt(2), fc * np.sqrt(2)], btype="band", fs=sample_rate, output="sos")
        out[f"{fc}Hz"] = schroeder_t60(ss.sosfilt(sos, rir), sample_rate, FIT_DB)
    out["mid"] = float(np.nanmean([out["500Hz"], out["1000Hz"]])) \
        if np.isfinite([out["500Hz"], out["1000Hz"]]).any() else float("nan")
    return out


def make_builder():
    """The dataset builder exactly as build_dataset_script_cl.py configures it."""
    from static_dataset_builder_cl import SpatialSoundMixDatasetBuilder
    return SpatialSoundMixDatasetBuilder(
        cfg.DATA_DIRS, cfg.MESH_DIRS, cfg.AUDIO_ABSORPTION_FILE, cfg.DATASET_CONFIG_FILE,
        sample_rate=cfg.SAMPLE_RATE, seed=cfg.SEED,
        max_level_diff_db=cfg.MAX_LEVEL_DIFF_DB,
        default_absorption=getattr(cfg, "DEFAULT_ABSORPTION", None),
        rlr_threads=cfg.RLR_THREADS,
    )


def measure_scene(scene_idx: int, placements: int, out_path: str, fit_db: tuple) -> None:
    """Body of the process for one scene: trace placements x 1 source, save T60s."""
    global FIT_DB
    FIT_DB = fit_db
    builder = make_builder()
    mesh_path = builder.find_mesh(builder.mesh_paths[scene_idx])
    sim, island = builder.initialize_sim_scene(1, mesh_path, cfg.SEED + scene_idx)
    try:
        results = []
        for _ in range(placements * 3):  #invalid placements are skipped
            rirs = builder.place_sources(sim, 1, island, cfg.MAX_DISTANCE)
            if rirs is None:
                continue
            rir = rirs[0]  #(2 ears, taps)
            results.append({
                "rir_seconds": rir.shape[1] / builder.sample_rate,
                "ears": [rir_t60s(rir[c], builder.sample_rate) for c in range(rir.shape[0])],
            })
            if len(results) == placements:
                break
    finally:
        sim.close()
        if os.path.exists(builder.scene_material_path()):
            os.remove(builder.scene_material_path())
    with open(out_path, "w") as f:
        json.dump({"scene": f"scene_{scene_idx}", "mesh": mesh_path, "placements": results}, f)


def scene_summary(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    values = {}
    for p in data["placements"]:
        for ear in p["ears"]:
            for band, t in ear.items():
                values.setdefault(band, []).append(t)
    row = {"scene": data["scene"], "placements": len(data["placements"])}
    for band in ["mid", "broadband"] + [f"{fc}Hz" for fc in OCTAVE_BANDS]:
        v = np.array(values.get(band, []), dtype=float)
        row[f"t60_{band}"] = round(float(np.nanmedian(v)), 3) if np.isfinite(v).any() else float("nan")
    mid = np.array(values.get("mid", []), dtype=float)
    row["valid_mid"] = round(float(np.isfinite(mid).mean()), 2) if len(mid) else 0.0
    lengths = [p["rir_seconds"] for p in data["placements"]]
    row["rir_seconds"] = round(float(np.median(lengths)), 3) if lengths else float("nan")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=int, nargs=2, metavar=("FIRST", "STOP"), default=None,
                        help="scene index range [FIRST, STOP) (default: all)")
    parser.add_argument("--placements", type=int, default=10, help="random placements per scene")
    parser.add_argument("--timeout", type=float, default=900, help="seconds per scene before it is skipped")
    parser.add_argument("--fit-db", type=float, nargs=2, default=list(FIT_DB), metavar=("HI", "LO"),
                        help="decay range fitted (default -5 -25, i.e. T20; -5 -15 is T10 for short RIRs)")
    parser.add_argument("--scores", default=None, help="per_scene.csv from loss_distribution.py, to correlate")
    parser.add_argument("--out", default="t60")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from static_dataset_builder_cl import SpatialSoundMixDatasetBuilder
    num_scenes = len(SpatialSoundMixDatasetBuilder.find_scenes(cfg.MESH_DIRS, True))
    first, stop = args.scenes or (0, num_scenes)
    print(f"default absorption: {getattr(cfg, 'DEFAULT_ABSORPTION', None)}, "
          f"scenes {first}-{stop - 1} of {num_scenes}, {args.placements} placements each")

    ctx = mp.get_context("spawn")
    for i in range(first, min(stop, num_scenes)):
        out_path = os.path.join(args.out, f"scene_{i}.json")
        if os.path.exists(out_path):
            continue
        proc = ctx.Process(target=measure_scene, args=(i, args.placements, out_path, tuple(args.fit_db)))
        proc.start()
        proc.join(args.timeout)
        if proc.is_alive():
            proc.kill()
            proc.join()
        if os.path.exists(out_path):
            row = scene_summary(out_path)
            print(f"scene_{i}: T60 mid {row['t60_mid']:.2f} s  broadband {row['t60_broadband']:.2f} s")
        else:
            print(f"scene_{i}: skipped (exit code {proc.exitcode})")

    rows = [scene_summary(os.path.join(args.out, f)) for f in os.listdir(args.out)
            if f.startswith("scene_") and f.endswith(".json")]
    if not rows:
        return
    rows.sort(key=lambda r: -np.nan_to_num(r["t60_mid"], nan=-1))
    with open(os.path.join(args.out, "t60_scenes.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    valid = np.mean([r["valid_mid"] for r in rows])
    if valid < 0.8:
        print(f"\nonly {valid:.0%} of RIRs decayed far enough for the fit: the RIRs end early. "
              "Delete the scene files and rerun with --fit-db -5 -15 (T10).")
    mids = np.array([r["t60_mid"] for r in rows], dtype=float)
    mids = mids[np.isfinite(mids)]
    if len(mids) == 0:
        return
    print(f"\n{len(rows)} scenes. T60 mid (s): median {np.median(mids):.2f}  "
          + "  ".join(f"p{p} {np.percentile(mids, p):.2f}" for p in (5, 25, 75, 95))
          + f"  max {mids.max():.2f}")
    bands = [f"t60_{fc}Hz" for fc in OCTAVE_BANDS]
    print("median per band (s):  " + "  ".join(
        f"{b[4:]} {np.nanmedian([r[b] for r in rows]):.2f}" for b in bands))
    print("longest:  " + "  ".join(f"{r['scene']} {r['t60_mid']:.2f}" for r in rows[:5]))

    if args.scores:
        with open(args.scores) as f:
            scores = {r["scene"]: float(r["mean_sa_sdr"]) for r in csv.DictReader(f)}
        pairs = [(r["t60_mid"], scores[r["scene"]]) for r in rows
                 if r["scene"] in scores and np.isfinite(r["t60_mid"])]
        if len(pairs) > 2:
            t, s = np.array(pairs).T
            print(f"\ncorrelation of scene T60 mid with scene SA-SDR ({len(pairs)} scenes): "
                  f"{np.corrcoef(t, s)[0, 1]:+.2f}")
    print(f"written to {args.out}/")


if __name__ == "__main__":
    main()
