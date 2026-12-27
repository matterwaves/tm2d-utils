"""Calibrate the pixel size and the B factor of an atomic template on particles of known pose, by the 2DTM SNR.

    python -m tm2d_utils.scripts.calibrate_pixel_b --micrographs <micrographs STAR> --particles <particles STAR> \
        --model <atoms .pdb/.cif> [--optimize both|pixel|B] [--out calibration.pdf]

Each particle is scored at its own position (best within +-radius px) and orientation, with the micrograph's CTF,
over a grid of template pixel sizes and B factors; the result is the grid point of highest mean SNR over all
particles, refined with parabolas. No orientation search: the poses come from the particles STAR file (a RELION
refinement, or a 2DTM search written as STAR).

  pixel size: the Peng template (tm2d.TemplateAtomic, CTF-free) is rendered at pixel * scale, while the micrograph,
    its CTF and its whitening stay on the nominal pixel. The best scale is the ratio of the micrograph's true pixel
    size to the nominal one, relative to the length scale of the atomic model.
  B factor: tm2d's CTF B, exp(-B s^2 / 4), on top of the default coherence envelopes. It is applied on the micrograph
    side; it is the same as TemplateAtomic(extra_B=B).
  --optimize both (default): the two-dimensional grid. The best pixel size depends on the B factor (on apoferritin,
    the best scale fell by 0.2% from B 0 to 120 A^2), so a pixel size calibrated at one B holds at that B only.
  --optimize pixel: scales at --fixed-B.
  --optimize B: B factors at the nominal pixel (--pixel).

The CTF is the micrograph's (one per micrograph, from the micrographs STAR file, as tm2d_utils.relion.ctf_from_relion
reads it; RELION's rlnCtfBfactor is ignored); --defocus and --peak-phase replace the STAR values for every micrograph
(for in-focus data, where CTFFIND's values are not reliable). Particles whose crop leaves the micrograph are skipped.
The micrograph is whitened by its radial power spectrum and filtered once per B (tm2d.prefilter), as tm2d's
image-side search does, so at the nominal pixel and the search's CTF the scores are the search's SNR at the particles.

Output: a PDF (the mean SNR over the grid, the optimum in the title), <name>_settings.json (the arguments,
tm2d_utils.provenance() and the template geometry; --settings repeats the run) and <name>.star:
  data_calibration   the optimum: tmPixelSizeFit, tmPixelSizeError, tmPixelScaleFit, tmBfactorFit, tmBfactorError,
                     tmMeanSnr, tmBfactorAtNominalPixel, ... (errors: bootstrap over particles; an axis the grid does
                     not vary keeps its label without Fit: tmBfactor with --optimize pixel, tmPixelScale with B)
  data_grid          the axes that vary (tmPixelScale, tmBfactor) and tmMeanSnr for every grid point
  data_micrographs   rlnMicrographName, tmPixelSize, tmDefocus and the phase plate used (tmPhaseShift, tmLppPeak,
                     tmLppOffset), tmParticleCount, tmSkippedCount, and the optimum of that micrograph alone
                     (tmPixelScaleFit, tmBfactorFit, tmMeanSnr)
  data_particles     rlnMicrographName, rlnCoordinateX/Y, rlnAngleRot/Tilt/Psi of every scored particle, its rescored
                     SNR at the grid point nearest the optimum (tmSnrRescored) and at the nominal pixel and that B
                     (tmSnrRescoredNominalPixel)
"""
import argparse
import os

import numpy as np

from tm2d_utils.scripts import _common as C

def optimum(mean_snr, scales, Bs):
    """(scale, B, SNR, at_edge, best scale per B) of the maximum of mean_snr (len(Bs), len(scales)): for each B the
    peak in scale, then the peak of those peaks in B, and the scale at that B interpolated between the B factors.
    at_edge: the optimum's B is at the edge of the B grid, or the scale peak of the B rows next to it is at the edge
    of the scale grid (rows of other B factors do not count)."""
    per_B = [C.peak(scales, row) for row in mean_snr]
    loc = np.array([p[0] for p in per_B])
    val = np.array([p[1] for p in per_B])
    B, snr, e = C.peak(Bs, val)
    scale = float(np.interp(B, Bs, loc)) if len(Bs) > 1 else float(loc[0])
    j = int(np.searchsorted(Bs, B))                        # Bs[j - 1] < B <= Bs[j]
    rows = [j] if j < len(Bs) and Bs[j] == B else [k for k in (j - 1, j) if 0 <= k < len(Bs)]
    edge = any(per_B[k][2] for k in rows)
    return scale, B, snr, edge or e, loc


def bootstrap(snr, scales, Bs, n=200, seed=0):
    """Standard deviations of the optimum (scale, B) over resamplings of the particles. snr (P, len(Bs), len(scales))."""
    rng = np.random.default_rng(seed)
    out = np.array([optimum(snr[rng.integers(0, len(snr), len(snr))].mean(0), scales, Bs)[:2] for _ in range(n)])
    return out.std(0)


def calibrate(args, scales, Bs, log=print):
    """Scores (P, len(Bs), len(scales)) of every usable particle, a record per micrograph, and the geometry."""
    import vkdispatch as vd
    import tm2d
    from tm2d_utils import get_protein_radius, particles_from_star, whitener

    entries = C.micrograph_entries(args, args.particles, args.max_micrographs)
    vd.make_context(multi_queue=True, device_ids=[int(args.device)])
    coords, elements, bfactors = C.load_model(args, log)
    pix0 = args.pixel or float(entries[0]["optics"].get("rlnMicrographPixelSize", 0) or 0) or None
    box = args.box
    if box is None:
        if pix0 is None:
            raise ValueError("give --box or --pixel")
        box = tm2d.next_fft_size(int(np.ceil(1.5 * 2 * get_protein_radius(coords) / (pix0 * min(scales)))))
    template = tm2d.TemplateAtomic((box, box), coords, elements, bfactors)
    scorer = C.ParticleScorer(template, scales, radius=args.radius)
    snr, records = [], []
    for k, e in enumerate(entries):
        data, header_pixel = C.read_micrograph(e["path"])
        pix = C.pixel_of(args, e["optics"], header_pixel)
        ctf, _ = C.micrograph_ctf(args, e["optics"], e["micrograph"])
        data = data - data.mean()
        weights = whitener.whitening_radial_weights(data[None], pixel_size=pix)
        positions, rotations = particles_from_star(e["particles"], pix)
        s, used = scorer.score(data, pix, weights, [C.ctf_copy(ctf, B=float(b)) for b in Bs], positions, rotations)
        snr.extend(s)
        records.append(dict(micrograph=e["name"], pixel=pix, defocus=-float(ctf.C1),
                            phase_labels=C.phase_labels(ctf), particles=len(used),
                            skipped=len(positions) - len(used), used=e["particles"].iloc[used]))
        log(f"[{k + 1}/{len(entries)}] {os.path.basename(e['name'])}: {len(used)} particles "
            f"({len(positions) - len(used)} too close to the edge), pixel {pix:g} A, defocus {-float(ctf.C1):.0f} A")
    return np.array(snr, np.float32), records, dict(box=box, crop=scorer.crop, radius=args.radius)


def plot(snr, mic_index, scales, Bs, pix, res, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mean = snr.mean(0)
    px = pix * scales
    n_mic = int(mic_index.max()) + 1
    if len(Bs) > 1 and len(scales) > 1:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
        dx, dB = (px[1] - px[0]) / 2, (Bs[1] - Bs[0]) / 2
        im = ax1.imshow(mean, origin="lower", aspect="auto", cmap="viridis",
                        extent=(px[0] - dx, px[-1] + dx, Bs[0] - dB, Bs[-1] + dB))
        fig.colorbar(im, ax=ax1, label="mean SNR")
        ax1.plot(pix * res["peak_scale_per_B"], Bs, "w.-", lw=1, label="best pixel size at each B")
        for m in res["micrographs"]:
            ax1.plot(pix * m["scale"], m["B"], "X", color="orange", mec="k", mew=0.5, ms=8)
        ax1.plot([], [], "X", color="orange", mec="k", mew=0.5, label="optimum of each micrograph")
        ax1.plot(pix * res["scale"], res["B"], "r*", ms=15, label="optimum")
        ax1.axvline(pix, color="w", ls=":", lw=1)
        ax1.set_xlabel("template pixel size [Å]")
        ax1.set_ylabel("B factor [Å²]")
        ax1.legend(loc="upper left", fontsize=8)
        cmap = plt.get_cmap("viridis")
        for j, B in enumerate(Bs):
            ax2.plot(px, mean[j], color=cmap(j / max(1, len(Bs) - 1)), lw=2 if j == int(np.argmin(abs(Bs - res["B"]))) else 1,
                     label=f"B {B:g} Å²")
        ax2.axvline(pix * res["scale"], color="r", lw=1)
        ax2.axvline(pix, color="k", ls=":", lw=1)
        ax2.set_xlabel("template pixel size [Å]   (dotted: nominal, red: optimum)")
        ax2.set_ylabel("mean SNR")
        ax2.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    else:
        fig, ax = plt.subplots(figsize=(7.5, 5))
        x, y, xo, lab = (px, mean[0], pix * res["scale"], "template pixel size [Å]") if len(scales) > 1 else \
            (Bs, mean[:, 0], res["B"], "B factor [Å²]")
        for k in range(n_mic):
            yk = snr[mic_index == k].mean(0)
            yk = yk[0] if len(scales) > 1 else yk[:, 0]
            ax.plot(x, yk / yk.max() * y.max(), color="0.75", lw=0.8)
        ax.plot([], [], color="0.75", lw=0.8, label="each micrograph (scaled to the same maximum)")
        ax.plot(x, y, "k.-", lw=2, label="all particles")
        ax.axvline(xo, color="r", lw=1, label="optimum")
        if len(scales) > 1:
            ax.axvline(pix, color="k", ls=":", lw=1, label="nominal")
        ax.set_xlabel(lab)
        ax.set_ylabel("mean SNR")
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def write_results(path, res, snr, scales, Bs, records, optimize):
    """The results as a STAR file (see the module text)."""
    import pandas as pd
    from tm2d_utils import write_star
    pix = res["nominal_pixel"]
    nan = float("nan")
    fit_scale = "Fit" if len(scales) > 1 else ""        # a value the grid varies is the optimum's: ...Fit
    fit_B = "Fit" if len(Bs) > 1 else ""
    cal = {"tmOptimize": optimize, "tmPixelSize" + fit_scale: res["pixel_size"], "tmPixelSizeError": res["pixel_error"],
           "tmPixelScale" + fit_scale: res["scale"], "tmPixelScaleError": res["scale_error"],
           "tmBfactor" + fit_B: res["B"], "tmBfactorError": res["B_error"], "tmMeanSnr": res["snr"],
           "tmOptimumAtGridEdge": int(res["at_grid_edge"]), "tmNominalPixelSize": pix,
           "tmBfactorAtNominalPixel": nan if res["B_at_nominal_pixel"] is None else res["B_at_nominal_pixel"],
           "tmParticleCount": len(snr), "tmMicrographCount": len(records)}
    S, Bg = np.meshgrid(scales, Bs)
    axes = [("tmPixelScale", S.ravel(), len(scales)), ("tmBfactor", Bg.ravel(), len(Bs))]
    grid = pd.DataFrame({k: v for k, v, n in axes if n > 1})    # the axes that vary; pixel = tmPixelScale x nominal
    grid["tmMeanSnr"] = snr.mean(0).ravel()
    per = {m["micrograph"]: m for m in res["micrographs"]}
    mics = pd.DataFrame([{"rlnMicrographName": r["micrograph"], "tmPixelSize": r["pixel"], "tmDefocus": r["defocus"],
                          **r["phase_labels"], "tmParticleCount": r["particles"], "tmSkippedCount": r["skipped"],
                          "tmPixelScale" + fit_scale: per.get(r["micrograph"], {}).get("scale", nan),
                          "tmBfactor" + fit_B: per.get(r["micrograph"], {}).get("B", nan),
                          "tmMeanSnr": per.get(r["micrograph"], {}).get("snr", nan)} for r in records])
    jb, js = int(np.argmin(abs(Bs - res["B"]))), int(np.argmin(abs(scales - res["scale"])))
    j1 = int(np.argmin(abs(scales - 1.0)))
    keep = ["rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY", "rlnOriginXAngst", "rlnOriginYAngst",
            "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]
    parts = pd.concat([r["used"][[k for k in keep if k in r["used"]]] for r in records], ignore_index=True)
    parts["tmSnrRescored"] = snr[:, jb, js]
    parts["tmSnrRescoredNominalPixel"] = snr[:, jb, j1]
    write_star(path, particles=parts, blocks={"calibration": cal, "grid": grid, "micrographs": mics})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tm2d_utils.scripts.calibrate_pixel_b",
                                 description=__doc__.split("\n\n")[0],
                                 formatter_class=C.formatter(), epilog=__doc__.split("\n\n", 1)[1])
    C.add_micrograph_args(ap)
    ap.add_argument("--particles", required=True, help="RELION particles STAR file: coordinates, origins, angles")
    C.add_model_args(ap)
    ap.add_argument("--out", default="calibration.pdf", help="the figure (PDF); <name>.star (results) and "
                    "<name>_settings.json are written beside it")
    ap.add_argument("--optimize", choices=["both", "pixel", "B"], default="both")
    ap.add_argument("--scales", default="0.98:1.02:0.002", help="template pixel / nominal pixel: a:b:step, a,b,c,... or one value")
    ap.add_argument("--B", default="0:120:10", help="B factors [A^2]: a:b:step, a,b,c,... or one value")
    ap.add_argument("--fixed-B", type=float, default=45.0, help="the B factor of --optimize pixel [A^2]")
    ap.add_argument("--max-micrographs", type=int, default=5)
    ap.add_argument("--box", type=int, help="template box [px] (default: 1.5 x the model's diameter)")
    ap.add_argument("--radius", type=int, default=8, help="the best score within +-radius px of each particle counts")
    C.add_ctf_args(ap)
    ap.add_argument("--device", type=int, default=0, help="vkdispatch device id")
    ap.add_argument("--bootstrap", type=int, default=200)
    C.add_settings_arg(ap)
    args = C.parse_args(ap, argv)

    scales = C.grid(args.scales) if args.optimize in ("both", "pixel") else np.array([1.0])
    Bs = C.grid(args.B) if args.optimize in ("both", "B") else np.array([args.fixed_B])
    snr, records, geom = calibrate(args, scales, Bs)
    if len(snr) == 0:
        raise SystemExit("no particle could be scored")
    mic_index = np.concatenate([np.full(r["particles"], k) for k, r in enumerate(records)])
    pix = records[0]["pixel"]
    scale, B, best, edge, loc = optimum(snr.mean(0), scales, Bs)
    err_scale, err_B = bootstrap(snr, scales, Bs, args.bootstrap) if args.bootstrap else (np.nan, np.nan)
    per_mic = []
    for k, r in enumerate(records):
        if r["particles"]:
            s, b, v, _, _ = optimum(snr[mic_index == k].mean(0), scales, Bs)
            per_mic.append(dict(micrograph=r["micrograph"], particles=r["particles"], scale=s, B=b, snr=v))
    i1 = int(np.argmin(abs(scales - 1.0)))
    B_at_nominal = C.peak(Bs, snr.mean(0)[:, i1])[0] if len(Bs) > 1 and abs(scales[i1] - 1) < 1e-9 else None
    res = dict(scale=scale, B=B, pixel_size=pix * scale, snr=best, at_grid_edge=edge, scale_error=float(err_scale),
               B_error=float(err_B), pixel_error=float(pix * err_scale), nominal_pixel=pix,
               B_at_nominal_pixel=B_at_nominal, peak_scale_per_B=loc, micrographs=per_mic)

    n = f"{len(snr)} particles, {len(records)} micrographs"
    if args.optimize == "both":
        title = (f"pixel {pix * scale:.4f} ± {pix * err_scale:.4f} Å (×{scale:.4f} of {pix:g} Å), "
                 f"B {B:.0f} ± {err_B:.0f} Å²   ({n})")
    elif args.optimize == "pixel":
        title = f"pixel {pix * scale:.4f} ± {pix * err_scale:.4f} Å (×{scale:.4f} of {pix:g} Å) at B {Bs[0]:g} Å²   ({n})"
    else:
        title = f"B {B:.1f} ± {err_B:.1f} Å² at pixel {pix:g} Å   ({n})"
    if edge:
        title += "\nWARNING: the optimum is at the edge of the grid; widen it"
    plot(snr, mic_index, scales, Bs, pix, res, args.out, title)

    write_results(os.path.splitext(args.out)[0] + ".star", res, snr, scales, Bs, records, args.optimize)
    C.write_settings(os.path.splitext(args.out)[0] + "_settings.json", args, geometry=geom)
    print(title.replace("\n", " "))
    if B_at_nominal is not None:
        print(f"B at the nominal pixel {pix:g} A: {B_at_nominal:.1f} A^2")
    print(f"figure {args.out}")


if __name__ == "__main__":
    main()
