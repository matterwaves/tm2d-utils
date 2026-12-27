"""Rescore particles of known position and orientation over a grid of CTF settings: defocus and LPP phase per micrograph,
SNR per particle.

    python -m tm2d_utils.scripts.rescore --micrographs <micrographs STAR> --particles <particles STAR>
        --model <atoms .pdb/.cif> --out <dir> [--defocus-grid rel:-150:300:25] [--peak-phases 86] [--B 45] [--top 50]
        [--devices 0,1,2,3]

For each micrograph with particles in --particles (the picks.star of tm2d_utils.scripts.search_relion, or a RELION
particles file: positions from rlnCoordinateX/Y and rlnOriginX/YAngst, poses from rlnAngleRot/Tilt/Psi): every particle
is scored with its own pose under every CTF setting of the grid, as the image-side search scores it (the micrograph
whitened and filtered once per setting, tm2d.prefilter; the largest SNR within +-radius px of the particle; see
_common.ParticleScorer). Particles whose crop (the template box + 2 radius, rounded up to an FFT size) does not lie
inside the micrograph are left out.

  grid       --defocus-grid [[A], underfocus positive]: a:b:step (absolute) or rel:a:b:step (relative to each
             micrograph's defocus);
             x --peak-phases [deg] (default: each micrograph's rlnPhaseShift, or --peak-phase; the peak phase of the
             phase plate --phase-plate names: the LPP's phase at lpp_long_offset 0, or the constant phase of a dc
             phase plate; rel:a:b:step is relative to that default);
             x --B [A^2]
             x --lpp-offsets [fringes, tm2d's lpp_long_offset].
             Each takes a:b:step, a,b,c,... or one value; a value that starts with a minus sign goes after "="
             (--defocus-grid=-200:200:25). The astigmatism (rlnDefocusU - V, rlnDefocusAngle) is kept; the rest of the
             CTF is the micrograph's, as tm2d_utils.scripts.search_relion builds it.
  selection  the particles whose mean SNR is maximized: all, or the --top N by --rank-by (default tmSnr, the full
             search's SNR in picks.star).
  optimum    for each combination of phase, B and offset, the defocus at the maximum of the selection's mean SNR
             (a parabola through the largest value and up to two neighbors on each side); the best combination is
             the one with the largest maximum, refined by a parabola along the one axis that varies, if only one
             does. Errors: bootstrap over the selected particles (--bootstrap).

Each micrograph runs in its own process, with a time limit and one retry; a micrograph whose <stem>_rescore.star
exists is skipped. Outputs in --out:

  settings.json             the arguments and tm2d_utils.provenance() (--settings settings.json repeats a run)
  <stem>_rescore.star       data_rescore   the micrograph: tmMicrographDefocus, tmPhasePlate, tmPixelSize, counts;
                                           the optimum: tmDefocusFit, tmDefocusError, tmMeanSnr, tmOptimumAtGridEdge;
                                           the phase plate (_common.phase_labels: tmPhaseShift, the phase of the
                                           unscattered beam; tmLppPeak and tmLppOffset with an LPP) and tmBfactor. A
                                           setting the grid varies is written as the optimum's, with Fit appended
                                           (tmLppOffsetFit, tmPhaseShiftFit, ...), and the refined one with its error
                                           (tmLppOffsetError); a constant one keeps its label. --peak-phases sets
                                           tmLppPeak with --phase-plate laser and tmPhaseShift with dc.
                            data_fits      per combination of the settings that vary: their values (and tmPhaseShift
                                           when it varies), tmDefocusFit (that combination's best defocus), tmMeanSnr,
                                           tmOptimumAtGridEdge
                            data_particles the particles as given, with tmSnrRescored (at the micrograph's optimum,
                                           interpolated linearly along defocus), tmDefocusParticle and tmSnrParticle
                                           (each particle's own peak along defocus at the best combination; much less
                                           precise than the micrograph's), tmSelected. The input's columns are passed
                                           through unchanged: rlnDefocusU/V and rlnPhaseShift stay the search's, the
                                           fitted values are in data_rescore.
                            data_grid      every particle x setting: tmParticleIndex (row of data_particles), tmDefocus,
                                           the settings that vary, tmSnrRescored
  rescore.star              data_micrographs: the data_rescore rows of all micrographs
  particles.star            data_optics and data_particles of all micrographs
"""
import argparse
import os
import sys
import time

import numpy as np

from tm2d_utils.scripts import _common as C


def grid_of(spec, center):
    """Values of a grid spec (defocus [A] or phase [deg]): a:b:step, a,b,... or a; prefix rel: for values relative to
    center."""
    if spec.startswith("rel:"):
        return C.grid(spec[4:]) + center
    return C.grid(spec)


def peak_along(defoci, curves):
    """(defocus, value, at_edge) of the peak of each row of curves (..., len(defoci)) along defoci."""
    curves = np.asarray(curves, float)
    flat = curves.reshape(-1, curves.shape[-1])
    peaks = np.array([C.peak(defoci, row) for row in flat], float)
    shape = curves.shape[:-1]
    return peaks[:, 0].reshape(shape), peaks[:, 1].reshape(shape), peaks[:, 2].astype(bool).reshape(shape)


def optimum(mean_snr, defoci, combos, axis_values):
    """The best defocus of each combination (rows of mean_snr (n_combos, len(defoci))), and the overall optimum:
    dict(row, defocus, snr, edge, axis, axis_value). axis_values: {name: values per combination}; when exactly one
    of them varies, the optimum along it is refined by a parabola through the per-combination maxima, and the defocus
    is the per-combination best defocus interpolated at the refined value."""
    combo_defocus, combo_snr, combo_at_edge = peak_along(defoci, mean_snr)
    best_row = int(np.nanargmax(combo_snr))
    out = dict(row=best_row, defocus=float(combo_defocus[best_row]), snr=float(combo_snr[best_row]),
               edge=bool(combo_at_edge[best_row]), axis=None, axis_value=None,
               per_combo=(combo_defocus, combo_snr, combo_at_edge))
    varying = [axis for axis, vals in axis_values.items() if len(np.unique(vals)) > 1]
    if len(varying) == 1:
        axis = varying[0]
        axis_grid = np.asarray(axis_values[axis], float)
        order = np.argsort(axis_grid)
        axis_best, snr_best, axis_at_edge = C.peak(axis_grid[order], combo_snr[order])
        out.update(axis=axis, axis_value=axis_best, snr=snr_best, edge=out["edge"] or axis_at_edge,
                   defocus=float(np.interp(axis_best, axis_grid[order], combo_defocus[order])))
    return out


def bootstrap(snr, defoci, combos, axis_values, n_resamples, seed=0):
    """Standard deviations of the optimum's defocus and axis value over resamplings of the particles (rows of snr)."""
    if n_resamples <= 0 or len(snr) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    defocus_samples, axis_samples = [], []
    for _ in range(n_resamples):
        resampled = optimum(snr[rng.integers(0, len(snr), len(snr))].mean(0), defoci, combos, axis_values)
        defocus_samples.append(resampled["defocus"])
        axis_samples.append(np.nan if resampled["axis_value"] is None else resampled["axis_value"])
    return float(np.std(defocus_samples)), float(np.std(axis_samples)) if np.isfinite(axis_samples).any() else np.nan


def interp(defoci, snr, defocus):
    """Each row of snr (particles, len(defoci)) at the given defocus, linearly interpolated (held at the ends)."""
    if len(defoci) == 1:
        return snr[:, 0]
    index = int(np.clip(np.searchsorted(defoci, defocus) - 1, 0, len(defoci) - 2))
    weight = float(np.clip((defocus - defoci[index]) / (defoci[index + 1] - defoci[index]), 0, 1))
    return (1 - weight) * snr[:, index] + weight * snr[:, index + 1]


def rescore_one(args, index, log=print):
    import pandas as pd
    import vkdispatch as vd
    import tm2d
    from tm2d_utils import get_protein_radius, particles_from_star, whitener, write_star

    entry = C.micrograph_entries(args, args.particles)[index]
    stem = C.stem_of(entry["name"])
    image, header_pixel = C.read_micrograph(entry["path"])
    pixel = C.pixel_of(args, entry["optics"], header_pixel)
    ctf, _ = C.micrograph_ctf(args, entry["optics"], entry["micrograph"])
    micrograph_defocus = -float(ctf.C1)
    defoci = grid_of(args.defocus_grid, micrograph_defocus)
    phase_field = {"laser": "lpp_phase_shift", "dc": "dc_phase_shift"}.get(args.phase_plate)    # where the phase acts
    if phase_field is None and args.peak_phases:
        raise ValueError("--peak-phases needs a phase plate: --phase-plate laser or dc")
    micrograph_phase = float(getattr(ctf, phase_field)) if phase_field else 0.0
    phases = grid_of(args.peak_phases, micrograph_phase) if args.peak_phases else np.array([micrograph_phase])
    b_factors, lpp_offsets = C.grid(args.B), C.grid(args.lpp_offsets)
    combos = [(phase, b_factor, offset) for b_factor in b_factors for offset in lpp_offsets for phase in phases]
    settings = [C.ctf_copy(ctf, C1=-float(defocus), B=float(b_factor), lpp_long_offset=float(offset),
                           **({phase_field: float(phase)} if phase_field else {}))
                for phase, b_factor, offset in combos for defocus in defoci]

    vd.make_context(multi_queue=True, device_ids=[int(device) for device in args.devices.split(",")])
    coords, elements, bfactors = C.load_model(args, log=lambda *_: None)
    box = args.box or tm2d.next_fft_size(int(np.ceil(1.5 * 2 * float(get_protein_radius(coords)) / pixel)))
    template = tm2d.TemplateAtomic((box, box), coords, elements, bfactors)
    scorer = C.ParticleScorer(template, radius=args.radius)

    t0 = time.perf_counter()
    image = image - image.mean()
    weights = whitener.whitening_radial_weights(image[None], pixel_size=pixel)
    positions, rotations = particles_from_star(entry["particles"], pixel)
    scores, kept = scorer.score(image, pixel, weights, settings, positions, rotations)
    seconds = time.perf_counter() - t0
    particles = entry["particles"].iloc[kept].reset_index(drop=True)
    snr = scores[:, :, 0].astype(np.float64).reshape(len(kept), len(combos), len(defoci))  # (particles, combos, defoci)

    if args.top:
        if args.rank_by not in particles:
            raise ValueError(f"--rank-by {args.rank_by}: no such column in {args.particles}; give --top 0 to use all")
        selected = np.argsort(-particles[args.rank_by].to_numpy(float), kind="stable")[:args.top]
    else:
        selected = np.arange(len(particles))
    phase_axis = "tmLppPeak" if args.phase_plate == "laser" else "tmPhaseShift"      # what --peak-phases sets
    axis_values = {phase_axis: [c[0] for c in combos], "tmBfactor": [c[1] for c in combos],
                   "tmLppOffset": [c[2] for c in combos]}
    varying = [k for k, values in axis_values.items() if len(np.unique(values)) > 1]

    def combo_ctf(phase, b_factor, offset):
        return C.ctf_copy(ctf, B=float(b_factor), lpp_long_offset=float(offset),
                          **({phase_field: float(phase)} if phase_field else {}))

    combo_phase = np.array([C.phase_labels(combo_ctf(*c))["tmPhaseShift"] for c in combos])
    nan = float("nan")
    if len(selected):
        best = optimum(snr[selected].mean(0), defoci, combos, axis_values)
        defocus_error, axis_error = bootstrap(snr[selected], defoci, combos, axis_values, args.bootstrap)
    else:
        best, defocus_error, axis_error = None, nan, nan

    info = {"rlnMicrographName": entry["name"], "tmParticleCount": len(particles),
            "tmSkippedCount": len(positions) - len(kept), "tmSelectedCount": len(selected),
            "tmMicrographDefocus": micrograph_defocus, "tmPhasePlate": args.phase_plate, "tmPixelSize": pixel,
            "tmRescoreSeconds": seconds}
    # the settings: a value the grid varies is the optimum's, labeled ...Fit; a constant one keeps its label
    fitted = set(varying) | ({"tmPhaseShift"} if len(np.unique(combo_phase)) > 1 else set())
    if best is not None:
        best_row = best["row"]
        values = dict(zip(axis_values, combos[best_row]))
        if best["axis"] is not None:
            values[best["axis"]] = best["axis_value"]                  # refined by a parabola along that axis
    else:
        values = dict(zip(axis_values, combos[0]))
    labels = {**C.phase_labels(combo_ctf(values[phase_axis], values["tmBfactor"], values["tmLppOffset"]),
                               lpp=args.phase_plate == "laser"),
              "tmBfactor": float(values["tmBfactor"])}
    for k, v in labels.items():
        if k not in fitted:
            info[k] = v
        elif best is not None:
            info[k + "Fit"] = v
    if best is not None:
        info.update(tmDefocusFit=best["defocus"], tmDefocusError=defocus_error, tmOptimumAtGridEdge=int(best["edge"]),
                    tmMeanSnr=best["snr"])
        if best["axis"] is not None:
            info[best["axis"] + "Error"] = axis_error
        snr_at_best = interp(defoci, snr[:, best_row], best["defocus"])
        info.update(tmMeanSnrSelected=float(snr_at_best[selected].mean()),
                    tmMedianSnrSelected=float(np.median(snr_at_best[selected])))
        particle_defocus, particle_snr, _ = peak_along(defoci, snr[:, best_row])
        particles["tmSnrRescored"] = snr_at_best
        particles["tmDefocusParticle"], particles["tmSnrParticle"] = particle_defocus, particle_snr
        combo_defocus, combo_snr, combo_at_edge = best["per_combo"]
    else:
        combo_defocus = combo_snr = combo_at_edge = np.full(len(combos), nan)
    particles["tmSelected"] = np.isin(np.arange(len(particles)), selected).astype(int)
    fits = pd.DataFrame({k: axis_values[k] for k in varying})
    if "tmPhaseShift" in fitted and "tmPhaseShift" not in fits:
        fits["tmPhaseShift"] = combo_phase
    fits["tmDefocusFit"], fits["tmMeanSnr"] = combo_defocus, combo_snr
    fits["tmOptimumAtGridEdge"] = np.asarray(combo_at_edge, int)
    n_particles, n_combos, n_defoci = snr.shape
    i_particle, i_combo, i_defocus = np.meshgrid(np.arange(n_particles), np.arange(n_combos), np.arange(n_defoci),
                                                 indexing="ij")
    grid = pd.DataFrame({"tmParticleIndex": i_particle.ravel(), "tmDefocus": defoci[i_defocus.ravel()]})
    for k in varying:
        grid[k] = np.asarray(axis_values[k], float)[i_combo.ravel()]
    grid["tmSnrRescored"] = snr.ravel()
    write_star(os.path.join(args.out, f"{stem}_rescore.star"), particles=particles,
               blocks={"rescore": info, "fits": fits, "grid": grid})
    msg = f"{stem}: {len(particles)} particles x {len(settings)} settings in {seconds:.1f} s"
    if best is not None:
        msg += f"; defocus {best['defocus']:.1f} +- {defocus_error:.1f} A (micrograph's {micrograph_defocus:.0f} A)"
        if best["axis"] is not None:
            msg += f", {best['axis']} {best['axis_value']:.3f} +- {axis_error:.3f}"
        msg += f", mean SNR {best['snr']:.2f} ({len(selected)} selected)"
        msg += ", AT THE GRID EDGE" if best["edge"] else ""
    log(msg)


def collect(args, stems):
    import pandas as pd
    from tm2d_utils import read_starfile, write_star
    optics, _ = C.read_micrographs(args.micrographs, args.ctf)
    rows, particle_tables = [], []
    for stem in stems:
        path = os.path.join(args.out, f"{stem}_rescore.star")
        if os.path.exists(path):
            star = read_starfile(path, always_dict=True)
            rows.append(star["rescore"])
            if "particles" in star and len(star["particles"]):
                particle_tables.append(star["particles"])
    if not rows:
        return 0
    write_star(os.path.join(args.out, "rescore.star"), blocks={"micrographs": pd.DataFrame(rows)})
    optics_out = optics.copy()
    if "rlnImagePixelSize" not in optics_out:
        optics_out["rlnImagePixelSize"] = [rows[0]["tmPixelSize"]] * len(optics_out)
    write_star(os.path.join(args.out, "particles.star"), optics=optics_out,
               particles=pd.concat(particle_tables, ignore_index=True) if particle_tables else pd.DataFrame())
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tm2d_utils.scripts.rescore", description=__doc__.split("\n\n")[0],
                                 formatter_class=C.formatter(), epilog=__doc__.split("\n\n", 1)[1])
    C.add_micrograph_args(ap)
    ap.add_argument("--particles", required=True, help="particles STAR file (picks.star of search, or RELION's)")
    C.add_model_args(ap)
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--defocus-grid", default="rel:-200:200:25",
                    help="defocus values [A, underfocus positive]: a:b:step, a,b,..., or rel:a:b:step around each "
                         "micrograph's defocus")
    ap.add_argument("--peak-phases", help="peak phases [deg] of the phase plate --phase-plate names (the LPP's phase "
                    "at lpp_long_offset 0, or a dc phase plate's phase): a:b:step, a,b,..., or rel:a:b:step around "
                    "each micrograph's (default: each micrograph's, or --peak-phase)")
    ap.add_argument("--B", required=True, help="CTF B factor(s) [A^2], required (45 for the apoferritin data; see "
                    "calibrate_pixel_b); 0 for none")
    ap.add_argument("--lpp-offsets", default="0", help="tm2d's lpp_long_offset value(s) [fringes]")
    C.add_ctf_args(ap)
    ap.add_argument("--top", type=int, default=0, help="select the top N particles of each micrograph by --rank-by "
                    "for the micrograph's optimum (0: all)")
    ap.add_argument("--rank-by", default="tmSnr", help="particle column that ranks the selection")
    ap.add_argument("--bootstrap", type=int, default=200, help="resamplings for the errors (0: none)")
    ap.add_argument("--box", type=int, help="template box [px] (default: 1.5 x the model's diameter)")
    ap.add_argument("--radius", type=int, default=8, help="the best score within +-radius px of each particle counts")
    ap.add_argument("--devices", default="0", help="vkdispatch device ids, e.g. 0,1,2,3")
    ap.add_argument("--first", type=int, default=0, help="first micrograph with particles (0-based)")
    ap.add_argument("--count", type=int, help="number of micrographs (default: all from --first)")
    ap.add_argument("--timeout", type=float, default=1200, help="time limit per micrograph [s]")
    C.add_settings_arg(ap)
    ap.add_argument("--index", type=int, help=argparse.SUPPRESS)
    args = C.parse_args(ap, argv)
    if args.peak_phases and args.phase_plate == "none":
        ap.error("--peak-phases needs a phase plate: --phase-plate laser or dc")
    os.makedirs(args.out, exist_ok=True)
    if args.index is not None:
        rescore_one(args, args.index)
        return

    entries = C.micrograph_entries(args, args.particles)
    stems = [C.stem_of(entry["name"]) for entry in entries]
    last = len(entries) if args.count is None else min(len(entries), args.first + args.count)
    settings = os.path.join(args.out, "settings.json")
    C.write_settings(settings, args)
    failed = C.run_workers("tm2d_utils.scripts.rescore", settings, stems, range(args.first, last),
                           lambda k: os.path.join(args.out, f"{stems[k]}_rescore.star"), args.timeout)
    n_micrographs = collect(args, stems)
    print(f"{n_micrographs} micrographs: {os.path.join(args.out, 'rescore.star')}"
          + (f"; FAILED: {failed}" if failed else ""), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
