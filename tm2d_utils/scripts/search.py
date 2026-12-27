"""Search images with an atomic model (2DTM): SNR and z maps, and the picks as a particles STAR file.

    python -m tm2d_utils.scripts.search <image.mrc> [...] --model <atoms .pdb/.cif> --out <dir> --defocus <A>
        --cs <mm> --amp-contrast <Q0> [--peak-phase 86] [--B 45] [--symmetry O] [--planes=-50:50:25] [--devices 0,1,2,3]

For each MRC image (wildcards allowed): the image-side search of tm2d (the CTF and the whitening on the image grid)
with tm2d.TemplateAtomic of the model, over the orientation grid and the defocus planes; the SNR and the z of the best
template at each position; the picks. Every image gets the same CTF, given by the options. For the micrographs of a
RELION STAR file, each with its own CTF, use tm2d_utils.scripts.search_relion.

  orientations   tm2d_utils.get_orientations_healpix(--angular-step, --psi-step, --symmetry), or a STAR file
                 (rlnAngleRot, rlnAngleTilt, rlnAnglePsi) or .npy file given with --orientations.
  CTF            --defocus [A, underfocus positive, no astigmatism], --phase [deg] of the phase plate --phase-plate
                 names (default 0), --voltage [kV], --cs [mm], --amp-contrast (RELION's Q0), as
                 tm2d_utils.relion.ctf_from_relion builds it from RELION's labels, with tm2d's default envelopes
                 (--no-envelopes: none) and the B factor --B (see tm2d_utils.scripts.calibrate_pixel_b).
  planes         defocus planes relative to the defocus [A, underfocus positive]. A list that starts with a minus sign
                 goes after "=" (--planes=-50:50:25).
  picks          local maxima of z above the threshold that allows --false-picks false picks per image in Gaussian
                 noise (tm2d_utils.detection.threshold; N = scored positions x templates), at least --separation x the
                 particle diameter apart (tm2d_utils.detection.find_peaks); the diameter is twice the largest atom
                 distance from the model's center unless --diameter is given.
  pixel size     --pixel, else the MRC header.

Each image runs in its own process (tm2d plans built one after another in one process leak GPU memory), with a time
limit and one retry; an image whose <stem>_search.star exists is skipped, so a run can be stopped and restarted.
Outputs in --out:

  settings.json                  the arguments and tm2d_utils.provenance() (--settings settings.json repeats a run)
  <stem>_snr.mrc, <stem>_z.mrc   the maps (float32, the image's pixel size; positions where the template does not fit
                                 inside the image are not scored and hold NaN)
  <stem>_search.star             data_search (threshold, counts, tmDefocus, the phase plate as tmPhaseShift,
                                 tmLppPeak and tmLppOffset, pixel size, run time) and data_particles (the picks)
  picks.star                     all picks: data_optics (from the options) and data_particles in RELION's form
                                 (rlnMicrographName: the path as given; rlnCoordinateX/Y [px], rlnAngleRot/Tilt/Psi,
                                 rlnDefocusU/V/Angle of the best plane, rlnPhaseShift = tmPhaseShift, the phase of the
                                 unscattered beam), with tmSnr and tmZscore; values that are the same for the whole
                                 image are in search.star only
  search.star                    data_micrographs: the data_search rows of all images

Labels: RELION's where RELION has the quantity, otherwise tm2d_utils.relion.TM_LABELS.
"""
import argparse
import glob
import os
import sys
import time
import warnings

import numpy as np

from tm2d_utils.scripts import _common as C


def add_search_args(ap):
    """The options of the search, shared with search_relion."""
    C.add_model_args(ap)
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--symmetry", default="C1", help="point group of the orientation grid (e.g. O)")
    ap.add_argument("--angular-step", type=float, default=2.5, help="out-of-plane step [deg]")
    ap.add_argument("--psi-step", type=float, default=1.5, help="in-plane step [deg]")
    ap.add_argument("--orientations", help="STAR (rlnAngleRot/Tilt/Psi) or .npy (N, 3) file instead of the grid")
    ap.add_argument("--planes", default="0", help="defocus planes relative to the defocus [A]: a:b:step, a,b,... or a")
    C.add_ctf_args(ap)
    ap.add_argument("--B", type=float, required=True, help="CTF B factor [A^2], required: an atomic model on real "
                    "data needs one (see calibrate_pixel_b); 0 for none")
    ap.add_argument("--box", type=int, help="template box [px] (default: 1.5 x the diameter)")
    ap.add_argument("--diameter", type=float, help="particle diameter [A] (default: from the model)")
    ap.add_argument("--separation", type=float, default=0.75, help="least distance between picks, in diameters")
    ap.add_argument("--false-picks", type=float, default=1.0, help="expected false picks per image (threshold)")
    ap.add_argument("--devices", default="0", help="vkdispatch device ids, e.g. 0,1,2,3")
    ap.add_argument("--first", type=int, default=0, help="first image (0-indexed)")
    ap.add_argument("--count", type=int, help="number of images (default: all from --first)")
    ap.add_argument("--timeout", type=float, default=1200, help="time limit per image [s]")
    C.add_settings_arg(ap)
    ap.add_argument("--index", type=int, help=argparse.SUPPRESS)          # one image, in this process


def read_orientations(args):
    """(N, 3) float64 (rot, tilt, psi) [deg] and a description."""
    if args.orientations:
        if args.orientations.endswith(".npy"):
            angles = np.load(args.orientations)
        else:
            from tm2d_utils import read_starfile
            star = read_starfile(args.orientations, always_dict=True)
            table = (star["particles"] if "particles" in star
                     else next(v for v in star.values() if hasattr(v, "columns")))
            angles = table[["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]].to_numpy()
        return np.asarray(angles, np.float64).reshape(-1, 3), args.orientations
    from tm2d_utils import get_orientations_healpix
    angles = get_orientations_healpix(args.angular_step, args.psi_step, args.symmetry)
    return (np.asarray(angles, np.float64),
            f"get_orientations_healpix({args.angular_step}, {args.psi_step}, {args.symmetry!r})")


def atomic_template(args, pixel):
    """(tm2d.TemplateAtomic of --model, the particle diameter [A]). Box: --box, else 1.5 x the diameter rounded up to
    an FFT size; diameter: --diameter, else twice the largest atom distance from the model's center."""
    import tm2d
    from tm2d_utils import get_protein_radius
    coords, elements, bfactors = C.load_model(args, log=lambda *_: None)
    diameter = args.diameter or 2 * float(get_protein_radius(coords))
    box = args.box or tm2d.next_fft_size(int(np.ceil(1.5 * diameter / pixel)))
    return tm2d.TemplateAtomic((box, box), coords, elements, bfactors), diameter


def search_image(image, pixel, ctf, template, orientations, planes, diameter, false_picks=1.0, separation=0.75):
    """tm2d's image-side search of one image data[row, col] (a vkdispatch context must exist) with a built template
    over orientations (N, 3) (rot, tilt, psi) [deg] and defocus planes ([A], underfocus positive, relative to the
    defocus of ctf), and its picks. ctf (tm2d.CTFParams) is not changed. Returns a dict: the maps snr, z and best
    (orientation index x len(planes) + plane index); positions (the picks [row, col]), pick_z (their z), threshold,
    scored (positions), templates (orientations x planes), seconds (the GPU search)."""
    import vkdispatch as vd
    import tm2d
    from tm2d_utils import detection, whitener
    planes = np.asarray(planes, float)
    C1_values = float(ctf.C1) - planes                           # C1 = -(defocus + relative plane)
    ctf = C.ctf_copy(ctf, C1=None)
    params = tm2d.make_param_set(tm2d.make_ctf_set(ctf, C1=C1_values), rotations=orientations,
                                 pixel_sizes=np.array([pixel]))

    image = (image - image.mean())[None]
    weights = whitener.whitening_radial_weights(image, pixel_size=pixel)
    results = tm2d.ResultsPixel(image.shape, exclude_edges="auto")
    comparator = tm2d.ComparatorCrossCorrelation(image.shape, template.get_shape(), norm_method="fused")
    plan = tm2d.Plan(template, comparator, results, ctf_params=ctf, template_batch_size=2, ctf_side="image",
                     ctf_batch_size=len(C1_values))
    plan.set_data(image.astype(np.float32), weights)
    plan.prepare(params)
    t0 = time.perf_counter()
    plan.run(params, compile_results=False)
    vd.queue_wait_idle()
    seconds = time.perf_counter() - t0
    n_templates = params.get_total_count()
    results.compile_results(n_templates)

    snr = np.asarray(results.get_mip()[0], np.float32)
    z = np.asarray(results.get_zscore()[0], np.float32)
    best = np.asarray(results.get_best_index_array()[0])        # orientation * planes + plane
    valid = np.isfinite(z)
    threshold = detection.threshold(int(valid.sum()) * n_templates, false_picks)
    positions, pick_z = detection.find_peaks(np.where(valid, z, -np.inf), threshold,
                                    exclusion_radius=separation * diameter / pixel)
    return dict(snr=snr, z=z, best=best, positions=positions, pick_z=np.asarray(pick_z, float), threshold=threshold,
                scored=int(valid.sum()), templates=n_templates, seconds=seconds)


def best_pose(result, positions, orientations, planes):
    """(rotations (N, 3), defocus plane [A] relative to the image's) of the best template at each of the positions
    [row, col]."""
    best_index = np.array([int(result["best"][y, x]) for y, x in np.asarray(positions, int).reshape(-1, 2)], int)
    return np.asarray(orientations)[best_index // len(planes)], np.asarray(planes, float)[best_index % len(planes)]


def particles_at(positions, rotations, pick_planes, micrograph_name, mic, optics_group=1, **columns):
    """A particles table (tm2d_utils.particles_to_star) of positions [row, col] with rotations, the CTF columns of
    mic (RELION labels; rlnDefocusU/V shifted by each pick's plane), and then the further columns."""
    from tm2d_utils import particles_to_star
    U, V = float(mic["rlnDefocusU"]), float(mic["rlnDefocusV"])
    return particles_to_star(positions, rotations, micrograph_name=micrograph_name,
                             rlnDefocusU=U + pick_planes, rlnDefocusV=V + pick_planes,
                             rlnDefocusAngle=float(mic.get("rlnDefocusAngle", 0.0)),
                             rlnPhaseShift=float(mic.get("rlnPhaseShift", 0.0)),
                             rlnOpticsGroup=int(optics_group), **columns)


def picks_of(result, orientations, planes, micrograph_name, mic, optics_group=1):
    """(the picks of search_image as a particles table with tmSnr and tmZscore, their rotations)."""
    positions = result["positions"]
    rotations, pick_planes = best_pose(result, positions, orientations, planes)
    snr = result["snr"][positions[:, 0], positions[:, 1]].astype(float)
    return particles_at(positions, rotations, pick_planes, micrograph_name, mic, optics_group, tmSnr=snr,
                        tmZscore=result["pick_z"]), rotations


def search_info(result, micrograph_name, ctf, pixel, n_picks):
    """The data_search row of an image: counts, threshold, the defocus, the phase plate (_common.phase_labels), the
    pixel size and the run time."""
    return {"rlnMicrographName": micrograph_name, "tmPickCount": n_picks, "tmZscoreThreshold": result["threshold"],
            "tmScoredPositions": result["scored"], "tmTemplateCount": result["templates"], "tmDefocus": -float(ctf.C1),
            **C.phase_labels(ctf), "tmPixelSize": pixel, "tmSearchSeconds": result["seconds"]}


def write_maps(out, stem, result, pixel):
    """<stem>_snr.mrc and <stem>_z.mrc."""
    import mrcfile
    for kind in ("snr", "z"):
        with mrcfile.new(os.path.join(out, f"{stem}_{kind}.mrc"), overwrite=True) as mrc, warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Data array contains NaN values")       # unscored positions, documented
            mrc.set_data(result[kind])
            mrc.voxel_size = pixel


def summary(stem, result, n_picks):
    return (f"{stem}: {result['templates']} templates in {result['seconds']:.1f} s; "
            f"z threshold {result['threshold']:.2f}; {n_picks} picks")


def collect(out, stems, optics, extra=()):
    """picks.star (optics and all picks) and search.star from the <stem>_search.star files in out. Returns (images,
    picks, {block: [tables]} of the blocks named in extra, the optics table written)."""
    import pandas as pd
    from tm2d_utils import read_starfile, write_star
    parts, mics, more = [], [], {block: [] for block in extra}
    for stem in stems:
        path = os.path.join(out, f"{stem}_search.star")
        if not os.path.exists(path):
            continue
        star = read_starfile(path, always_dict=True)
        mics.append(star["search"])
        for block, tables in [("particles", parts), *more.items()]:
            table = star.get(block)
            if table is not None and len(table):
                tables.append(table)
    if not mics:
        return 0, 0, more, optics
    optics_out = optics.copy()
    for column in ("rlnMicrographPixelSize", "rlnImagePixelSize"):          # a RELION micrographs STAR has the first
        if column not in optics_out:
            optics_out[column] = [mics[0]["tmPixelSize"]] * len(optics_out)
    picks = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["rlnMicrographName"])
    write_star(os.path.join(out, "picks.star"), optics=optics_out, particles=picks)
    write_star(os.path.join(out, "search.star"), blocks={"micrographs": pd.DataFrame(mics)})
    return len(mics), len(picks), more, optics_out


def run_all(args, module, stems, collect_outputs):
    """Run `module` on images --first ... --first + --count - 1, one process each (_common.run_workers), then
    collect_outputs() -> (images, picks); exit 1 if an image failed."""
    last = len(stems) if args.count is None else min(len(stems), args.first + args.count)
    settings = os.path.join(args.out, "settings.json")
    C.write_settings(settings, args)
    failed = C.run_workers(module, settings, stems, range(args.first, last),
                           lambda k: os.path.join(args.out, f"{stems[k]}_search.star"), args.timeout)
    n_mics, n_picks = collect_outputs()
    print(f"{n_mics} micrographs, {n_picks} picks: {os.path.join(args.out, 'picks.star')}"
          + (f"; FAILED: {failed}" if failed else ""), flush=True)
    if failed:
        sys.exit(1)


def image_paths(args):
    paths = []
    for pat in args.images:
        paths += glob.glob(pat) or [pat]
    return sorted(set(paths))


def optics_table(args, pixel=None):
    """The optics of the options, as a RELION data_optics table (one group)."""
    import pandas as pd
    row = {"rlnOpticsGroupName": "opticsGroup1", "rlnOpticsGroup": 1, "rlnVoltage": args.voltage,
           "rlnSphericalAberration": args.cs, "rlnAmplitudeContrast": args.amp_contrast}
    if pixel:
        row["rlnMicrographPixelSize"] = pixel
    return pd.DataFrame([row])


def search_file(args, index, log=print):
    """Search image `index` of the inputs and write its outputs."""
    import vkdispatch as vd
    from tm2d_utils import write_star
    path = image_paths(args)[index]
    stem = C.stem_of(path)
    image, header_pixel = C.read_micrograph(path)
    pixel = args.pixel or header_pixel
    if not pixel:
        raise ValueError(f"{path}: no pixel size in the MRC header; give --pixel")
    vd.make_context(multi_queue=True, device_ids=[int(d) for d in args.devices.split(",")])
    template, diameter = atomic_template(args, pixel)
    ctf, mic = C.micrograph_ctf(args, dict(optics_table(args).iloc[0]), {"rlnMicrographName": path}, B=args.B)
    orientations, _ = read_orientations(args)
    planes = C.grid(args.planes)
    result = search_image(image, pixel, ctf, template, orientations, planes, diameter, args.false_picks,
                          args.separation)
    write_maps(args.out, stem, result, pixel)
    picks, _ = picks_of(result, orientations, planes, path, mic)
    write_star(os.path.join(args.out, f"{stem}_search.star"), particles=picks,
               blocks={"search": search_info(result, path, ctf, pixel, len(picks))})
    log(summary(stem, result, len(picks)))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tm2d_utils.scripts.search", description=__doc__.split("\n\n")[0],
                                 formatter_class=C.formatter(), epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("images", nargs="*", help="MRC files (wildcards allowed)")
    ap.add_argument("--pixel", type=float, help="pixel size [A] (default: from the MRC headers)")
    ap.add_argument("--voltage", type=float, default=300.0, help="acceleration voltage [kV]")
    ap.add_argument("--cs", type=float, required=True, help="spherical aberration [mm]")
    ap.add_argument("--amp-contrast", type=float, required=True, help="amplitude contrast (RELION's Q0)")
    add_search_args(ap)
    args = C.parse_args(ap, argv)
    if not args.images:
        ap.error("give at least one MRC file")
    if args.defocus is None:
        ap.error("--defocus is required")
    os.makedirs(args.out, exist_ok=True)
    if args.index is not None:
        search_file(args, args.index)
        return

    stems = [C.stem_of(p) for p in image_paths(args)]
    if len(set(stems)) < len(stems):
        ap.error("two images have the same file name (their outputs would collide)")
    run_all(args, "tm2d_utils.scripts.search", stems,
            lambda: collect(args.out, stems, optics_table(args, args.pixel))[:2])


if __name__ == "__main__":
    main()
