"""Search the micrographs of a RELION STAR file with an atomic model (2DTM): SNR and z maps, and the picks as a RELION
particles STAR file.

    python -m tm2d_utils.scripts.search_relion --micrographs <micrographs STAR> --model <atoms .pdb/.cif> --out <dir>
        [--symmetry O --angular-step 2.5 --psi-step 1.5] [--planes=-50:50:25] [--B 45] [--devices 0,1,2,3]

For each micrograph of the STAR file, with its own CTF and pixel size: the search of tm2d_utils.scripts.search
(search_image: the image-side search with tm2d.TemplateAtomic of the model over the orientation grid and the defocus
planes; the SNR and z maps; the picks). See that module for --orientations, --planes, the picks and their options;
what differs here:

  CTF            the micrograph's, from the STAR file as tm2d_utils.relion.ctf_from_relion reads it (rlnPhaseShift goes
                 to --phase-plate), with tm2d's default envelopes (--no-envelopes: none) and the B factor --B
                 (see tm2d_utils.scripts.calibrate_pixel_b); --defocus and --peak-phase replace the STAR values for
                 every micrograph (for in-focus data, where CTFFIND's values are not reliable); --ctf <STAR> takes the
                 CTF from another STAR file by micrograph name (when --micrographs is, say, a Select job's list).
  LPP offset     tm2d's lpp_long_offset [fringes]: --lpp-offset for every micrograph (default 0, the unscattered beam on
                 the standing wave's antinode), or --lpp-offset-from-phase: for each micrograph the offset at which the
                 LPP of peak phase --peak-phase puts the STAR file's rlnPhaseShift (e.g. CTFFIND's) on the
                 unscattered beam (tm2d_utils.offset_from_dc_phase; 0 where that phase is at or above the peak). Both
                 signs give that phase and differ in the standing wave's odd part: --lpp-offset-from-phase takes the
                 positive one, --lpp-offset-from-phase negative the other. It needs --peak-phase and --phase-plate
                 laser.
                 data_search records the phase plate as tmPhaseShift (the phase of the unscattered beam), tmLppPeak
                 and tmLppOffset (_common.phase_labels); the picks' rlnPhaseShift is that tmPhaseShift.
  planes         relative to each micrograph's defocus; RELION astigmatism is used as a fixed parameter.
  pixel size     --pixel, else the optics' rlnMicrographPixelSize, else the MRC header.

  reference      with --reference <particles STAR> (say, RELION's refinement), each pick is matched to the nearest
                 reference particle of its micrograph (by file stem) within --match-distance (10 A;
                 tm2d_utils.detection.match_particles), with positions from rlnCoordinateX/Y and rlnOriginX/YAngst;
                 the orientation difference is the geodesic angle modulo --symmetry (tm2d_utils.euler_geodesic_error;
                 give --symmetry also with --orientations). A reference particle counts as missed only inside the
                 scored area.

Each micrograph runs in its own process (tm2d plans built one after another in one process leak GPU memory), with a
time limit and one retry; a micrograph whose <stem>_search.star exists is skipped, so a run can be stopped and
restarted. Outputs in --out:

  settings.json                  the arguments and tm2d_utils.provenance() (--settings settings.json repeats a run)
  <stem>_snr.mrc, <stem>_z.mrc   the maps (float32, the micrograph's pixel size; positions where the template does
                                 not fit inside the micrograph are not scored and hold NaN)
  <stem>_search.star             data_search (threshold, counts, tmDefocus, tmPhaseShift, tmLppPeak, tmLppOffset,
                                 pixel size, run time) and data_particles (the picks)
  picks.star                     all picks: data_optics and data_particles in RELION's form (rlnCoordinateX/Y [px],
                                 rlnAngleRot/Tilt/Psi, rlnDefocusU/V/Angle of the best plane, rlnPhaseShift = the
                                 micrograph's tmPhaseShift), with tmSnr and tmZscore; it can be given to
                                 calibrate_pixel_b or imported into RELION. Values that are the same for the whole
                                 micrograph (phase plate, pixel size, ...) are in search.star only.
  search.star                    data_micrographs: the data_search rows (picks, threshold, phase plate, ...; with
                                 --reference also tmReferenceCount, tmReferenceInside, tmReferenceFound,
                                 tmMatchedPickCount)
  with --reference:              picks gain tmMatch (row of the reference file, -1 for none), tmMatchDistance [A] (to
                                 the nearest reference particle), tmMatchAngle [deg] (NaN when not matched);
  reference.star                 the reference particles of the searched micrographs with tmReferenceIndex, tmInside,
                                 tmFound, tmPick (row of the micrograph's picks, -1 for none), and tmZscoreNear,
                                 tmSnrNear: the largest z within --match-distance and the SNR there
  reference_tm2d.star            the reference particles as targets with tm2d's poses: each one whose window of
                                 +-snap px is scored entirely, moved to the SNR maximum in that window, with the
                                 orientation and defocus plane of the best template there, in RELION's form with
                                 tmReferenceIndex, tmSnr, tmZscore; rescore --particles takes it
"""
import argparse
import os

import numpy as np

from tm2d_utils.scripts import _common as C
from tm2d_utils.scripts import search as S


def search_one(args, index, log=print):
    """Search micrograph `index` of the STAR file and write its outputs."""
    import vkdispatch as vd
    from tm2d_utils import write_star

    optics, mics = C.read_micrographs(args.micrographs, args.ctf)
    mic_star = mics.iloc[index]
    optics_row = C.optics_of(optics, mic_star)
    micrograph_name = mic_star["rlnMicrographName"]
    stem = C.stem_of(micrograph_name)
    micrograph, header_pixel = C.read_micrograph(os.path.join(args.project, micrograph_name))
    pixel = C.pixel_of(args, optics_row, header_pixel)

    vd.make_context(multi_queue=True, device_ids=[int(d) for d in args.devices.split(",")])
    template, diameter = S.atomic_template(args, pixel)
    ctf, mic = C.micrograph_ctf(args, optics_row, mic_star, B=args.B)
    ctf.lpp_long_offset = lpp_offset(args, mic_star, ctf)
    mic["rlnPhaseShift"] = C.phase_labels(ctf)["tmPhaseShift"]     # the picks' rlnPhaseShift, with the offset
    orientations, _ = S.read_orientations(args)
    planes = C.grid(args.planes)
    result = S.search_image(micrograph, pixel, ctf, template, orientations, planes, diameter, args.false_picks,
                            args.separation)

    S.write_maps(args.out, stem, result, pixel)
    optics_group = int(mic_star.get("rlnOpticsGroup", 1))
    picks, rotations = S.picks_of(result, orientations, planes, micrograph_name, mic, optics_group)
    info = S.search_info(result, micrograph_name, ctf, pixel, len(picks))
    blocks = {"search": info}
    msg = S.summary(stem, result, len(picks))
    if args.reference:
        ref, rpos = match_reference(args, micrograph_name, pixel, result["positions"], rotations, picks,
                                    result["snr"], result["z"], info)
        blocks["reference"] = ref
        blocks["reference_tm2d"] = tm2d_targets(args, ref, rpos, result, orientations, planes, micrograph_name, mic,
                                                optics_group)
        msg += (f"; reference: {info['tmReferenceFound']} of {info['tmReferenceInside']} in the scored area found, "
                f"{info['tmMatchedPickCount']} picks matched")
    write_star(os.path.join(args.out, f"{stem}_search.star"), particles=picks, blocks=blocks)
    log(msg)


def lpp_offset(args, micrograph, ctf):
    """The micrograph's lpp_long_offset [fringes]: --lpp-offset, or with --lpp-offset-from-phase [positive|negative]
    the offset of that sign at which the LPP of peak phase ctf.lpp_phase_shift (--peak-phase) gives the unscattered beam
    the STAR file's rlnPhaseShift (tm2d_utils.offset_from_dc_phase, with the CTF's lpp_wlen and NA)."""
    if not args.lpp_offset_from_phase:
        return float(args.lpp_offset)
    from tm2d_utils import offset_from_dc_phase
    if "rlnPhaseShift" not in micrograph:
        raise ValueError(f"{micrograph.get('rlnMicrographName')}: --lpp-offset-from-phase needs rlnPhaseShift in the "
                         "STAR file (or --ctf)")
    offset = offset_from_dc_phase(float(micrograph["rlnPhaseShift"]), peak_phase=float(ctf.lpp_phase_shift),
                             lpp_wlen=float(ctf.lpp_wlen), NA=float(ctf.NA))
    return -offset if args.lpp_offset_from_phase == "negative" else offset


def reference_particles(path, micrograph_name):
    """The particles of a reference STAR file on micrograph `micrograph_name` (matched by file stem), with their row
    numbers in the file (tmReferenceIndex)."""
    from tm2d_utils import read_starfile
    star = read_starfile(path, always_dict=True)
    table = star["particles"] if "particles" in star else next(v for v in star.values() if hasattr(v, "columns"))
    table = table.reset_index(drop=True)
    table.insert(0, "tmReferenceIndex", np.arange(len(table)))
    stems = table["rlnMicrographName"].map(C.stem_of)
    return table[stems == C.stem_of(micrograph_name)].reset_index(drop=True)


def match_reference(args, micrograph_name, pixel, positions, rotations, picks, snr, z, info):
    """Match the picks to the reference particles of this micrograph (tm2d_utils.detection.match_particles, within
    --match-distance): adds tmMatch, tmMatchDistance, tmMatchAngle to picks and counts to info; returns the
    reference particles with tmInside, tmFound, tmPick, and the largest z (with the SNR at that position) within
    --match-distance of each."""
    from tm2d_utils import detection, euler_geodesic_error, particles_from_star
    ref = reference_particles(args.reference, micrograph_name)
    rpos, rrot = particles_from_star(ref, pixel)
    radius = args.match_distance / pixel
    match, dist, found = detection.match_particles(positions, rpos, radius)
    ok = match >= 0
    angle = np.full(len(positions), np.nan)
    if ok.any():
        angle[ok] = np.atleast_1d(euler_geodesic_error(rotations[ok], rrot[match[ok]], symmetry=args.symmetry))
    picks["tmMatch"] = np.where(ok, ref["tmReferenceIndex"].to_numpy()[np.maximum(match, 0)] if len(ref) else -1, -1)
    picks["tmMatchDistance"] = dist * pixel
    picks["tmMatchAngle"] = angle
    H, W = z.shape
    radius_int = int(np.ceil(radius))
    inside, zmax, snr_at = [], [], []
    for y, x in rpos:
        iy, ix = int(round(y)), int(round(x))
        inside.append(0 <= iy < H and 0 <= ix < W and bool(np.isfinite(z[iy, ix])))
        y0, y1 = max(0, iy - radius_int), min(H, iy + radius_int + 1)
        x0, x1 = max(0, ix - radius_int), min(W, ix + radius_int + 1)
        yy, xx = np.mgrid[y0:max(y0, y1), x0:max(x0, x1)]     # empty when the particle lies beyond the edge
        near = (np.hypot(yy - y, xx - x) <= radius) & np.isfinite(z[yy, xx]) if yy.size else np.zeros(0, bool)
        if near.any():
            k = int(np.argmax(np.where(near, z[yy, xx], -np.inf)))
            zmax.append(float(z.flat[yy.flat[k] * W + xx.flat[k]]))
            snr_at.append(float(snr.flat[yy.flat[k] * W + xx.flat[k]]))
        else:
            zmax.append(np.nan)
            snr_at.append(np.nan)
    inside = np.array(inside, bool)
    ref["tmInside"] = inside.astype(int)
    ref["tmFound"] = (found >= 0).astype(int)
    ref["tmPick"] = found
    ref["tmZscoreNear"], ref["tmSnrNear"] = zmax, snr_at
    info.update(tmReferenceCount=len(ref), tmReferenceInside=int(inside.sum()),
                tmReferenceFound=int(((found >= 0) & inside).sum()), tmMatchedPickCount=int(ok.sum()))
    return ref, rpos


def tm2d_targets(args, ref, rpos, result, orientations, planes, micrograph_name, mic, optics_group):
    """The reference particles as targets with tm2d's poses: each reference particle whose (2 --snap + 1)^2 window
    around its rounded position is scored entirely, moved to the SNR maximum in that window, with the orientation
    and defocus plane of the best template there. A particles table in RELION's form (rlnCoordinateX/Y, zero origins,
    rlnAngleRot/Tilt/Psi, rlnDefocusU/V of the plane) with tmReferenceIndex, tmSnr, tmZscore."""
    snr, z = result["snr"], result["z"]
    H, W = snr.shape
    k = int(args.snap)
    positions, keep = [], []
    for i, (y, x) in enumerate(rpos):
        iy, ix = int(round(y)), int(round(x))
        if not (k <= iy < H - k and k <= ix < W - k):
            continue
        w = snr[iy - k:iy + k + 1, ix - k:ix + k + 1]
        if not np.all(np.isfinite(w)):
            continue
        dy, dx = np.unravel_index(int(np.argmax(w)), w.shape)
        positions.append((iy - k + int(dy), ix - k + int(dx)))
        keep.append(i)
    positions = np.array(positions, int).reshape(-1, 2)
    rotations, pick_planes = S.best_pose(result, positions, orientations, planes)
    return S.particles_at(positions, rotations, pick_planes, micrograph_name, mic, optics_group,
                          tmReferenceIndex=ref["tmReferenceIndex"].to_numpy()[keep] if len(keep) else [],
                          tmSnr=snr[positions[:, 0], positions[:, 1]].astype(float),
                          tmZscore=z[positions[:, 0], positions[:, 1]].astype(float))


def collect(args, stems):
    """picks.star and search.star (search.collect), and reference.star and reference_tm2d.star with --reference."""
    import pandas as pd
    from tm2d_utils import read_starfile, write_star
    optics, _ = C.read_micrographs(args.micrographs, args.ctf)
    n_mics, n_picks, more, optics_out = S.collect(args.out, stems, optics, extra=("reference", "reference_tm2d"))
    if more["reference"]:
        ref_optics = read_starfile(args.reference, always_dict=True).get("optics")
        write_star(os.path.join(args.out, "reference.star"), optics=ref_optics,
                   particles=pd.concat(more["reference"], ignore_index=True))
    if more["reference_tm2d"]:
        write_star(os.path.join(args.out, "reference_tm2d.star"), optics=optics_out,
                   particles=pd.concat(more["reference_tm2d"], ignore_index=True))
    return n_mics, n_picks


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tm2d_utils.scripts.search_relion",
                                 description=__doc__.split("\n\n")[0], formatter_class=C.formatter(),
                                 epilog=__doc__.split("\n\n", 1)[1])
    C.add_micrograph_args(ap)
    S.add_search_args(ap)
    ap.add_argument("--reference", help="particles STAR file (e.g. a RELION refinement) to match the picks to")
    ap.add_argument("--match-distance", type=float, default=10.0, help="a pick matches a reference particle within "
                    "this distance [A]")
    ap.add_argument("--lpp-offset", type=float, default=0.0, help="tm2d's lpp_long_offset [fringes] for every "
                    "micrograph")
    ap.add_argument("--lpp-offset-from-phase", nargs="?", const="positive", choices=["positive", "negative"],
                    help="each micrograph's lpp_long_offset from its rlnPhaseShift and the peak phase --peak-phase "
                    "(tm2d_utils.offset_from_dc_phase), with this sign (default positive)")
    ap.add_argument("--snap", type=int, default=3, help="reference_tm2d.star: each reference particle moved to the SNR "
                    "maximum within +-snap px [px]")
    args = C.parse_args(ap, argv)
    if args.lpp_offset_from_phase:
        if args.peak_phase is None or args.phase_plate != "laser":
            ap.error("--lpp-offset-from-phase needs --peak-phase and --phase-plate laser")
        if args.lpp_offset != 0:
            ap.error("give --lpp-offset or --lpp-offset-from-phase, not both")
    os.makedirs(args.out, exist_ok=True)
    if args.index is not None:
        search_one(args, args.index)
        return

    _, mics = C.read_micrographs(args.micrographs, args.ctf)
    stems = [C.stem_of(n) for n in mics["rlnMicrographName"]]
    S.run_all(args, "tm2d_utils.scripts.search_relion", stems, lambda: collect(args, stems))


if __name__ == "__main__":
    main()
