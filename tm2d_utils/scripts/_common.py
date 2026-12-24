"""Helpers shared by the command-line programs of tm2d_utils.scripts (not part of the tm2d_utils API).

Settings: every program takes --settings <file.json> (the "arguments" of a settings file a run wrote; options given
on the command line override them) and writes the resolved arguments, with tm2d_utils.provenance(), as JSON beside its
output (write_settings).
"""
import argparse
import os

import numpy as np


def grid(spec):
    """'a', 'a:b:step' or 'a,b,c,...' -> array."""
    s = str(spec)
    if "," in s:
        return np.array([float(v) for v in s.split(",")])
    parts = [float(v) for v in s.split(":")]
    if len(parts) == 1:
        return np.array(parts)
    a, b, st = parts
    return np.round(np.arange(a, b + st / 2, st), 10)


def stem_of(name):
    return os.path.splitext(os.path.basename(str(name)))[0]


#%% ARGUMENTS AND SETTINGS

def add_settings_arg(ap):
    ap.add_argument("--settings", help="JSON settings file of an earlier run (its \"arguments\"); options given here "
                    "override it")


def parse_args(ap, argv=None):
    """ap.parse_args, with defaults taken from --settings (a JSON file with an "arguments" dict) when given."""
    from tm2d_utils import load_json
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--settings")
    first, _ = pre.parse_known_args(argv)
    if first.settings:
        saved = load_json(first.settings)
        saved = saved.get("arguments", saved)
        dests = {act.dest: act for act in ap._actions}
        defaults = {k: v for k, v in saved.items() if k in dests and k not in ("settings", "help")}
        for k in defaults:
            dests[k].required = False
        ap.set_defaults(**defaults)
    return ap.parse_args(argv)


def write_settings(path, args, **extra):
    """The resolved arguments, tm2d_utils.provenance() and any extra items, as JSON."""
    from tm2d_utils import provenance, save_json
    save_json(path, {"arguments": vars(args), "provenance": provenance(), **extra})


def add_micrograph_args(ap):
    ap.add_argument("--micrographs", required=True, help="RELION micrographs STAR file with the CTF (e.g. CtfFind's)")
    ap.add_argument("--ctf", help="STAR file to take the CTF from (rlnDefocusU/V/Angle, rlnPhaseShift, rlnCtf...) by "
                    "rlnMicrographName, when --micrographs has none (e.g. a Select job's list)")
    ap.add_argument("--project", default=".", help="directory the micrograph names are relative to")
    ap.add_argument("--pixel", type=float, help="pixel size [A] (default: rlnMicrographPixelSize, else the MRC header)")


def add_ctf_args(ap):
    ap.add_argument("--phase-plate", choices=["laser", "dc", "none"], default="laser",
                    help="where rlnPhaseShift goes (tm2d_utils.relion.ctf_from_relion)")
    ap.add_argument("--defocus", type=float, help="defocus [A], underfocus positive, for every micrograph; it also "
                    "sets the astigmatism to zero (rlnDefocusU = V, angle 0)")
    ap.add_argument("--peak-phase", type=float, help="peak phase [deg] of the phase plate --phase-plate names, for "
                    "every micrograph: the LPP's phase at lpp_long_offset 0, or the phase of a dc phase plate "
                    "(default: the STAR file's rlnPhaseShift)")
    ap.add_argument("--lpp-angle", type=float, help="tm2d's lpp_angle [deg] (default tm2d's; see "
                    "tm2d_utils.scripts.lpp_angle)")
    ap.add_argument("--no-envelopes", action="store_true", help="no coherence envelopes (Cc = 0, beam_semiangle = 0)")


def add_model_args(ap):
    ap.add_argument("--model", required=True, help="atomic model (.pdb, .cif), e.g. the deposited file: first model, "
                    "one location per atom site, no hydrogens, no waters (tm2d_utils.load_atoms_from_pdb)")
    ap.add_argument("--keep-waters", action="store_true", help="keep the model's waters")


def run_workers(module, settings, labels, indices, done, timeout):
    """Run `python -m <module> --settings <settings> --index k` for each k of indices, one process each (tm2d plans
    built one after another in one process leak GPU memory), with a time limit [s] and one retry; skip k when the
    file done(k) exists. Returns the indices that failed."""
    import subprocess
    import sys
    failed = []
    for k in indices:
        if os.path.exists(done(k)):
            print(f"[{k}] {labels[k]}: exists", flush=True)
            continue
        cmd = [sys.executable, "-m", module, "--settings", settings, "--index", str(k)]
        for attempt in (1, 2):
            try:
                ok = subprocess.run(cmd, timeout=timeout).returncode == 0
            except subprocess.TimeoutExpired:
                ok = False
                print(f"[{k}] {labels[k]}: no result after {timeout:g} s", flush=True)
            if ok:
                break
            print(f"[{k}] {labels[k]}: attempt {attempt} failed", flush=True)
        if not ok:
            failed.append(k)
    return failed


#%% MICROGRAPHS AND THEIR CTF

def read_micrographs(path, ctf=None):
    """(optics DataFrame, micrographs DataFrame) of a RELION micrographs STAR file; with ctf (a STAR file), its CTF
    columns replace or add to those of the micrographs, matched by rlnMicrographName."""
    from tm2d_utils import read_starfile
    star = read_starfile(path, always_dict=True)
    if "optics" not in star or "micrographs" not in star:
        raise ValueError(f"{path}: expected data_optics and data_micrographs blocks")
    optics, mics = star["optics"], star["micrographs"].copy()
    if ctf:
        c = read_starfile(ctf, always_dict=True)
        c = c["micrographs"] if "micrographs" in c else next(v for v in c.values() if hasattr(v, "columns"))
        cols = [k for k in c.columns if k.startswith(("rlnDefocus", "rlnPhaseShift", "rlnCtf"))]
        c = c.set_index("rlnMicrographName")[cols]
        missing = sorted(set(mics["rlnMicrographName"]) - set(c.index))
        if missing:
            raise ValueError(f"{ctf}: no CTF for {len(missing)} micrograph(s), e.g. {missing[0]}")
        for k in cols:
            mics[k] = c.loc[mics["rlnMicrographName"], k].to_numpy()
    return optics, mics


def optics_of(optics, micrograph):
    """The optics row (a dict) of a micrograph row."""
    if "rlnOpticsGroup" in micrograph and "rlnOpticsGroup" in optics:
        return dict(optics.set_index("rlnOpticsGroup", drop=False).loc[micrograph["rlnOpticsGroup"]])
    return dict(optics.iloc[0])


def read_micrograph(path):
    """(data[row, col] float64, pixel size [A] from the header or None). A 3D file must hold a single frame."""
    import mrcfile
    with mrcfile.open(path, permissive=True) as f:
        data = np.asarray(f.data, np.float64)
        pixel = float(f.voxel_size.x) if f.voxel_size.x > 0 else None
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2:
        raise ValueError(f"{path}: expected a 2D image, got shape {data.shape}")
    return data, pixel


def pixel_of(args, optics_row, header_pixel):
    return args.pixel or float(optics_row.get("rlnMicrographPixelSize", 0) or 0) or header_pixel


def micrograph_ctf(args, optics_row, micrograph, B=0.0):
    """(tm2d.CTFParams, the micrograph's RELION labels as used): the micrograph's CTF from its STAR row
    (tm2d_utils.relion.ctf_from_relion; rlnCtfBfactor ignored), with --defocus and --peak-phase replacing the STAR
    values, --lpp-angle, --no-envelopes, and the B factor B. In the labels returned, rlnPhaseShift is the phase of the
    unscattered beam of that CTF (phase_labels; RELION's meaning), not the --phase-plate value read from the STAR file;
    a caller that changes the CTF's phase plate afterwards (lpp_long_offset) sets it again."""
    import tm2d
    from tm2d_utils import relion
    mic = dict(micrograph)
    if args.defocus is not None:
        mic.update(rlnDefocusU=float(args.defocus), rlnDefocusV=float(args.defocus), rlnDefocusAngle=0.0)
    if args.peak_phase is not None:
        mic["rlnPhaseShift"] = float(args.peak_phase)
    if "rlnDefocusU" not in mic:
        raise ValueError(f"{micrograph.get('rlnMicrographName')}: no defocus in the STAR file; give --ctf or --defocus")
    base = tm2d.CTFParams(Cc=0.0, beam_semiangle=0.0) if args.no_envelopes else tm2d.CTFParams()
    if args.lpp_angle is not None:
        base.lpp_angle = float(args.lpp_angle)
    phase_plate = None if args.phase_plate == "none" else args.phase_plate
    ctf = relion.ctf_from_relion(optics_row, mic, phase_plate=phase_plate, base=base, bfactor=False, B=float(B))
    mic["rlnPhaseShift"] = phase_labels(ctf)["tmPhaseShift"]
    return ctf, mic


def phase_labels(ctf, lpp=None):
    """The phase plate of a tm2d.CTFParams as the scripts write it: tmPhaseShift, the phase of the unscattered beam
    [deg] (dc_phase_shift plus the LPP's eta(0), as tm2d's CTF adds them; RELION's meaning of rlnPhaseShift),
    tmLppPeak, the LPP's peak phase lpp_phase_shift [deg] (the phase at lpp_long_offset 0), and tmLppOffset,
    lpp_long_offset [fringes]. tmPhaseShift is even in the offset; only tmLppOffset carries its sign. The two LPP
    labels are left out without an LPP: when lpp is False, or, with lpp None, when lpp_phase_shift is 0."""
    from tm2d_utils import dc_phase_from_offset
    peak, offset = float(ctf.lpp_phase_shift), float(ctf.lpp_long_offset)
    lpp_phase = dc_phase_from_offset(offset, peak, lpp_wlen=float(ctf.lpp_wlen), NA=float(ctf.NA)) if peak else 0.0
    labels = {"tmPhaseShift": float(ctf.dc_phase_shift) + lpp_phase}
    if lpp or (lpp is None and peak != 0):
        labels.update(tmLppPeak=peak, tmLppOffset=offset)
    return labels


def load_model(args, log=print):
    """(coords, elements, bfactors) of --model, hydrogens removed, waters removed unless --keep-waters."""
    from tm2d_utils import load_atoms_from_pdb
    coords, elements, bfactors = load_atoms_from_pdb(args.model, remove_h=True, remove_waters=not args.keep_waters)
    log(f"{args.model}: {len(coords)} atoms (hydrogens removed, waters {'kept' if args.keep_waters else 'removed'})")
    return coords.astype(np.float32), elements, bfactors.astype(np.float32)


def formatter():
    return argparse.RawDescriptionHelpFormatter


#%% PARTICLES OF KNOWN POSE, RESCORED OVER CTF SETTINGS

def micrograph_entries(args, particles_star, max_micrographs=None):
    """One dict per micrograph of --micrographs that has particles in particles_star (in the STAR file's order, at most
    max_micrographs): name, path, optics (dict), micrograph (row), particles (DataFrame)."""
    from tm2d_utils import read_starfile
    optics, mics = read_micrographs(args.micrographs, getattr(args, "ctf", None))
    star = read_starfile(particles_star, always_dict=True)
    P = star["particles"] if "particles" in star else next(v for v in star.values() if hasattr(v, "columns"))
    groups = P.groupby("rlnMicrographName")
    out = []
    for _, m in mics.iterrows():
        name = m["rlnMicrographName"]
        if name not in groups.groups:
            continue
        out.append(dict(name=name, path=os.path.join(args.project, name), optics=optics_of(optics, m), micrograph=m,
                        particles=groups.get_group(name).reset_index(drop=True)))
        if max_micrographs and len(out) == max_micrographs:
            break
    if not out:
        raise ValueError(f"no micrograph of {args.micrographs} has particles in {particles_star}")
    return out


class ParticleScorer:
    """Scores of particles of known position and orientation under several CTF settings and template pixel scales,
    each the best within +-radius px of the particle: exactly the image-side search's SNR at that position, template
    and CTF (the micrograph is whitened and filtered once per setting, tm2d.prefilter, and cut into crops).

        scorer = ParticleScorer(template, scales, radius=8, chunk=48)
        snr, used = scorer.score(data, pixel, weights, ctf_settings, positions, rotations)

    ctf_settings: list of tm2d.CTFParams with every field fixed. They are scored in chunks of `chunk`; the filtered
    micrographs of one chunk are held in memory (4 bytes per pixel and setting: 64 MB each at 4096^2), and settings of
    a chunk that differ only in C1 are filtered in one call.
    snr (P_used, len(ctf_settings), len(scales))
    used: the indices of the particles whose crop lies inside the micrograph. One ParticleScorer per process (tm2d
    plans leak GPU memory when rebuilt)."""

    def __init__(self, template, scales=(1.0,), radius=8, chunk=48):
        import tm2d
        self.template = template
        self.scales = np.asarray(scales, float)
        self.radius = int(radius)
        self.box = int(template.get_shape()[0])
        self.crop = tm2d.next_fft_size(self.box + 2 * self.radius)
        self.chunk = int(chunk)
        self.plan = None

    def _setup(self, ctf, n_slots):
        import tm2d
        self.slots = n_slots
        self.comparator = tm2d.ComparatorCrossCorrelation((n_slots, self.crop, self.crop), self.template.get_shape(),
                                                          prefiltered=True)
        self.results = tm2d.ResultsParam(n_slots, len(self.scales), output_radius=self.radius)
        self.plan = tm2d.Plan(self.template, self.comparator, self.results, ctf_params=ctf, template_batch_size=1,
                              ctf_side="template")

    def filtered(self, data, pixel, weights, ctf_settings):
        """(g (S, H, W) float32, lag-grid norm weights (S, ...)) of the settings, grouped by everything but C1."""
        import dataclasses
        from tm2d.prefilter import prefilter_micrograph
        groups = {}
        for i, c in enumerate(ctf_settings):
            key = tuple((f.name, getattr(c, f.name)) for f in dataclasses.fields(c) if f.name != "C1")
            groups.setdefault(key, []).append(i)
        g = np.empty((len(ctf_settings), *data.shape), np.float32)
        nw = [None] * len(ctf_settings)
        for idx in groups.values():
            gi, nwi = prefilter_micrograph(data, weights, ctf_settings[idx[0]], [ctf_settings[i].C1 for i in idx], pixel)
            for j, i in enumerate(idx):
                g[i], nw[i] = gi[j], nwi[j]
        return g, nw

    def score(self, data, pixel, weights, ctf_settings, positions, rotations):
        import vkdispatch as vd
        import tm2d
        from tm2d.prefilter import crop
        S = len(ctf_settings)
        if self.plan is None:                                           # chunks of equal size, at most `chunk`
            self._setup(ctf_settings[0], -(-S // -(-S // self.chunk)))
        used = [k for k, (y, x) in enumerate(positions)
                if self._inside(int(round(y)), int(round(x)), data.shape)]
        snr = np.full((len(used), S, len(self.scales)), np.nan, np.float32)
        ctf0 = tm2d.make_ctf_set(ctf_settings[0])
        for j0 in range(0, S, self.slots):                             # one chunk of settings in memory at a time
            js = list(range(j0, min(j0 + self.slots, S)))
            g, nw = self.filtered(data, pixel, weights, [ctf_settings[j] for j in js])
            slot = list(range(len(js))) + [len(js) - 1] * (self.slots - len(js))   # unused slots repeat the last
            A_c = np.stack([self.comparator.norm_lag_weights(nw[i], data.shape)[0] for i in slot])  # one per slot
            for u, k in enumerate(used):
                y, x = (int(round(v)) for v in positions[k])
                crops = crop(g, (y, x), self.crop)[0][slot]     # crop first: g[slot] would copy every micrograph
                params = tm2d.make_param_set(ctf0, rotations=np.asarray(rotations[k], np.float64)[None],
                                             pixel_sizes=(pixel * self.scales).astype(np.float32))
                self.results.reset()
                self.plan.set_data(np.ascontiguousarray(crops), A_c)
                self.plan.run(params)
                vd.queue_wait_idle()
                self.results.compile_results(1)
                snr[u, js] = np.asarray(self.results.get_mip(params)).reshape(self.slots, len(self.scales))[:len(js)]
        return snr, used

    def _inside(self, y, x, shape):
        h = self.crop // 2
        return h <= y <= shape[0] - (self.crop - h) and h <= x <= shape[1] - (self.crop - h)


def peak(x, y):
    """(x, y, at_edge) of the maximum of y(x): a parabola through the largest value and up to two neighbors on each
    side; at_edge when the largest value is the first or last point."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    i = int(np.nanargmax(y))
    edge = len(x) > 1 and i in (0, len(x) - 1)
    lo, hi = max(0, i - 2), min(len(x), i + 3)
    if hi - lo < 3:
        return float(x[i]), float(y[i]), edge
    c = np.polyfit(x[lo:hi] - x[i], y[lo:hi], 2)
    if c[0] >= 0:
        return float(x[i]), float(y[i]), edge
    t = float(np.clip(-c[1] / (2 * c[0]), x[lo] - x[i], x[hi - 1] - x[i]))
    return float(x[i] + t), float(np.polyval(c, t)), edge


def ctf_copy(ctf, **fields):
    """A copy of a tm2d.CTFParams with some fields changed."""
    import dataclasses
    import tm2d
    out = tm2d.CTFParams.from_arg_list(*[getattr(ctf, f.name) for f in dataclasses.fields(ctf)])
    for k, v in fields.items():
        setattr(out, k, v)
    return out
