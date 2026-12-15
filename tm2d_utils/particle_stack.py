import os

import numpy as np
import pandas as pd

from . import whitener
from .relion import position_from_relion


def extract_particle(mic, rln_coord, box_len):
    """The (box_len, box_len) box of mic centered on rln_coord = (x, y) [px] (x = column, y = row), or None if it
    does not fit. The center is rounded to the nearest pixel (halves up) and lands on index box_len // 2 of the box,
    the center of tm2d's templates."""
    box_len = int(box_len)
    col_start = int(np.floor(rln_coord[0] + 0.5)) - box_len // 2
    row_start = int(np.floor(rln_coord[1] + 0.5)) - box_len // 2
    row_stop, col_stop = row_start + box_len, col_start + box_len
    if row_start < 0 or col_start < 0 or row_stop > mic.shape[0] or col_stop > mic.shape[1]:
        return None
    return mic[row_start:row_stop, col_start:col_stop]


def get_star_of_type(job_type):
    return {
        "Refine3D": "run_data.star",
        "CtfRefine": "particles_ctf_refine.star",
        "Polish": "shiny.star",
    }.get(job_type, "run_data.star")


class ParticleStack:
    """Particle boxes with their RELION values. The CTF of particle i is
    relion.ctf_from_relion(rln_optics_df.iloc[rln_optics_group_id[i] - 1], <its particle row>)."""

    def __init__(
        self,
        im_orig: list,
        pixel_size_orig: float,
        Cs_nom_mm: float = 0.01,                            # [mm]
        HT: float = 300e3,                                  # [V]
        amp_contrast: float = 0.07,
        mic_fpath: list | None = None,                      # full path to source micrograph
        inds_in_mic: list | None = None,                    # [pix] (x, y) center of the box in the micrograph
        phi_in: list | None = None,
        theta_in: list | None = None,
        psi_in: list | None = None,
        defocus_u_in: list | None = None,
        defocus_v_in: list | None = None,
        defocus_ang_in: list | None = None,                 # [deg]
        phase_shift_in: list | None = None,                 # [deg]
        rln_star_fpath: list | None = None,                 # full path to source star
        rln_optics_df: pd.DataFrame | None = None,          # the RELION optics table
        rln_optics_group_id: list | None = None,            # rlnOpticsGroup of each particle; 1 if not provided
        mic_psd: dict | None = None, # mic_fpath -> (s [1/A], P(s)) of the whole micrograph (whitener.radial_psd)
    ):
        n = len(im_orig)
        self.im_orig = list(im_orig)
        self.mic_psd = {} if mic_psd is None else dict(mic_psd)
        self.pixel_size_orig = pixel_size_orig
        self.Cs_nom_mm = Cs_nom_mm
        self.HT = HT
        self.amp_contrast = amp_contrast

        self.mic_fpath = [None] * n if mic_fpath is None else list(mic_fpath)
        self.inds_in_mic = [None] * n if inds_in_mic is None else list(inds_in_mic)
        self.rln_star_fpath = [None] * n if rln_star_fpath is None else list(rln_star_fpath)

        self.phi_in = [None] * n if phi_in is None else list(phi_in)
        self.theta_in = [None] * n if theta_in is None else list(theta_in)
        self.psi_in = [None] * n if psi_in is None else list(psi_in)
        self.defocus_u_in = [None] * n if defocus_u_in is None else list(defocus_u_in)
        self.defocus_v_in = [None] * n if defocus_v_in is None else list(defocus_v_in)
        self.defocus_ang_in = [None] * n if defocus_ang_in is None else list(defocus_ang_in)
        self.phase_shift_in = [None] * n if phase_shift_in is None else list(phase_shift_in)

        self.rln_optics_df = rln_optics_df
        self.rln_optics_group_id = [1] * n if rln_optics_group_id is None else list(rln_optics_group_id)

    def add_particle(
        self,
        im_orig,
        mic_fpath=None,
        inds_in_mic=None,
        phi_in=None,
        theta_in=None,
        psi_in=None,
        defocus_u_in=None,
        defocus_v_in=None,
        defocus_ang_in=None,
        phase_shift_in=None,
        rln_star_fpath=None,
        rln_optics_group_id=None,
    ):
        """Append one particle; it is assumed to have the stack's pixel size."""
        self.im_orig.append(im_orig)
        self.mic_fpath.append(mic_fpath)
        self.inds_in_mic.append(inds_in_mic)
        self.phi_in.append(phi_in)
        self.theta_in.append(theta_in)
        self.psi_in.append(psi_in)
        self.defocus_u_in.append(defocus_u_in)
        self.defocus_v_in.append(defocus_v_in)
        self.defocus_ang_in.append(defocus_ang_in)
        self.phase_shift_in.append(phase_shift_in)
        self.rln_star_fpath.append(rln_star_fpath)
        self.rln_optics_group_id.append(rln_optics_group_id if rln_optics_group_id is not None else 1)

    def get_substack(self, particle_inds):
        pick = lambda values: [values[i] for i in particle_inds]
        return ParticleStack(
            pick(self.im_orig),
            self.pixel_size_orig,
            self.Cs_nom_mm,
            self.HT,
            self.amp_contrast,
            mic_fpath=pick(self.mic_fpath),
            inds_in_mic=pick(self.inds_in_mic),
            phi_in=pick(self.phi_in),
            theta_in=pick(self.theta_in),
            psi_in=pick(self.psi_in),
            defocus_u_in=pick(self.defocus_u_in),
            defocus_v_in=pick(self.defocus_v_in),
            defocus_ang_in=pick(self.defocus_ang_in),
            phase_shift_in=pick(self.phase_shift_in),
            rln_star_fpath=pick(self.rln_star_fpath),
            rln_optics_df=self.rln_optics_df,
            rln_optics_group_id=pick(self.rln_optics_group_id),
            mic_psd={self.mic_fpath[i]: self.mic_psd[self.mic_fpath[i]] for i in particle_inds if self.mic_fpath[i] in self.mic_psd},
        )

    def whitening_weights(self, particle_inds, shape, extra_white_var: float = 0.0):
        """tm2d.RadialWeights, one table per particle, for boxes of size `shape` (see below)."""
        import tm2d
        tables = self._whitening_tables(particle_inds, shape, extra_white_var)
        return tm2d.RadialWeights(np.stack([t.values for t in tables]), tables[0].ds)

    def _whitening_tables(self, particle_inds, shape, extra_white_var: float = 0.0):
        """Whitening weights w = 1/P (rfft2 half-plane of an (H, W) = shape box, one set per particle) for
        tm2d.ComparatorCrossCorrelation, from the noise spectrum of each particle's whole micrograph.
        A particle without a stored micrograph spectrum falls back to an estimate from its
        own box. extra_white_var: variance of white noise added to the boxes (adds to P)."""
        out = []
        for i in particle_inds:
            psd = self.mic_psd.get(self.mic_fpath[i])
            if psd is None:
                warned = self.__dict__.setdefault("_psd_warned", set())
                if self.mic_fpath[i] not in warned:     # once per micrograph, not per particle and call
                    warned.add(self.mic_fpath[i])
                    print(f"warning: no spectrum for micrograph {self.mic_fpath[i]}; estimating P from each particle's box")
                box = np.asarray(self.im_orig[i], float)
                r0 = box.shape[0] // 2 - shape[0] // 2
                c0 = box.shape[1] // 2 - shape[1] // 2
                psd = whitener.radial_psd(box[r0:r0 + shape[0], c0:c0 + shape[1]], self.pixel_size_orig)
            s, p = psd
            out.append(whitener.radial_weights_from_psd(s, np.asarray(p) + extra_white_var, self.pixel_size_orig))
        if len({t.ds for t in out}) != 1 or len({t.values.shape for t in out}) != 1:
            raise ValueError("particles' micrograph spectra differ in sampling; build weights per micrograph")
        return out

    def __len__(self):
        return len(self.im_orig)


def get_dfs_from_session(rln_session, job_type="Refine3D"):
    ws = rln_session.workspace
    star_fpath = os.path.join(ws.get_job_dir(job_type, getattr(rln_session, job_type)), get_star_of_type(job_type))
    star_data = ws.read_starfile(star_fpath)
    return star_data["optics"], star_data["particles"], star_fpath


def read_stack_from_dfs(df_optics, df_particles, star_fpath, workspace, n_particles=None):
    pixel_size = df_optics["rlnMicrographOriginalPixelSize"].iloc[0]
    box_len_pix = df_optics["rlnImageSize"].iloc[0]
    Cs_nom_mm = df_optics["rlnSphericalAberration"].iloc[0]
    HT = df_optics["rlnVoltage"].iloc[0] * 1e3
    amp_contrast = df_optics["rlnAmplitudeContrast"].iloc[0]
    if n_particles is None:
        n_particles = np.inf

    stack = ParticleStack([], pixel_size, Cs_nom_mm, HT, amp_contrast, rln_optics_df=df_optics)
    try:
        workspace.open_remote()
        for mic_fpath_rel, df_mic in df_particles.groupby("rlnMicrographName"):
            if len(stack) >= n_particles:
                break
            mic_fpath = os.path.join(workspace.root_dir, mic_fpath_rel)
            try:
                mic = workspace.read_mrc_remote(mic_fpath)
            except FileNotFoundError:
                print(f"warning: skipping missing micrograph {mic_fpath}")
                continue
            except OSError as exc:
                print(f"warning: skipping unreadable micrograph {mic_fpath}: {exc}")
                continue
            # noise spectrum of the whole micrograph, for whitening the particle boxes
            # the box's own estimate is noisy and contains the particle
            stack.mic_psd[mic_fpath] = whitener.radial_psd(np.asarray(mic, dtype=np.float64), pixel_size)

            for _, particle in df_mic.iterrows():
                row, col = position_from_relion(particle, pixel_size)
                part_im = extract_particle(mic, (col, row), box_len_pix)
                if part_im is None:
                    continue
                stack.add_particle(
                    part_im.astype(np.float64),
                    mic_fpath=mic_fpath,
                    inds_in_mic=np.array([col, row]),
                    phi_in=particle["rlnAngleRot"],
                    theta_in=particle["rlnAngleTilt"],
                    psi_in=particle["rlnAnglePsi"],
                    defocus_u_in=particle["rlnDefocusU"],
                    defocus_v_in=particle["rlnDefocusV"],
                    defocus_ang_in=particle["rlnDefocusAngle"],
                    phase_shift_in=particle.get("rlnPhaseShift", 0.0),
                    rln_star_fpath=star_fpath,
                    rln_optics_group_id=int(particle.get("rlnOpticsGroup", 1)),
                )
                if len(stack) >= n_particles:
                    break
    finally:
        workspace.close_remote()
    return stack


def read_stack_from_session(rln_session, job_type="Refine3D", n_particles=None):
    df_optics, df_particles, star_fpath = get_dfs_from_session(rln_session, job_type=job_type)
    return read_stack_from_dfs(df_optics, df_particles, star_fpath, rln_session.workspace, n_particles=n_particles)
