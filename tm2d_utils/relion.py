import atexit
import dataclasses
import os
import tempfile
from dataclasses import dataclass
from typing import Any

import mrcfile
import starfile


def read_mrc(mrc_path):
    with mrcfile.open(mrc_path, permissive=True) as mrc:
        return mrc.data.copy()


def read_starfile(star_fpath):
    return starfile.read(star_fpath)


class RelionWorkspace:
    def __init__(
        self,
        root_dir=None,
        root_is_remote=True,
        remote_host="frits.qb3.berkeley.edu",
        remote_user="spuser",
        port=22,
        key_filename=None,
    ):
        self.root_dir = root_dir
        self.root_is_remote = root_is_remote
        self.remote_host = remote_host
        self.remote_user = remote_user
        self.port = port
        self.key_filename = key_filename
        self._ssh = None
        self._sftp = None

    def _ensure_sftp(self):
        if not self.root_is_remote:
            return None

        if self._sftp is not None and self._ssh is not None:
            transport = self._ssh.get_transport()
            if transport is not None and transport.is_active():
                return self._sftp
            self.close_remote()

        try:
            import paramiko
        except ImportError as exc:
            raise ImportError(
                "Remote RELION workspaces require paramiko. Install paramiko or use "
                "--remote-is-true false for a locally mounted workspace."
            ) from exc

        self._ssh = paramiko.SSHClient()
        self._ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        connect_kwargs = {
            "hostname": self.remote_host,
            "port": self.port,
            "username": self.remote_user,
        }
        if self.key_filename is not None:
            connect_kwargs["key_filename"] = os.path.expanduser(self.key_filename)
        self._ssh.connect(**connect_kwargs)

        transport = self._ssh.get_transport()
        if transport is not None:
            transport.set_keepalive(30)

        self._sftp = self._ssh.open_sftp()
        return self._sftp

    def open_remote(self):
        self._ensure_sftp()
        if self.root_is_remote:
            atexit.register(self.close_remote)

    def close_remote(self):
        if self._sftp is not None:
            try:
                self._sftp.close()
            finally:
                self._sftp = None
        if self._ssh is not None:
            try:
                self._ssh.close()
            finally:
                self._ssh = None

    def fetch_remote_to_temp(self, remote_fpath, suffix=""):
        if not self.root_is_remote:
            return remote_fpath

        sftp = self._ensure_sftp()
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp.close()
        local_tmp_fpath = tmp.name

        try:
            sftp.get(remote_fpath, local_tmp_fpath)
        except Exception:
            if os.path.exists(local_tmp_fpath):
                os.remove(local_tmp_fpath)
            raise

        return local_tmp_fpath

    def read_mrc_remote(self, mrc_fpath):
        if not self.root_is_remote:
            return read_mrc(mrc_fpath)

        local_tmp = self.fetch_remote_to_temp(mrc_fpath, suffix=".mrc")
        try:
            return read_mrc(local_tmp)
        finally:
            if os.path.exists(local_tmp):
                os.remove(local_tmp)

    def read_starfile(self, star_fpath):
        if not self.root_is_remote:
            return read_starfile(star_fpath)

        local_tmp = self.fetch_remote_to_temp(star_fpath, suffix=".star")
        try:
            return read_starfile(local_tmp)
        finally:
            if os.path.exists(local_tmp):
                os.remove(local_tmp)

    def get_job_dir(self, job_type, job_num):
        job_num = int(job_num)
        width = max(3, len(str(abs(job_num))))
        job_num_str = f"job{job_num:0{width}d}"
        if self.root_dir is None:
            return os.path.join(job_type, job_num_str)
        return os.path.join(self.root_dir, job_type, job_num_str)

    def __enter__(self):
        self.open_remote()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close_remote()
        return False


class RelionSession:
    def __init__(self, workspace: RelionWorkspace, name=None, laser=None, **job_numbers):
        self.workspace = workspace
        self.name = name
        self.laser = laser
        for job_type, job_num in job_numbers.items():
            setattr(self, job_type, job_num)


@dataclass
class SessionConfig:
    session: RelionSession
    job_type: str
    color: str = "tab:blue"


def make_session_config(
    workspace_root,
    workspace_root_is_remote,
    session_job_type,
    session_job_num,
    session_name=None,
    session_laser_state=None,
    color="tab:blue",
    **workspace_kwargs: Any,
):
    workspace = RelionWorkspace(
        root_dir=workspace_root,
        root_is_remote=workspace_root_is_remote,
        **workspace_kwargs,
    )
    session_kwargs = {session_job_type: session_job_num}
    if session_name not in {None, ""}:
        session_kwargs["name"] = session_name
    if session_laser_state is not None:
        session_kwargs["laser"] = session_laser_state

    session = RelionSession(workspace=workspace, **session_kwargs)
    return SessionConfig(session=session, job_type=session_job_type, color=color)


# ---------------------------------------------------------------------------------------------------------------------
# The RELION adapter: the one place where RELION's conventions are converted to tm2d's and back.
#
#   RELION (star file)                              tm2d
#   rlnDefocusU, rlnDefocusV [A], > 0 underfocus    C1 = -(U + V) / 2 [A], > 0 overfocus;  A1 = (U - V) / 2 [A]
#   rlnDefocusAngle [deg]                           A1_angle = rlnDefocusAngle + 90 [deg]
#   rlnSphericalAberration [mm]                     C3 = Cs * 1e7 [A]
#   rlnAmplitudeContrast (Q0)                       amp_contrast, the same number (tm2d takes kappa = arcsin of it)
#   rlnPhaseShift [deg]                             lpp_phase_shift (laser phase plate; the default for our data) or
#                                                   dc_phase_shift (a constant phase, which is what RELION's CTF uses)
#   rlnEvenZernike                                  even_zernike, unchanged
#   rlnOddZernike, rlnBeamTiltX/Y [mrad]            odd_zernike = -(rlnOddZernike + beam tilt folded in as RELION does)
#   rlnMagMat00, 01, 10, 11                         mag_matrix
#   rlnVoltage [kV]                                 HT [V]
#   rlnAngleRot, rlnAngleTilt, rlnAnglePsi [deg]    rotations = (rot, tilt, psi), unchanged
#   rlnOriginXAngst, rlnOriginYAngst [A]            shift (x, y) = -origin: the particle sits at coordinate - origin
#   rlnCoordinateX, rlnCoordinateY [px]             (column, row) of the micrograph array
#   CTF of RELION                                   -H_w  (tm2d.ctf_filter returns H_w)
#
# Rows are dicts keyed by RELION label without the leading underscore ("rlnDefocusU"), e.g. a row of a starfile
# DataFrame as dict(row).
# ---------------------------------------------------------------------------------------------------------------------
import numpy as np

import tm2d
from tm2d.constants import relion_wavelength


def _vector(value, length):
    """A star-file vector ("[a,b,c]" or a sequence) as a float array padded with zeros to `length`."""
    if isinstance(value, str):
        s = value.strip().strip("[]")
        value = [float(t) for t in s.replace(";", ",").replace(" ", ",").split(",") if t]
    out = np.zeros(length)
    v = np.asarray(value, dtype=float).ravel()
    out[:min(length, len(v))] = v[:length]
    return out


def insert_beam_tilt(odd_zernike, beam_tilt_x_mrad, beam_tilt_y_mrad, Cs_mm, kV=300.0):
    """rlnOddZernike with the beam tilt folded in, as RELION does on reading a star file (TiltHelper::insertTilt):
    the axial coma of Cs and its matching linear terms, with RELION's own wavelength. Returns 6 coefficients in
    RELION's order (Z1^-1, Z1^1, Z3^-3, Z3^-1, Z3^1, Z3^3) and RELION's sign."""
    d = _vector(odd_zernike, 6)
    lam = relion_wavelength(kV * 1e3)
    scale = Cs_mm * 20000 * lam * lam * 3.141592654
    z3x, z3y = -scale * beam_tilt_x_mrad / 3.0, -scale * beam_tilt_y_mrad / 3.0
    d[1] += 2 * z3x
    d[0] += 2 * z3y
    d[4] += z3x
    d[3] += z3y
    return d


def remove_beam_tilt(odd_zernike, Cs_mm, kV=300.0):
    """Inverse of insert_beam_tilt: (odd coefficients without axial coma, beam tilt x, beam tilt y [mrad]). The tilt is
    read from the coma terms (indices 4 and 3) and its linear terms are removed from indices 1 and 0."""
    d = _vector(odd_zernike, 6)
    lam = relion_wavelength(kV * 1e3)
    scale = Cs_mm * 20000 * lam * lam * 3.141592654
    z3x, z3y = d[4], d[3]
    tilt_x, tilt_y = -3.0 * z3x / scale, -3.0 * z3y / scale
    d[4] = d[3] = 0.0
    d[1] -= 2.0 * z3x
    d[0] -= 2.0 * z3y
    return d, tilt_x, tilt_y


def defocus_from_relion(rlnDefocusU, rlnDefocusV, rlnDefocusAngle):
    """(C1, A1, A1_angle) from RELION's defocus: C1 = -(U + V) / 2 [A], > 0 overfocus; A1 = |U - V| / 2 >= 0 [A];
    A1_angle = rlnDefocusAngle + 90 [deg] when U >= V (RELION's convention), and
    rlnDefocusAngle when U < V (the two axes exchanged). Scalars or arrays."""
    U, V, a = np.asarray(rlnDefocusU, float), np.asarray(rlnDefocusV, float), np.asarray(rlnDefocusAngle, float)
    C1, A1, A1_angle = -(U + V) / 2, np.abs(U - V) / 2, np.where(U >= V, a + 90, a)
    if C1.ndim == 0:
        return float(C1), float(A1), float(A1_angle)
    return C1, A1, A1_angle


def defocus_to_relion(C1, A1, A1_angle):
    """(rlnDefocusU, rlnDefocusV, rlnDefocusAngle) from tm2d's (C1, A1, A1_angle), in RELION's convention
    rlnDefocusU >= rlnDefocusV: for A1 >= 0, U = -C1 + A1, V = -C1 - A1 at angle A1_angle - 90; for A1 < 0 the two
    are exchanged and the angle is A1_angle. The angle is returned as given by that rule, not reduced modulo 180, so
    that RELION values (U >= V) that came from defocus_from_relion return unchanged; U < V comes back as the same
    astigmatism written with U >= V. Scalars or arrays."""
    C1, A1, A1_angle = np.asarray(C1, float), np.asarray(A1, float), np.asarray(A1_angle, float)
    swap = A1 < 0
    U = -C1 + np.abs(A1)
    V = -C1 - np.abs(A1)
    angle = np.where(swap, A1_angle, A1_angle - 90)
    if U.ndim == 0:
        return float(U), float(V), float(angle)
    return U, V, angle


def ctf_from_relion(optics, particle, phase_plate="laser", base=None, bfactor=True, **overrides):
    """tm2d.CTFParams from a RELION optics row and a particle (or micrograph) row.

    phase_plate: where rlnPhaseShift goes. "laser" (default): lpp_phase_shift, the peak phase of the LPP, which is
      what the value means in our data. "dc": dc_phase_shift, a constant phase of the unscattered
      beam, which is what RELION's own CTF computes from it. None: no phase plate, rlnPhaseShift is ignored.
      The phase not named is set to 0, whatever base has (lpp_phase_shift and dc_phase_shift both 0 for None).
    base: a CTFParams whose other fields are kept (envelopes, LPP optics, relion_wavelength, ...);
      default tm2d.CTFParams().
    bfactor: True (default): rlnCtfBfactor, when present, becomes B (RELION's envelope exp(-B s^2 / 4) is tm2d's);
      False: B stays as in base. rlnCtfScalefactor is not read: a constant factor does not change normalized
      scores.
    overrides: CTFParams fields set last, e.g. C1=None to search the defocus."""
    if phase_plate not in ("laser", "dc", None):
        raise ValueError(f"phase_plate must be 'laser', 'dc' or None, not {phase_plate!r}")
    get = lambda row, key, default: row[key] if key in row else default
    kV = float(get(optics, "rlnVoltage", 300.0))
    Cs_mm = float(get(optics, "rlnSphericalAberration", 0.0))
    odd = insert_beam_tilt(get(optics, "rlnOddZernike", []), float(get(optics, "rlnBeamTiltX", 0.0)),
                           float(get(optics, "rlnBeamTiltY", 0.0)), Cs_mm, kV)
    even = _vector(get(optics, "rlnEvenZernike", []), 9)
    M = np.array([[float(get(optics, "rlnMagMat00", 1.0)), float(get(optics, "rlnMagMat01", 0.0))],
                  [float(get(optics, "rlnMagMat10", 0.0)), float(get(optics, "rlnMagMat11", 1.0))]])
    C1, A1, A1_angle = defocus_from_relion(float(particle["rlnDefocusU"]), float(particle["rlnDefocusV"]),
                                           float(get(particle, "rlnDefocusAngle", 0.0)))
    out = tm2d.CTFParams() if base is None else tm2d.CTFParams.from_arg_list(
        *[getattr(base, f.name) for f in dataclasses.fields(base)])
    out.HT = kV * 1e3
    out.C3 = Cs_mm * 1e7
    out.amp_contrast = float(get(optics, "rlnAmplitudeContrast", out.amp_contrast))
    out.C1, out.A1, out.A1_angle = C1, A1, A1_angle
    for i in range(9):
        setattr(out, f"e_zern_{i}", float(even[i]))
    for i in range(6):
        setattr(out, f"o_zern_{i}", float(-odd[i]))
    out.mag_00, out.mag_01, out.mag_10, out.mag_11 = (float(v) for v in M.ravel())
    if bfactor and "rlnCtfBfactor" in particle:
        out.B = float(particle["rlnCtfBfactor"])
    # the phase plate not named is off
    phase = float(get(particle, "rlnPhaseShift", 0.0))
    out.lpp_phase_shift = phase if phase_plate == "laser" else 0.0
    out.dc_phase_shift = phase if phase_plate == "dc" else 0.0
    for k, v in overrides.items():
        if not hasattr(out, k):
            raise TypeError(f"CTFParams has no field {k!r}")
        setattr(out, k, v)
    return out


def ctf_to_relion(ctf_params, phase_plate="laser", beam_tilt=False):
    """(optics, particle): dicts of RELION labels from a tm2d.CTFParams with every used field fixed. The inverse of
    ctf_from_relion. beam_tilt=True writes the axial coma as rlnBeamTiltX/Y (remove_beam_tilt); otherwise it stays in
    rlnOddZernike and the beam tilt is 0. phase_plate as in ctf_from_relion: which phase is written as rlnPhaseShift."""
    p = ctf_params
    kV, Cs_mm = p.HT / 1e3, p.C3 / 1e7
    odd = -np.array(p.get_odd_coeff(), float)
    tilt_x = tilt_y = 0.0
    if beam_tilt:
        odd, tilt_x, tilt_y = remove_beam_tilt(odd, Cs_mm, kV)
    U, V, angle = defocus_to_relion(p.C1, p.A1, p.A1_angle)
    vec = lambda v: "[" + ",".join(repr(float(c)) for c in v) + "]"
    optics = {"rlnVoltage": kV, "rlnSphericalAberration": Cs_mm, "rlnAmplitudeContrast": float(p.amp_contrast),
              "rlnBeamTiltX": float(tilt_x), "rlnBeamTiltY": float(tilt_y), "rlnOddZernike": vec(odd),
              "rlnEvenZernike": vec(p.get_even_coeff()), "rlnMagMat00": float(p.mag_00), "rlnMagMat01": float(p.mag_01),
              "rlnMagMat10": float(p.mag_10), "rlnMagMat11": float(p.mag_11)}
    phase = {"laser": p.lpp_phase_shift, "dc": p.dc_phase_shift, None: 0.0}[phase_plate]
    particle = {"rlnDefocusU": U, "rlnDefocusV": V, "rlnDefocusAngle": angle, "rlnPhaseShift": float(phase),
                "rlnCtfBfactor": float(p.B)}
    return optics, particle


def pose_from_relion(particle):
    """(rotation, shift): rotation = (rlnAngleRot, rlnAngleTilt, rlnAnglePsi) [deg], which tm2d's templates take
    unchanged; shift = (x, y) [A] = -(rlnOriginXAngst, rlnOriginYAngst), the displacement of the particle from its
    coordinate (x = column, y = row)."""
    rotation = tuple(float(particle[k]) if k in particle else 0.0 for k in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"))
    shift = tuple(-float(particle[k]) if k in particle else 0.0 for k in ("rlnOriginXAngst", "rlnOriginYAngst"))
    return rotation, shift


def pose_to_relion(rotation, shift=(0.0, 0.0)):
    """RELION particle labels from a tm2d rotation (rot, tilt, psi) [deg] and a shift (x, y) [A]."""
    return {"rlnAngleRot": float(rotation[0]), "rlnAngleTilt": float(rotation[1]), "rlnAnglePsi": float(rotation[2]),
            "rlnOriginXAngst": -float(shift[0]), "rlnOriginYAngst": -float(shift[1])}


def position_from_relion(particle, pixel_size):
    """(row, column) of the particle center in the micrograph array [px]: (rlnCoordinateY, rlnCoordinateX) minus the
    origin in pixels of `pixel_size` [A] (the pixel of the micrograph the coordinates refer to)."""
    get = lambda k: float(particle[k]) if k in particle else 0.0
    return (get("rlnCoordinateY") - get("rlnOriginYAngst") / pixel_size,
            get("rlnCoordinateX") - get("rlnOriginXAngst") / pixel_size)


def position_to_relion(row, column):
    """RELION coordinate labels for a particle centered at (row, column) of the micrograph array, with zero origin."""
    return {"rlnCoordinateX": float(column), "rlnCoordinateY": float(row), "rlnOriginXAngst": 0.0, "rlnOriginYAngst": 0.0}


def write_star(star_fpath, optics, particles, overwrite=True):
    """Write a RELION star file with data_optics and data_particles from two tables (DataFrames, or lists of dicts of
    RELION labels as the functions above return). Read it back with read_starfile."""
    import pandas as pd
    as_df = lambda t: t if isinstance(t, pd.DataFrame) else pd.DataFrame(list(t) if not isinstance(t, dict) else [t])
    starfile.write({"optics": as_df(optics), "particles": as_df(particles)}, star_fpath, overwrite=overwrite)
