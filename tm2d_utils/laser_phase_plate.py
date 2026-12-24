import numpy as np

from tm2d.constants import electron_wavelength


def get_ghost_spacing(f_OL=14.1e7, HT=300e3, wlen_L=1.064e4):
    """Spacing [A] of the laser phase plate (LPP) ghost in the specimen plane, from the objective focal length
    f_OL [A], the accelerating voltage HT [V], and the laser wavelength wlen_L [A] (default 1064 nm)."""
    return 2 * electron_wavelength(HT) * f_OL / wlen_L


def _dc_fraction(offset, lpp_wlen, NA):
    """eta(0) / lpp_phase_shift of tm2d's LPP at lpp_long_offset = offset [fringes] (g0 in tm2d.ctf.ctf._ctf_terms)."""
    w0 = lpp_wlen / (np.pi * NA)
    zR = w0 / NA
    D0 = offset * lpp_wlen * 0.5
    return 0.5 * (1 + np.cos(2 * np.pi * offset)) / np.sqrt(1 + (D0 / zR) ** 2)


def dc_phase_from_offset(offset, peak_phase=86.0, lpp_wlen=10640.0, NA=0.047):
    """The phase [deg] tm2d's LPP of peak phase peak_phase [deg] gives the unscattered beam at lpp_long_offset =
    offset [fringes]: eta(0) = peak_phase * (1 + cos 2 pi o) / 2 / sqrt(1 + (o lpp_wlen / 2 / z_R)^2), even in o.
    The inverse of offset_from_dc_phase. lpp_wlen [A] and NA are tm2d.CTFParams' defaults; pass the CTFParams'
    values if they differ. Scalar or array in, the same out."""
    phase = float(peak_phase) * _dc_fraction(np.asarray(offset, float), lpp_wlen, NA)
    return float(phase) if np.ndim(phase) == 0 else phase


def offset_from_dc_phase(dc_phase_shift, peak_phase=86.0, lpp_wlen=10640.0, NA=0.047):
    """The LPP's lpp_long_offset [fringes] at which tm2d's standing wave of peak phase peak_phase [deg] gives the
    unscattered beam the phase dc_phase_shift [deg], e.g. CtfFind's rlnPhaseShift of a micrograph.

    tm2d's phase at the unscattered beam is eta(0) = peak_phase * (1 + cos 2 pi o) / 2 / sqrt(1 + (o lpp_wlen / 2
    / z_R)^2), z_R = lpp_wlen / (pi NA^2); this inverts the formula, finding o in [0, 0.5] by bisection. The sign is
    not determined: -o gives the same eta(0) (it changes the odd part of the standing wave) but changes ghost sign."""
    r = np.clip(np.asarray(dc_phase_shift, float) / float(peak_phase), 0.0, 1.0)
    lo = np.zeros_like(r)
    hi = np.full_like(r, 0.5)
    for _ in range(60):                     # eta(0) decreases monotonically from o = 0 to o = 0.5
        mid = 0.5 * (lo + hi)
        above = _dc_fraction(mid, lpp_wlen, NA) > r
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    o = 0.5 * (lo + hi)
    o = np.where(r >= 1.0, 0.0, np.where(r <= 0.0, 0.5, o))
    return float(o) if o.ndim == 0 else o
