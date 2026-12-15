from tm2d.constants import electron_wavelength


def get_ghost_spacing(f_OL=14.1e7, HT=300e3, wlen_L=1.064e4):
    """Spacing [A] of the laser phase plate (LPP) ghost in the specimen plane, from the objective focal length
    f_OL [A], the accelerating voltage HT [V], and the laser wavelength wlen_L [A] (default 1064 nm)."""
    return 2 * electron_wavelength(HT) * f_OL / wlen_L
