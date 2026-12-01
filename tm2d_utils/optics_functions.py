import numpy as np

# electron constants and formulas come from tm2d (tm2d.constants): tm2d-utils keeps no copy of its own
from tm2d.constants import E_MASS_EV as e_mass, E_COMPTON_A as e_compton, E_CHARGE_C as e_charge_SI, J_PER_EV as J_per_eV
from tm2d.constants import lorentz_gamma as get_gammaLorentz, electron_beta as get_beta, sigma_e as get_sigmaE
from tm2d.constants import electron_wavelength as get_eWlenFromHT

alpha = 0.0072973525693 # fine structure constant
c = 299792458 # speed of light [m/s]
hbar = 6.62607004e-34/(2*np.pi) # reduced planck's constant [kg*m^2/s]
n_avogadro = 6.02214076e23 # avogadro's number [mol^-1]
a0 = 0.529 # bohr radius [A]
e_charge_VA = 14.4 # electron charge [V*A]
rho_bulk_ice = 0.0314315 # amorphous ice number density [molecules/A^3]

def get_ghost_spacing(f_OL, HT, wlen_L=1.064e4):
    """
    Calculates LPP ghost spacing from objective focal length [A], HT [V], and laser wavelength [A].
    Units: [A]
    """
    wlen_e = get_eWlenFromHT(HT) # [A] electron wavelength
    return 2 * wlen_e * f_OL / wlen_L # [A]

def get_protein_radius(coords):
    coords -= np.mean(coords, axis=0) # subtract center of mass
    return np.sqrt((coords ** 2).sum(axis=1)).max()