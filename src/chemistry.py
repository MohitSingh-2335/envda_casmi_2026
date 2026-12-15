"""Chemical standardization, exact mass, and adduct utilities."""

from functools import lru_cache
from typing import Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# Exact monoisotopic atomic masses (IUPAC / NIST) and electron rest mass
ATOMIC_MASS = {
    "H": 1.00782503223,
    "C": 12.0000000,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "Na": 22.9897692820,
    "P": 30.97376199842,
    "S": 31.9720711744,
    "Cl": 34.968852682,
    "K": 38.9637064864,
    "Br": 78.9183376,
    "I": 126.9044719,
}
E_MASS = 0.000548579909065

# Delta added to neutral monoisotopic mass M to obtain singly-charged precursor m/z
ADDUCT_DELTAS: dict[str, float] = {
    "[M+H]+": ATOMIC_MASS["H"] - E_MASS,
    "[M+NH4]+": ATOMIC_MASS["N"] + 4 * ATOMIC_MASS["H"] - E_MASS,
    "[M-H2O+H]+": -(ATOMIC_MASS["O"] + ATOMIC_MASS["H"]) - E_MASS,
    "[M-2H2O+H]+": -(2 * ATOMIC_MASS["O"] + 3 * ATOMIC_MASS["H"]) - E_MASS,
    "[M+Na]+": ATOMIC_MASS["Na"] - E_MASS,
    "[M+K]+": ATOMIC_MASS["K"] - E_MASS,
    "[M-H]-": -ATOMIC_MASS["H"] + E_MASS,
    "[M-H2O-H]-": -(ATOMIC_MASS["O"] + 3 * ATOMIC_MASS["H"]) + E_MASS,
    "[M+CH2O2-H]-": ATOMIC_MASS["C"] + ATOMIC_MASS["H"] + 2 * ATOMIC_MASS["O"] + E_MASS,
    "[M+Cl]-": ATOMIC_MASS["Cl"] + E_MASS,
}

_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()
_TAUTOMER_ENUMERATOR.SetMaxTautomers(64)
_TAUTOMER_ENUMERATOR.SetMaxTransforms(64)


def infer_neutral_mass(precursor_mz: float, adduct: str) -> Optional[float]:
    """Convert observed singly-charged precursor m/z and adduct into neutral monoisotopic mass."""
    delta = ADDUCT_DELTAS.get(adduct)
    if delta is None:
        return None
    return float(precursor_mz) - delta


def ppm_error(observed_mass: float, theoretical_mass: float) -> float:
    """Compute relative mass error in parts per million."""
    if theoretical_mass <= 0:
        return float("inf")
    return (observed_mass - theoretical_mass) / theoretical_mass * 1e6


@lru_cache(maxsize=250_000)
def smiles_to_inchikey14(smiles: str, tautomer_canon: bool = True) -> Optional[str]:
    """Convert SMILES to 14-character connectivity InChIKey using RDKit tautomer canonicalization."""
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if tautomer_canon:
        mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
    ikey = Chem.MolToInchiKey(mol)
    if not ikey or len(ikey) < 14:
        return None
    return ikey[:14]


@lru_cache(maxsize=250_000)
def canonicalize_smiles(smiles: str) -> Optional[str]:
    """Return RDKit canonical SMILES or None if invalid."""
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


@lru_cache(maxsize=250_000)
def exact_neutral_mass(smiles: str) -> Optional[float]:
    """Return exact neutral monoisotopic mass from SMILES."""
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return float(rdMolDescriptors.CalcExactMolWt(mol))


@lru_cache(maxsize=250_000)
def smiles_to_formula(smiles: str) -> Optional[str]:
    """Return molecular formula string from SMILES."""
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdMolDescriptors.CalcMolFormula(mol)
