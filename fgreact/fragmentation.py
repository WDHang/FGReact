"""AEFG fragmentation with molecule-local atom annotations."""

from rdkit import Chem

from ._core.fg import get_atom_env_for_rxn


def validate_reaction(reaction):
    if not isinstance(reaction, str) or reaction.count(">>") != 1:
        raise ValueError("Expected reactants>>products with non-empty molecules on both sides")
    if any(character.isspace() for character in reaction):
        raise ValueError("Reaction SMILES must not contain whitespace")
    for side in reaction.split(">>"):
        for smiles in side.split("."):
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None or molecule.GetNumAtoms() == 0:
                raise ValueError("Invalid or empty molecule: {!r}".format(smiles))
            if any(atom.GetAtomMapNum() for atom in molecule.GetAtoms()):
                raise ValueError("Remove atom-map labels before using FGReact")
    return reaction


def fragment_reaction(reaction):
    """Return input, canonical molecule SMILES and annotated AEFG units.

    Molecule order and reaction direction are preserved. Atom indices refer to
    the canonical SMILES for each molecule, not to the uncanonicalized input.
    """
    validate_reaction(reaction)
    sides = [[Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True)
              for smiles in side.split(".")] for side in reaction.split(">>")]
    raw_units = get_atom_env_for_rxn(reaction)
    units = []
    side_index = 0
    molecule_index = 0
    for raw in raw_units:
        if raw == ">>":
            side_index = 1
            molecule_index = 0
        elif raw == ".":
            molecule_index += 1
        else:
            token, annotation = raw.split("|d:", 1)
            token, indices = token.rsplit(":", 1)
            units.append(dict(token=token, atom_indices=[int(value) for value in indices.split(",")],
                              side="reactant" if side_index == 0 else "product",
                              molecule_index=molecule_index, annotated_token=raw))
    return dict(reaction_smiles=reaction, reactants=sides[0], products=sides[1],
                tokens=raw_units, units=units)
