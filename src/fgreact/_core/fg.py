
import re
from rdkit.Chem import AllChem
from rdkit import Chem
import copy
from rdkit.Chem import DataStructs
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.warning')




def get_topological_distances(mol, atom_indices, global_ref=0):
    """Return bond-count distances from the reference atom to the selected atoms."""
    distances = []
    dist_matrix = Chem.GetDistanceMatrix(mol)
    
    for idx in atom_indices:
        dist = int(dist_matrix[global_ref][idx])
        distances.append(dist)
    
    return distances

def get_chirality_info(mol, atom_indices):
    """Serialize atom-index/chirality-code pairs; use CIP assignments when available."""
    chirality_records = []
    
    for idx in atom_indices:
        atom = mol.GetAtomWithIdx(idx)
        cip_code = ""
        try:
            cip_code = atom.GetProp('_CIPCode')
        except KeyError:
            pass
        
        chirality_type = 0
        if cip_code == 'R':
            chirality_type = 2
        elif cip_code == 'S':
            chirality_type = 3
        else:
            
            chiral_tag = atom.GetChiralTag()
            if chiral_tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
                
                chirality_type = 2
            elif chiral_tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
                
                chirality_type = 3
        
        if chirality_type > 1:
            chirality_records.append(f"{idx},{chirality_type}")
            
    return ','.join(chirality_records)


def is_amide_n_bond(mol, c_idx, n_idx):
        """Check the local carbon/nitrogen bonding pattern used by AEFG."""
        
        c_atom = mol.GetAtomWithIdx(c_idx)
        n_atom = mol.GetAtomWithIdx(n_idx)
        # print(n_atom)
        bond_cn = mol.GetBondBetweenAtoms(c_idx, n_idx)

        
        if bond_cn and bond_cn.GetBondTypeAsDouble() == 1.0:
            
            for neighbor in n_atom.GetNeighbors():
                if neighbor.GetSymbol() == 'C':  
                    amide_c_idx = neighbor.GetIdx()
                    n_atom_amide = mol.GetAtomWithIdx(amide_c_idx)
              
                    for neighbor in n_atom_amide.GetNeighbors():
                        if neighbor.GetSymbol() == 'O':
                            # print(neighbor.GetSymbol())
                            bond_co = mol.GetBondBetweenAtoms(amide_c_idx, neighbor.GetIdx())
                            if bond_co and bond_co.GetBondTypeAsDouble() == 2.0:  
                                
                                return True
        return False

    
def is_amide_c_bond(mol, c_idx):
    """Check the carbon-centred amide pattern used by AEFG."""
    c_atom = mol.GetAtomWithIdx(c_idx)

    
    has_n_single_bond = False
    for neighbor in c_atom.GetNeighbors():
        if neighbor.GetSymbol() == 'N':
            bond_cn = mol.GetBondBetweenAtoms(c_idx, neighbor.GetIdx())
            if bond_cn and bond_cn.GetBondTypeAsDouble() == 1.0:
                has_n_single_bond = True
                break

    
    has_o_double_bond = False
    for neighbor in c_atom.GetNeighbors():
        if neighbor.GetSymbol() == 'O':
            bond_co = mol.GetBondBetweenAtoms(c_idx, neighbor.GetIdx())
            if bond_co and bond_co.GetBondTypeAsDouble() == 2.0:
                has_o_double_bond = True
                break

    return has_o_double_bond and has_n_single_bond


def is_amide_o_bond(mol, c_idx, o_idx):
    """Check the local bonding pattern used for amide oxygen environments."""
    
    c_atom = mol.GetAtomWithIdx(c_idx)
    n_atom = mol.GetAtomWithIdx(o_idx)
   
    bond_cn = mol.GetBondBetweenAtoms(c_idx, o_idx)

    
    if bond_cn and bond_cn.GetBondTypeAsDouble() == 1.0:
        
        for neighbor in n_atom.GetNeighbors():
            if neighbor.GetSymbol() == 'C' and neighbor.GetIdx() != c_idx:    
                amide_c_idx = neighbor.GetIdx()
                # print(amide_c_idx)
                n_atom_amide = mol.GetAtomWithIdx(amide_c_idx)
                
                for neighbor in n_atom_amide.GetNeighbors():
                    if neighbor.GetSymbol() == 'N'and not neighbor.IsInRing():
                        # print(neighbor.GetIdx())
                        bond_co = mol.GetBondBetweenAtoms(amide_c_idx, neighbor.GetIdx())
                        if bond_co and bond_co.GetBondTypeAsDouble() == 1.0:  
                            
                            #
                            n_atom_amide_2 = mol.GetAtomWithIdx(amide_c_idx)
                            for neighbor in n_atom_amide_2.GetNeighbors():

                                if neighbor.GetSymbol() == 'O' :
                                  
                                    bond_co = mol.GetBondBetweenAtoms(amide_c_idx, neighbor.GetIdx())
                                    if bond_co and bond_co.GetBondTypeAsDouble() == 2.0:  
                                    
                                        return True
                            
    return False


def is_s_c_bond(mol, c_idx):
    """Check the local carbon/sulfur bonding pattern used by AEFG."""
    c_atom = mol.GetAtomWithIdx(c_idx)

    
    has_n_single_bond = False
    for neighbor in c_atom.GetNeighbors():
        if neighbor.GetSymbol() == 'S':
            bond_cn = mol.GetBondBetweenAtoms(c_idx, neighbor.GetIdx())
            if bond_cn and bond_cn.GetBondTypeAsDouble() == 1.0:
                has_n_single_bond = True
                break

    
    has_o_double_bond = False
    for neighbor in c_atom.GetNeighbors():
        if neighbor.GetSymbol() == 'O':
            bond_co = mol.GetBondBetweenAtoms(c_idx, neighbor.GetIdx())
            if bond_co and bond_co.GetBondTypeAsDouble() == 2.0:
                has_o_double_bond = True
                break

    return has_o_double_bond and has_n_single_bond


def is_s_double_o_bond(mol, c_idx, s_idx):
    """Check whether the sulfur environment contains two double-bonded oxygen atoms."""
    
    c_atom = mol.GetAtomWithIdx(c_idx)
    s_atom = mol.GetAtomWithIdx(s_idx)

    
    bond_cs = mol.GetBondBetweenAtoms(c_idx, s_idx)
    if bond_cs and bond_cs.GetBondTypeAsDouble() == 1.0:  
        
        double_bond_oxygens = 0
        for neighbor in s_atom.GetNeighbors():
            if neighbor.GetSymbol() == 'O':
                bond_so = mol.GetBondBetweenAtoms(s_idx, neighbor.GetIdx())
                if bond_so and bond_so.GetBondTypeAsDouble() == 2.0:  
                    double_bond_oxygens += 1
        
        
        if double_bond_oxygens == 2:
            return True

    return False


def is_three_n_c_bond(mol, c_idx):

    c_atom = mol.GetAtomWithIdx(c_idx)

    
    if c_atom.GetSymbol() == 'C' and not c_atom.IsInRing():
        
        neighbors = c_atom.GetNeighbors()
        
        
        n_count = sum(1 for neighbor in neighbors if neighbor.GetSymbol() == 'N' and not neighbor.IsInRing())
        
        
        if n_count == 3:
            return True

    return False


def is_three_n_bond(mol, c_idx, n_idx):
    """Check the carbon environment with three non-ring nitrogen neighbours."""

    c_atom = mol.GetAtomWithIdx(c_idx)
    n_atom = mol.GetAtomWithIdx(n_idx)

    
    if c_atom.GetSymbol() == 'C' and n_atom.GetSymbol() == 'N' :
        
        if n_atom is not n_atom.IsInRing():
            
            for neighbor in n_atom.GetNeighbors():
                if neighbor.GetSymbol() == 'C' and neighbor.GetIdx() != c_idx:
                    
                    n_neighbors = [
                        neigh for neigh in neighbor.GetNeighbors()
                        if neigh.GetSymbol() == 'N' and not neigh.IsInRing()
                    ]
                    
                    if len(n_neighbors) == 3:
                        return True

    return False

def double_bond_c(mol, c_idx, o_idx):
    """Check the local carbon/oxygen double-bond pattern used by AEFG."""
    
    c_atom = mol.GetAtomWithIdx(c_idx)
    o_atom = mol.GetAtomWithIdx(o_idx)

    
    for neighbor in c_atom.GetNeighbors():
        if neighbor.GetSymbol() == 'C':  
            bond_cn = mol.GetBondBetweenAtoms(c_idx, neighbor.GetIdx())
            if bond_cn and bond_cn.GetBondTypeAsDouble() == 2.0:  
                
                
                bond_co = mol.GetBondBetweenAtoms(c_idx, o_idx)
                if bond_co and bond_co.GetBondTypeAsDouble() == 1.0:  

                    
                    for o_neighbor in o_atom.GetNeighbors():
                        if o_neighbor.GetSymbol() == 'O':  
                            bond_oo = mol.GetBondBetweenAtoms(o_idx, o_neighbor.GetIdx())
                            if bond_oo and bond_oo.GetBondTypeAsDouble() == 1.0:  
                                return True

    
    return False


def get_carbon_environments(mol):
    
    carbon_environments = []
    
    mol_ring = copy.deepcopy(mol)
    aromatic_atoms = set() 
    Chem.GetSymmSSSR(mol_ring)  # Find rings
    rings = mol_ring.GetRingInfo().AtomRings()

    for ring in rings:
        ring_atoms = set(ring)
        
        ring_smiles = Chem.MolFragmentToSmiles(mol_ring, atomsToUse=ring_atoms)
        ring_atom_indices = ','.join(map(str, sorted(ring_atoms)))
        ring_string = f"{ring_smiles}:{ring_atom_indices}|{ring_smiles}:{ring_atom_indices}"
        carbon_environments.append(ring_string)

        aromatic_ring = all(mol_ring.GetAtomWithIdx(atom_idx).GetIsAromatic() for atom_idx in ring)
        if aromatic_ring:  
            aromatic_atoms.update(ring_atoms)

    
    def find_fused_rings(rings):
        """Merge rings connected by shared atoms until no further merges are possible."""
        fused_rings_list = []
        visited = set()  

        for i, ring1 in enumerate(rings):
            if i in visited:
                continue  

            
            fused_set = set(ring1)
            queue = [i]  

            while queue:
                current_idx = queue.pop(0)
                visited.add(current_idx)

                
                for j, ring2 in enumerate(rings):
                    if j in visited:
                        continue
                    if fused_set.intersection(ring2):  
                        fused_set.update(ring2)
                        queue.append(j)  

            fused_rings_list.append(fused_set)

        return fused_rings_list

    carbon_environments = []
    
    
    mol_ring = copy.deepcopy(mol)
    aromatic_atoms = set()  
    Chem.GetSymmSSSR(mol_ring)  
    rings = mol_ring.GetRingInfo().AtomRings()  

    
    for ring in rings:
        ring_atoms = set(ring)
        sorted_ring_atoms = sorted(ring_atoms)
        # Use canonical=False to differentiate isomers (e.g., pyridine position)
        ring_smiles = Chem.MolFragmentToSmiles(mol_ring, atomsToUse=sorted_ring_atoms, canonical=False)
        ring_smiles = ring_smiles.replace('@', '')
        ring_smiles = re.sub(r'\[CH?\d?\]', 'C', ring_smiles)  
        
        ring_atom_indices = ','.join(map(str, sorted_ring_atoms))
        
        distances = get_topological_distances(mol_ring, sorted_ring_atoms)
        dist_str = ','.join(map(str, distances))
        
        chirality_str = get_chirality_info(mol_ring, sorted_ring_atoms)
        if chirality_str:
             ring_string = f"{ring_smiles}:{ring_atom_indices}|d:{dist_str}^s:{chirality_str}|{ring_smiles}:{ring_atom_indices}"
        else:
             ring_string = f"{ring_smiles}:{ring_atom_indices}|d:{dist_str}|{ring_smiles}:{ring_atom_indices}"

        carbon_environments.append(ring_string)

        
        aromatic_ring = all(mol_ring.GetAtomWithIdx(atom_idx).GetIsAromatic() for atom_idx in ring)
        if aromatic_ring:
            aromatic_atoms.update(ring_atoms)  

    
    fused_rings_list = find_fused_rings(rings)
    for fused_rings in fused_rings_list:
        sorted_fused_atoms = sorted(fused_rings)
        # Use canonical=False here as well
        fused_smiles = Chem.MolFragmentToSmiles(mol_ring, atomsToUse=sorted_fused_atoms, canonical=False)
        fused_smiles = fused_smiles.replace('@', '')
        fused_smiles = re.sub(r'\[CH?\d?\]', 'C', fused_smiles)  
        
        fused_atom_indices = ','.join(map(str, sorted_fused_atoms))
        
        fused_distances = get_topological_distances(mol_ring, sorted_fused_atoms)
        fused_dist_str = ','.join(map(str, fused_distances))

        chirality_str = get_chirality_info(mol_ring, sorted_fused_atoms)
        if chirality_str:
            carbon_environments.append(f"{fused_smiles}:{fused_atom_indices}|d:{fused_dist_str}^s:{chirality_str}|{fused_smiles}:{fused_atom_indices}")
        else:
            carbon_environments.append(f"{fused_smiles}:{fused_atom_indices}|d:{fused_dist_str}|{fused_smiles}:{fused_atom_indices}")

        
        aromatic_fused_ring = all(mol_ring.GetAtomWithIdx(atom_idx).GetIsAromatic() for atom_idx in fused_rings)
        if aromatic_fused_ring:
            aromatic_atoms.update(fused_rings) 
    

    # Step 2: Handle atom environment(Skip aromatic atoms)
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 6:
            atom_idx = atom.GetIdx()
            if atom_idx in aromatic_atoms:  # Skip aromatic atoms
                continue
            
            
            env_bond_indices = Chem.FindAtomEnvironmentOfRadiusN(mol, 1, atom_idx)
            if env_bond_indices:
                env = Chem.PathToSubmol(mol, env_bond_indices)
                AllChem.AssignStereochemistry(env, cleanIt=True, force=True)
                env_smiles_all = Chem.MolToSmiles(env, isomericSmiles=True) 
                env_smiles_all = env_smiles_all.replace('@', '')
                env_smiles_all = re.sub(r'\[CH?\d?\]', 'C', env_smiles_all)  
                
                env_atom_indices = sorted(set([atom_idx for bond_idx in env_bond_indices for atom_idx in (
                                mol.GetBondWithIdx(bond_idx).GetBeginAtomIdx(), mol.GetBondWithIdx(bond_idx).GetEndAtomIdx())]))
            
                env_atom_indices.remove(atom_idx)
                env_atom_indices.insert(0, atom_idx) 
                
                
                neighbors = [] 
                for neighbor in mol.GetAtomWithIdx(atom_idx).GetNeighbors():
                    
                    neighbor_idx = neighbor.GetIdx()
                    bond = mol.GetBondBetweenAtoms(atom_idx, neighbor_idx)
                    
                    # if neighbor.GetSymbol() != 'C' or bond.GetBondTypeAsDouble() != 1.0  or (neighbor.GetSymbol() != 'N' and not neighbor.IsInRing()): 
                    if neighbor.GetSymbol() != 'C' or bond.GetBondTypeAsDouble() != 1.0 : 
                        
                        if neighbor.GetSymbol() == 'C' and neighbor.IsInRing() and bond.GetBondTypeAsDouble() == 2.0:
                            neighbors.append(neighbor_idx)
                            continue
                        
                        
                        if neighbor.GetSymbol() == 'N' and bond.GetBondTypeAsDouble() == 2.0:
                            neighbors.append(neighbor_idx)
                            continue

                        if (neighbor.GetSymbol() not in ['N', 'S', 'P','C','O']) or \
                            (neighbor.GetSymbol() == 'N' and not neighbor.IsInRing()) or \
                            (neighbor.GetSymbol() == 'S' and not neighbor.IsInRing()) or \
                            (neighbor.GetSymbol() == 'P' and not neighbor.IsInRing()) or \
                            (neighbor.GetSymbol() == 'C' and not neighbor.IsInRing()) or \
                            (neighbor.GetSymbol() == 'O' and not neighbor.IsInRing()):
                            
                            if not (is_amide_c_bond(mol, atom_idx)):
                                # print(atom_idx)
                                if  (is_amide_n_bond(mol, atom_idx, neighbor_idx)):
                                    # print(neighbor_idx)
                                
                                    if neighbor.GetSymbol() == 'N':
                                        continue
                            if  (is_amide_o_bond(mol, atom_idx, neighbor_idx)):
                                # print(neighbor_idx)
                                if neighbor.GetSymbol() == 'O' and  is_amide_n_bond(mol, atom_idx, neighbor_idx):
                                    continue


                            if not (is_three_n_c_bond(mol, atom_idx)):
                                # print(atom_idx)
                                if (is_three_n_bond(mol, atom_idx, neighbor_idx)):
                                    # print(neighbor_idx)
                                    # if neighbor.GetSymbol() == 'N':
                                    if neighbor.GetSymbol() == 'N' and not is_amide_n_bond(mol, atom_idx, neighbor_idx):
                                        continue

                            if (double_bond_c(mol, atom_idx, neighbor_idx)):
                                if neighbor.GetSymbol() == 'O':
                                        continue

                            if not (is_s_c_bond(mol, atom_idx)):
                                # print(atom_idx)
                                if  (is_amide_n_bond(mol, atom_idx, neighbor_idx)): 
                                
                                    if neighbor.GetSymbol() == 'S':
                                        continue
                            if  (is_s_double_o_bond(mol, atom_idx, neighbor_idx)):      
                                if neighbor.GetSymbol() == 'S' :
                                 
                                    continue

                            neighbors.append(neighbor_idx)
            
                
                atoms_to_use = neighbors + [atom_idx]
                
                
                
                
                is_amide = is_amide_c_bond(mol, atom_idx)
                is_cnoc = is_cnoc_bond(mol, atom_idx)
                
                if is_amide or is_cnoc:
                    
                    n_has_extra_c = False
                    o_has_extra_c = False
                    
                    for neighbor_idx in neighbors:
                        neighbor_atom = mol.GetAtomWithIdx(neighbor_idx)
                        neighbor_symbol = neighbor_atom.GetSymbol()
                        
                        if neighbor_symbol in ['N', 'O']:
                            for nn in neighbor_atom.GetNeighbors():
                                
                                if nn.GetIdx() not in atoms_to_use and nn.GetSymbol() == 'C':
                                    if neighbor_symbol == 'N':
                                        n_has_extra_c = True
                                    else:
                                        o_has_extra_c = True
                    
                    
                    
                    
                    if is_cnoc:
                        extend_n = False
                        extend_o = True 
                    else:
                        extend_n = n_has_extra_c and not o_has_extra_c
                        extend_o = o_has_extra_c  
                    
                    for neighbor_idx in neighbors:
                        neighbor_atom = mol.GetAtomWithIdx(neighbor_idx)
                        neighbor_symbol = neighbor_atom.GetSymbol()
                        
                        if neighbor_symbol == 'N':
                             
                             for nn in neighbor_atom.GetNeighbors():
                                 nn_idx = nn.GetIdx()
                                 if nn_idx not in atoms_to_use:
                                     sym = nn.GetSymbol()
                                     
                                     if sym == 'O':
                                         atoms_to_use.append(nn_idx)
                                         if nn_idx not in neighbors:
                                             neighbors.append(nn_idx)
                                     
                                     elif sym == 'C' and extend_n:
                                         atoms_to_use.append(nn_idx)
                                         if nn_idx not in neighbors:
                                             neighbors.append(nn_idx)
                        
                        elif neighbor_symbol == 'O':
                             
                             for nn in neighbor_atom.GetNeighbors():
                                 nn_idx = nn.GetIdx()
                                 if nn_idx not in atoms_to_use:
                                     sym = nn.GetSymbol()
                                     if sym == 'C' and extend_o:
                                         atoms_to_use.append(nn_idx)
                                         if nn_idx not in neighbors:
                                             neighbors.append(nn_idx)
                    
                    # CNOCC logic: If is_cnoc, extend the C attached to O one more step
                    if is_cnoc:
                        # Iterate through current neighbors (which includes the C added via O)
                        # Avoid modifying list while iterating? neighbors.append handles fine usually but safer to use snapshot
                        current_neighbors = list(neighbors)
                        for neighbor_idx in current_neighbors:
                             neighbor_atom = mol.GetAtomWithIdx(neighbor_idx)
                             if neighbor_atom.GetSymbol() == 'C':
                                 # Check if connected to O and O is in atoms_to_use
                                 connected_to_o_in_env = False
                                 for nn in neighbor_atom.GetNeighbors():
                                     if nn.GetSymbol() == 'O' and nn.GetIdx() in atoms_to_use:
                                         connected_to_o_in_env = True
                                         break
                                 
                                 if connected_to_o_in_env:
                                     # Extend this C
                                     for nn in neighbor_atom.GetNeighbors():
                                         nn_idx = nn.GetIdx()
                                         # Typically extend to C? Or any? User implies "Add one more C".
                                         if nn_idx not in atoms_to_use and nn.GetSymbol() == 'C':
                                             atoms_to_use.append(nn_idx)
                                             if nn_idx not in neighbors:
                                                 neighbors.append(nn_idx)

                
                
                for neighbor_idx in list(neighbors):  
                    neighbor_atom = mol.GetAtomWithIdx(neighbor_idx)
                    if neighbor_atom.GetSymbol() == 'O':
                        for nn in neighbor_atom.GetNeighbors():
                            nn_idx = nn.GetIdx()
                            if nn_idx != atom_idx and nn_idx not in atoms_to_use and nn.GetSymbol() == 'C':
                                atoms_to_use.append(nn_idx)
                                if nn_idx not in neighbors:
                                    neighbors.append(nn_idx)

                
                has_double_bond = False
                for neighbor_idx in neighbors:
                    bond = mol.GetBondBetweenAtoms(atom_idx, neighbor_idx)
                    if bond is not None and bond.GetBondType() == Chem.BondType.DOUBLE:
                        has_double_bond = True
                        break
                
                is_cnoc_val = False
                
                if has_double_bond or len(atoms_to_use) > 2:
                    
                    
                    is_cnoc_val = is_cnoc_bond(mol, atom_idx)

                    
                    bonds_to_use = []
                    for i, idx1 in enumerate(atoms_to_use):
                        for idx2 in atoms_to_use[i+1:]:
                            bond = mol.GetBondBetweenAtoms(idx1, idx2)
                            if bond is not None:
                                bonds_to_use.append(bond.GetIdx())
                    env_smiles = Chem.MolFragmentToSmiles(mol, atomsToUse=atoms_to_use, bondsToUse=bonds_to_use, isomericSmiles=True, allHsExplicit=False, kekuleSmiles=False)
                    
                    if mol.GetAtomWithIdx(atom_idx).GetSymbol() == 'C':
                        return_env_smiles = env_smiles
                        env_smiles = re.sub(r'\[([SNP])@+\]', r'\1', env_smiles)
                        env_smiles = re.sub(r'\[([SNP])@+H?\]', r'\1', env_smiles)
                    env_smiles = env_smiles.replace('@', '')
                    
                    env_smiles = env_smiles.replace('/', '').replace('\\', '')
                    env_smiles = re.sub(r'\[CH?\d?\]', 'C', env_smiles)  
                else:
                    
                    submol = Chem.RWMol(mol)
                    atom_map = {}
                    for idx in atoms_to_use:
                        new_atom = submol.AddAtom(mol.GetAtomWithIdx(idx))
                        atom_map[idx] = new_atom
                    for idx in atoms_to_use:
                        for neighbor in mol.GetAtomWithIdx(idx).GetNeighbors():
                            if neighbor.GetIdx() in atom_map and idx < neighbor.GetIdx():
                                submol.AddBond(atom_map[idx], atom_map[neighbor.GetIdx()], mol.GetBondBetweenAtoms(idx, neighbor.GetIdx()).GetBondType())
                    env_smiles = Chem.MolFragmentToSmiles(submol, atomsToUse=list(atom_map.values()), isomericSmiles=True, allHsExplicit=False, kekuleSmiles=False)
                    
                    if mol.GetAtomWithIdx(atom_idx).GetSymbol() == 'C':
                        env_smiles = re.sub(r'\[([SNP])@+\]', r'\1', env_smiles)
                        env_smiles = re.sub(r'\[([SNP])@+H?\]', r'\1', env_smiles)
                    env_smiles = env_smiles.replace('@', '')
                    env_smiles = re.sub(r'\[CH?\d?\]', 'C', env_smiles)  
                
                
                

                
                
                

                
                all_indices = [atom_idx] + list(neighbors)
                distances = get_topological_distances(mol, all_indices)
                dist_str = ','.join(map(str, distances))
                
                bond_str = get_bond_info(mol, all_indices)
                chirality_str = get_chirality_info(mol, all_indices)

                
                info_part = f"d:{dist_str}"
                if bond_str:
                    info_part += f"^b:{bond_str}"
                if chirality_str:
                    info_part += f"^s:{chirality_str}"

                env_string = f"{env_smiles}:{atom_idx},{','.join(map(str, neighbors))}|{info_part}|{env_smiles_all}:{','.join(map(str, env_atom_indices))}"

                env_string = env_string.replace(',:', ':').replace(',|', '|') 
                
                carbon_environments.append(env_string)
   
    
    
    # unique_carbon_environments = list({env.split("|")[1].rsplit(":",1)[1]: env for env in carbon_environments}.values())
    def filter_subsmiles(carbon_environments):
        # Step 1: Parse entries
        parsed_entries = {}
        for entry in carbon_environments:
            subsmiles, numbers = entry.split("|")[0].rsplit(":", 1)
            num_list = set(map(int, numbers.split(",")))
            parsed_entries[entry] = num_list

        # Step 2: Remove duplicates, keeping the entry with the larger set
        unique_entries = {}
        for key, value in parsed_entries.items():
            is_unique = True
            keys_to_remove = []
            for unique_key, unique_value in unique_entries.items():
                if value.issubset(unique_value):
                    is_unique = False
                    break
                elif unique_value.issubset(value):
                    keys_to_remove.append(unique_key)
            if is_unique:
                unique_entries[key] = value
            for k in keys_to_remove:
                del unique_entries[k]
        return list(unique_entries.keys())
    unique_keys = filter_subsmiles(carbon_environments)

    def update_unique_keys(unique_keys, mol):
        """
        Update the unique_keys list by removing certain atom indices and replacing 'OC=O' with 'C=O'.
        """
        
        for idx, i in enumerate(unique_keys):
            
            parts = i.split('|')
            front_part = parts[0]  # SMILES:indices
            dist_part = parts[1] if len(parts) > 1 else ''  # d:distances
            back_part = parts[2] if len(parts) > 2 else ''  # full_smiles:full_indices
            
            o_id = front_part.split(":")[-1]
            group = front_part.split(":")[0]
            if group == 'OC=O' or group == 'O=CO':
                o_indices = list(map(int, o_id.split(',')))  

                new_indices = []
                for atom_idx in o_indices:
                    atom = mol.GetAtomWithIdx(atom_idx)
                    if atom.GetAtomicNum() == 8:  
                        has_double_bond = False
                        has_hydrogen = False
                        is_bridging_oxygen = False  

                        
                        for neighbor in atom.GetNeighbors():
                            bond = mol.GetBondBetweenAtoms(atom_idx, neighbor.GetIdx())
                            if bond.GetBondTypeAsDouble() == 2.0:  
                                has_double_bond = True
                            if neighbor.GetAtomicNum() == 1:  
                                has_hydrogen = True
                            
                            if neighbor.GetSymbol() not in ['C', 'H']:
                                is_bridging_oxygen = True

                        
                        
                        if has_double_bond or (has_hydrogen and not is_bridging_oxygen):
                            new_indices.append(atom_idx)
                        elif not is_bridging_oxygen:
                            
                            new_indices.append(atom_idx)
                    else:
                        new_indices.append(atom_idx)

                
                if new_indices != o_indices:
                    new_id = ','.join(map(str, new_indices))
                    modified_front_part = front_part.replace('OC=O', 'C=O').replace('O=CO', 'C=O').replace(o_id, new_id)
                    
                    if back_part:
                        modified_group = f"{modified_front_part}|{dist_part}|{back_part}"
                    else:
                        modified_group = f"{modified_front_part}|{dist_part}"

                    
                    unique_keys[idx] = modified_group

        return unique_keys
    
    updated_unique_keys = update_unique_keys(unique_keys, mol)
    
    return updated_unique_keys






def is_amide_bond(mol, atom_idx):
    """Check whether an atom participates in the sulfur-containing amide-like environment."""
    atom = mol.GetAtomWithIdx(atom_idx)
    atom_symbol = atom.GetSymbol()

    
    if atom_symbol == 'N':
        
        for neighbor in atom.GetNeighbors():
            
            if neighbor.GetSymbol() == 'C':
                for second_neighbor in neighbor.GetNeighbors():
                    if second_neighbor.GetSymbol() == 'O':
                        
                        bond = mol.GetBondBetweenAtoms(neighbor.GetIdx(), second_neighbor.GetIdx())
                        if bond and bond.GetBondType() == Chem.BondType.DOUBLE:
                            return True  

    
    elif atom_symbol == 'O' and not atom.IsInRing():
        
        for neighbor in atom.GetNeighbors():
            
            if neighbor.GetSymbol() == 'C':
                for second_neighbor in neighbor.GetNeighbors():
                    if second_neighbor.GetSymbol() == 'N' and not second_neighbor.IsInRing():
                        # print(f"{atom_idx} (O) is amide bond")
                        return True  

    return False  


def is_amide_s_bond(mol, atom_idx):
    """Check whether an atom participates in the sulfur-containing amide-like environment."""
    atom = mol.GetAtomWithIdx(atom_idx)
    atom_symbol = atom.GetSymbol()

    
    if atom_symbol == 'S':
        
        for neighbor in atom.GetNeighbors():
            
            if neighbor.GetSymbol() == 'C':
                for second_neighbor in neighbor.GetNeighbors():
                    if second_neighbor.GetSymbol() == 'O':
                        
                        bond = mol.GetBondBetweenAtoms(neighbor.GetIdx(), second_neighbor.GetIdx())
                        if bond and bond.GetBondType() == Chem.BondType.DOUBLE:
                            return True  

    return False


def is_cnoc_bond(mol, atom_idx):
    """Check the central or terminal carbon in a C-N-O-C environment."""
    atom = mol.GetAtomWithIdx(atom_idx)
    # print(f"Checking is_cnoc for {atom_idx} ({atom.GetSymbol()})")
    if atom.GetSymbol() != 'C':
        return False
        
    for neighbor in atom.GetNeighbors():
        # Case 1: C is attached to N (C-N-O-C)
        if neighbor.GetSymbol() == 'N':
            for n_neighbor in neighbor.GetNeighbors():
                if n_neighbor.GetSymbol() == 'O':
                    
                    for o_neighbor in n_neighbor.GetNeighbors():
                        if o_neighbor.GetIdx() != neighbor.GetIdx() and o_neighbor.GetSymbol() == 'C':
                             return True
                             
        # Case 2: C is attached to O (C-O-N-C)
        elif neighbor.GetSymbol() == 'O':
            # print(f"  Atom {atom_idx} has O neighbor {neighbor.GetIdx()}")
            for o_neighbor in neighbor.GetNeighbors():
                if o_neighbor.GetSymbol() == 'N':
                    # print(f"    O neighbor {neighbor.GetIdx()} has N neighbor {o_neighbor.GetIdx()}")
                    
                    for n_neighbor in o_neighbor.GetNeighbors():
                        # print(f"      N neighbor {o_neighbor.GetIdx()} has neighbor {n_neighbor.GetIdx()} ({n_neighbor.GetSymbol()})")
                        if n_neighbor.GetIdx() != neighbor.GetIdx() and n_neighbor.GetSymbol() == 'C':
                            # print(f"      MATCH: C-O-N-C found!")
                            return True
    return False



def is_tren_bond(mol, atom_idx):
    """Check for a non-ring nitrogen in the three-nitrogen environment used by AEFG."""
    atom = mol.GetAtomWithIdx(atom_idx)
    atom_symbol = atom.GetSymbol()

    
    if atom_symbol == 'N' and not atom.IsInRing():  
        for neighbor in atom.GetNeighbors():
            
            if neighbor.GetSymbol() == 'C':
                
                carbon_neighbors = neighbor.GetNeighbors()
                
                n_count = sum(
                    1
                    for second_neighbor in carbon_neighbors
                    if second_neighbor.GetSymbol() == 'N' and not second_neighbor.IsInRing()
                )

                
                if n_count == 3:
                    # print(f"Atom {atom_idx} (N) is part of a TREN bond (excluding ring N)")
                    return True

    return False 


def get_non_carbon_environment(mol, atom_idx):
    visited_atoms = set()
    env_atoms = set([atom_idx])
    ring_info = mol.GetRingInfo()
    
    def recurse(atom_idx):
        atom = mol.GetAtomWithIdx(atom_idx)
        visited_atoms.add(atom_idx)
        for neighbor in atom.GetNeighbors():
            neighbor_idx = neighbor.GetIdx()
            
            # if neighbor_idx in ring_info.AtomRings():
            #     env_atoms.add(neighbor_idx)
            #     continue
            if any(neighbor_idx in ring for ring in ring_info.AtomRings()): 
                env_atoms.add(neighbor_idx)
                continue
            if neighbor_idx not in visited_atoms:
                if neighbor.GetSymbol() == 'C':
                    env_atoms.add(neighbor_idx)
                
                else:
                    env_atoms.add(neighbor_idx)
                    recurse(neighbor_idx)
    
    recurse(atom_idx)
    

    
    env_bonds = set()
    for atom_idx in env_atoms:
        atom = mol.GetAtomWithIdx(atom_idx)
        for bond in atom.GetBonds():
            begin_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()
            if begin_idx in env_atoms and end_idx in env_atoms:
                env_bonds.add(bond.GetIdx())
    
    env = Chem.PathToSubmol(mol, list(env_bonds))
    AllChem.AssignStereochemistry(env, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    env_smiles = Chem.MolToSmiles(env, isomericSmiles=True)
    env_smiles = env_smiles.replace('@', '')
    
    env_smiles = env_smiles.replace('/', '').replace('\\', '')
    env_smiles = re.sub(r'\[CH?\d?\]', 'C', env_smiles)  
    
    

    env_atom_indices = sorted(env_atoms)
    env_atom_indices.remove(atom_idx)
    env_atom_indices.insert(0, atom_idx)
    
    
    distances = get_topological_distances(mol, env_atom_indices)
    dist_str = ','.join(map(str, distances))
    
    bond_str = get_bond_info(mol, env_atom_indices)
    chirality_str = get_chirality_info(mol, env_atom_indices)
    
    info_part = f"d:{dist_str}"
    if bond_str:
        info_part += f"^b:{bond_str}"
    if chirality_str:
        info_part += f"^s:{chirality_str}"
        
    env_string = f"{env_smiles}:{','.join(map(str, env_atom_indices))}|{info_part}"
    
    return env_string

def get_non_carbon_atom_environments(mol):
    non_carbon_environments = []
    aromatic_atoms = set()
    Chem.GetSymmSSSR(mol)  
    rings = mol.GetRingInfo().AtomRings()
    for ring in rings:
        ring_atoms = set(ring)
        aromatic_atoms.update(ring_atoms)
    
    for atom in mol.GetAtoms():
        atom_idx = atom.GetIdx()
        atom_symbol = atom.GetSymbol()

        if atom_symbol == 'C' or atom_idx in aromatic_atoms: 
            continue  

        
        
        if atom_symbol == 'N':
            
            has_nn_double_bond = False
            for neighbor in atom.GetNeighbors():
                if neighbor.GetSymbol() == 'N':
                    bond = mol.GetBondBetweenAtoms(atom_idx, neighbor.GetIdx())
                    if bond and bond.GetBondType() == Chem.BondType.DOUBLE:
                        has_nn_double_bond = True
                        break
            
            
            if not has_nn_double_bond and (is_amide_bond(mol, atom_idx) or is_tren_bond(mol, atom_idx)):
                continue  

        
        if atom_symbol == 'O' and is_amide_bond(mol, atom_idx):
            continue  

        if atom_symbol == 'S' and  is_amide_s_bond(mol, atom_idx):
            continue  
        
        env_string = get_non_carbon_environment(mol, atom_idx)
        non_carbon_environments.append(env_string)
    
    return set(non_carbon_environments)


def merge_environments(carbon_env, non_carbon_env):
    # First, filter out elements from carbon_env that have subsets in non_carbon_env
    filtered_carbon_env = set()
    for c_env in carbon_env:
        
        c_smiles_part = c_env.split('|')[0]  # SMILES:indices
        c_indices = set(c_smiles_part.split(':')[1].split(','))
        
        # Check for chirality
        has_chirality = '@' in c_smiles_part.split(':')[0]

        keep = True
        for nc_env in non_carbon_env:
            
            nc_smiles_part = nc_env.split('|')[0]
            nc_indices = set(nc_smiles_part.split(':')[1].split(','))
            
            if c_indices.issubset(nc_indices):
                
                if len(c_indices) < len(nc_indices):
                    keep = False
                    break
                
                else:
                    
                    if has_chirality:
                        continue
                    else:
                        keep = False
                        break
        
        if keep:
            filtered_carbon_env.add(c_env)
    
    # Then, filter out elements from non_carbon_env that have subsets in the remaining carbon_env
    filtered_non_carbon_env = []
    for nc_env in non_carbon_env:
        
        nc_smiles_part = nc_env.split('|')[0]
        nc_indices = set(nc_smiles_part.split(':')[1].split(','))
        
        keep = True
        for c_env in filtered_carbon_env:
            
            c_smiles_part = c_env.split('|')[0]
            c_indices = set(c_smiles_part.split(':')[1].split(','))
            if nc_indices.issubset(c_indices):
                keep = False
                break
        if keep:
            filtered_non_carbon_env.append(nc_env)
    
    # Finally, add the filtered non_carbon_env to the filtered_carbon_env
    merged_env = filtered_carbon_env.union(filtered_non_carbon_env)
    # First, create a dictionary with counts of each element in the set
    # merged_env = list(filter(lambda item: not(set(item.split("|")[0].split(":")[1].split(",")) & set(item.split("|")[1].split(":")[1].split(","))), merged_env))
    

    def merge_env_new(env_list):
        merged_env = set(env_list)
        for item in env_list:
            if "|" in item:
                nums1 = set(item.split("|")[0].split(":")[1].split(","))
                for x in merged_env.copy():
                    if "|" not in x:
                        nums2 = set(x.split(":")[1].split(","))
                        if nums1.issubset(nums2) and len(nums1) < len(nums2):
                            merged_env.discard(item)
                            break
        return merged_env
    
    
    def get_sort_key(item):
        
        
        if "|" in item:
            first_part = item.split("|")[0]  # SMILES:indices
            key_num = int(first_part.rsplit(":",1)[1].split(",")[0])
        else:
            key_num = int(item.rsplit(":",1)[1].split(",")[0])
        return key_num
    

    def filter_unique_elements(merged_env):

        unique_elements = {}

        for item in merged_env:
            
            
            if '|' in item:
                first_part = item.split('|')[0]  # SMILES:indices
                key, value = first_part.rsplit(':', 1)
            else:
                key, value = item.rsplit(':', 1)
            numbers = tuple(map(int, value.split(',')))
            sorted_numbers = tuple(sorted(numbers))

            if (key, sorted_numbers) not in unique_elements or min(numbers) < unique_elements[(key, sorted_numbers)]:
                unique_elements[(key, sorted_numbers)] = min(numbers)
                unique_elements[(key, sorted_numbers, 'original')] = item

        result = [unique_elements[k] for k in unique_elements if 'original' in k]
        return result
    
    
   
    def process_merged_env(env_list):
        
        
        parsed_env = []
        for entry in env_list:
            if '|' in entry:
                first_part, dist_part = entry.split('|', 1)
                smiles = first_part.split(":")[0]
                indices = list(map(int, first_part.split(":")[1].split(",")))
                parsed_env.append((smiles, indices, dist_part, entry))
            else:
                smiles = entry.split(":")[0]
                indices = list(map(int, entry.split(":")[1].split(",")))
                parsed_env.append((smiles, indices, None, entry))
        
        
        removed_indices = set()
        
        
        result = []

        for i, (smiles_a, indices_a, dist_a, orig_a) in enumerate(parsed_env):
            if i in removed_indices:
                continue  

            should_remove = False  

            
            for j, (smiles_b, indices_b, dist_b, orig_b) in enumerate(parsed_env):
                if i == j or j in removed_indices:
                    continue  

                
                if indices_a[0] in indices_b:
                    
                    remaining_indices_found = all(
                        any(idx in indices_c for k, (_, indices_c, _, _) in enumerate(parsed_env) if k != i and k not in removed_indices)
                        for idx in indices_a[1:]
                    )
                    if remaining_indices_found:
                        
                        
                        if any(x in smiles_a for x in ['=', '#', '/', '\\', '@']) or '^s' in orig_a:
                            continue
                            
                        should_remove = True
                        removed_indices.add(i)  
                        break

            if not should_remove:
                
                result.append(orig_a)

        return result


    
    merged_env_new = merge_env_new(merged_env)
    merged_env_new = sorted(merged_env_new, key=get_sort_key)
    
    def simplify_env(item):
        if "|" in item:
            parts = item.split("|")
            if len(parts) >= 2:
                
                return f"{parts[0]}|{parts[1]}"
            return parts[0]
        return item
    merged_env_new = [simplify_env(item) for item in merged_env_new]
    merged_env_new = filter_unique_elements(merged_env_new)
    # print(merged_env_new)
    processed_env = process_merged_env(merged_env_new)

    return processed_env



def get_bond_info(mol, atom_indices):
    """Serialize non-ring double and triple bonds within the selected atom set.

    Entries contain atom1, atom2, bond type and stereo type. Bond types are
    2 (double) and 3 (triple); stereo codes are 4 (none), 5 (Z) and 6 (E)."""
    bond_info_list = []
    atom_indices_set = set(atom_indices)
    
    
    
    for idx in atom_indices:
        atom = mol.GetAtomWithIdx(idx)
        for bond in atom.GetBonds():
            neighbor_idx = bond.GetOtherAtomIdx(idx)
            
            
            if neighbor_idx in atom_indices_set and idx < neighbor_idx:
                
                if bond.IsInRing():
                   continue
                   
                bond_type = bond.GetBondType()
                b_type_val = 0
                stereo_val = 4 # Default 4 (None)
                
                if bond_type == Chem.BondType.DOUBLE:
                    b_type_val = 2
                    stereo = bond.GetStereo()
                    if stereo == Chem.BondStereo.STEREOZ:
                        stereo_val = 5
                    elif stereo == Chem.BondStereo.STEREOE:
                        stereo_val = 6
                elif bond_type == Chem.BondType.TRIPLE:
                    b_type_val = 3
                    # Triple bonds don't have cis/trans, so keep 4
                
                if b_type_val > 0:
                    bond_info_list.append(f"{idx},{neighbor_idx},{b_type_val},{stereo_val}")
                    
    return ','.join(bond_info_list)

def get_atom_env_for_rxn(rxn_smiles):
    """Return annotated AEFG tokens for reactants and products in input order."""

    rea = rxn_smiles.split('>>')[0].split('.')
    pro = rxn_smiles.split('>>')[1].split('.')

    r_atom_env = []
    
    SPECIAL_MOLECULES = ['CNC(=O)O', 'COC(N)=O', 'NC(=O)O', 'OC(=O)N', 'NC(O)=O', 'OC(N)=O']
    
    for r in rea:
        r_mol = Chem.MolFromSmiles(r)
        smiles = Chem.MolToSmiles(r_mol, isomericSmiles=True)
        r_mol = Chem.MolFromSmiles(smiles) 

        if r_mol is None: continue
        
        
        AllChem.AssignStereochemistry(r_mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
        
        
        canonical_smiles = Chem.MolToSmiles(r_mol)
        if canonical_smiles in SPECIAL_MOLECULES:
            
            all_indices = list(range(r_mol.GetNumAtoms()))
            distances = get_topological_distances(r_mol, all_indices)
            indices_str = ','.join(map(str, all_indices))
            dist_str = ','.join(map(str, distances))
            
            chirality_str = get_chirality_info(r_mol, all_indices)
            if chirality_str:
                env_str = f"{canonical_smiles}:{indices_str}|d:{dist_str}^s:{chirality_str}"
            else:
                env_str = f"{canonical_smiles}:{indices_str}|d:{dist_str}"
            
            
            env_str = env_str.replace('@', '')
            env_str = re.sub(r'\[CH?\d?\]', 'C', env_str)
            
            r_atom_env.append(env_str)
        else:
            
            carbon_env = get_carbon_environments(r_mol)
            non_carbon_env = get_non_carbon_atom_environments(r_mol)
            atom_env = merge_environments(carbon_env, non_carbon_env)
         
            if atom_env:
                
                atom_env = [x for x in atom_env if x.split(':')[0]]
            
            if atom_env:
                
                r_atom_env.extend(atom_env)
            else:         
                
                all_indices = list(range(r_mol.GetNumAtoms()))
                distances = get_topological_distances(r_mol, all_indices)
                indices_str = ','.join(map(str, all_indices))
                dist_str = ','.join(map(str, distances))
            
                smiles = Chem.MolToSmiles(r_mol, isomericSmiles=True)
                smiles = smiles.replace('@', '')
                smiles = re.sub(r'\[CH?\d?\]', 'C', smiles)
                env_str = f"{smiles}:{indices_str}|d:{dist_str}"
            
                r_atom_env.append(env_str)
        r_atom_env.append('.')
    
    
    if r_atom_env:
        r_atom_env.pop()

    p_atom_env = []
    for p in pro:
        p_mol = Chem.MolFromSmiles(p)
        smiles = Chem.MolToSmiles(p_mol, isomericSmiles=True)
        p_mol = Chem.MolFromSmiles(smiles) 
        if p_mol is None: continue
        
        
        AllChem.AssignStereochemistry(p_mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
        
        canonical_smiles = Chem.MolToSmiles(p_mol)
        
            
        if canonical_smiles in SPECIAL_MOLECULES:
            
            all_indices = list(range(p_mol.GetNumAtoms()))
            distances = get_topological_distances(p_mol, all_indices)
            indices_str = ','.join(map(str, all_indices))
            dist_str = ','.join(map(str, distances))
            
            chirality_str = get_chirality_info(p_mol, all_indices)
            if chirality_str:
                env_str = f"{canonical_smiles}:{indices_str}|d:{dist_str}^s:{chirality_str}"
            else:
                env_str = f"{canonical_smiles}:{indices_str}|d:{dist_str}"
            
            
            env_str = env_str.replace('@', '')
            env_str = re.sub(r'\[CH?\d?\]', 'C', env_str)
            
            p_atom_env.append(env_str)
            
        else:
            
            carbon_env = get_carbon_environments(p_mol)
            non_carbon_env = get_non_carbon_atom_environments(p_mol)
            atom_env = merge_environments(carbon_env, non_carbon_env)
            
            if atom_env:
                
                atom_env = [x for x in atom_env if x.split(':')[0]]

            if atom_env:
                
                p_atom_env.extend(atom_env)
            else:
                
                all_indices = list(range(p_mol.GetNumAtoms()))
                distances = get_topological_distances(p_mol, all_indices)
                indices_str = ','.join(map(str, all_indices))
                dist_str = ','.join(map(str, distances))
                
                smiles = Chem.MolToSmiles(p_mol, isomericSmiles=True)
                smiles = smiles.replace('@', '')
                smiles = re.sub(r'\[CH?\d?\]', 'C', smiles)
                env_str = f"{smiles}:{indices_str}|d:{dist_str}"
                
                p_atom_env.append(env_str)
        p_atom_env.append('.')
    
    if p_atom_env:
        p_atom_env.pop()

    
    r_atom_env.extend(['>>'])
    r_atom_env.extend(p_atom_env)
    return r_atom_env


def get_atom_env_for_compound(compound_smiles):
    """Return annotated AEFG tokens for a compound, including disconnected components."""
    compounds = compound_smiles.split('.')
    compound_atom_env = []
    SPECIAL_MOLECULES = ['CNC(=O)O', 'COC(N)=O','NC(=O)O', 'OC(=O)N', 'NC(O)=O', 'OC(N)=O'] 
    
    for smi in compounds:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
            
        
        AllChem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
        
        canonical_smiles = Chem.MolToSmiles(mol)
        if canonical_smiles in SPECIAL_MOLECULES:
            all_indices = list(range(mol.GetNumAtoms()))
            distances = get_topological_distances(mol, all_indices)
            indices_str = ','.join(map(str, all_indices))
            dist_str = ','.join(map(str, distances))
            
            chirality_str = get_chirality_info(mol, all_indices)
            if chirality_str:
                env_str = f"{canonical_smiles}:{indices_str}|d:{dist_str}^s:{chirality_str}"
            else:
                env_str = f"{canonical_smiles}:{indices_str}|d:{dist_str}"
            
            
            env_str = env_str.replace('@', '')
            env_str = re.sub(r'\[CH?\d?\]', 'C', env_str)
            
            compound_atom_env.append(env_str)
        else:
            carbon_env = get_carbon_environments(mol)
            non_carbon_env = get_non_carbon_atom_environments(mol)
            atom_env = merge_environments(carbon_env, non_carbon_env)
            
            if atom_env:
                atom_env = [x for x in atom_env if x.split(':')[0]]
            
            if atom_env:
                compound_atom_env.extend(atom_env)
            else:
                all_indices = list(range(mol.GetNumAtoms()))
                distances = get_topological_distances(mol, all_indices)
                indices_str = ','.join(map(str, all_indices))
                dist_str = ','.join(map(str, distances))
                
                smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
                smiles = smiles.replace('@', '')  
                smiles = re.sub(r'\[CH?\d?\]', 'C', smiles)
                env_str = f"{smiles}:{indices_str}|d:{dist_str}"
                compound_atom_env.append(env_str)
        compound_atom_env.append('.')
        
    if compound_atom_env:
        compound_atom_env.pop()
    return compound_atom_env


if __name__ == "__main__":
  
    rxn_smlies= 'N[C@@H](CC(=O)O)C(=O)O.O=C(O)CCC(=O)C(=O)O>>N[C@H](CCC(=O)O)C(=O)O.O=C(O)CC(=O)C(=O)O'
    rxn_fp = get_atom_env_for_rxn(rxn_smlies)
    print(rxn_fp)

    rxn_smlies1 = 'CN[C@@H](C)C(=O)c1ccccc1>>CC'
    print(get_atom_env_for_rxn(rxn_smlies1)) 

    print("\nTesting get_atom_env_for_compound:")
    molecule = 'C[C@H]1CC[C@@H](O)CC1.CNC(=O)O'
    print(get_atom_env_for_compound(molecule))
    rxn_smlies2 = 'O=C(O)/C=C\C=C(\O)C(=O)O>>CCCCCC'
    print(get_atom_env_for_rxn(rxn_smlies2))

    rxn_smlies3 = 'O=C(O)/C=C/c1cccnc1>>CCC=C'
    print(get_atom_env_for_rxn(rxn_smlies3))

    rxn_smlies4= 'O=C(O)/C=C/c1ccncc1>>CCC=C'
    print(get_atom_env_for_rxn(rxn_smlies4))

    rxn_smlies5 = 'O=C(O)/C=C\C=C(\O)C(=O)O>>N'
    print(get_atom_env_for_rxn(rxn_smlies5))

    rxn_smlies6 = 'O=C(O)/C=C\C=C(\O)C(=O)O>>C'
    print(get_atom_env_for_rxn(rxn_smlies6))

    rxn_smlies7 = 'CC1=C/C(=C(/Cl)C(=O)O)OC1=O>>N'
    print(get_atom_env_for_rxn(rxn_smlies7))    
    

    rxn_smiles8 = 'C=CC(=C)CC(=O)C=C(C)C.NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1.[H+]>>C=CC(=C)C[C@@H](O)C=C(C)C.NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1'
    print(get_atom_env_for_rxn(rxn_smiles8)) 


    rxn_smlies9 = 'CCCC(=O)CC(=O)C(=O)O>>CCC=C'
    print(get_atom_env_for_rxn(rxn_smlies9))    

    rxn_smlies10 = 'CC(C)C(=O)CC(=O)C(=O)O>>O'
    print(get_atom_env_for_rxn(rxn_smlies10))
    
    rxn_smlies11 = 'CC[C@H](C)/C=N/O>>[Mg]'
    print(get_atom_env_for_rxn(rxn_smlies11)) 

    rxn_smlies12 = 'CC[C@H](C)/C=N\O>>[Mg]'
    print(get_atom_env_for_rxn(rxn_smlies12))

    rxn_smlies13 = 'C=CC[S@](=O)C[C@H](N)C(=O)O>>N'
    print(get_atom_env_for_rxn(rxn_smlies13)) 

    rxn_smlies14 = 'O=C(O)[C@]1(O)C[C@@H](O)[C@@H](O)[C@H](O)C1>>N'
    print(get_atom_env_for_rxn(rxn_smlies14)) 

    rxn_smlies15 = 'O=C(O)[C@]1(O)C[C@@H](O)[C@H](O)[C@H](O)C1>>N'
    print(get_atom_env_for_rxn(rxn_smlies15)) 

    rxn_smlies16 = 'C[C@H]1CC[C@@H](O)CC1>>N'
    print(get_atom_env_for_rxn(rxn_smlies16)) 

    rxn_smlies17 = 'C[C@H]1CC[C@H](O)CC1>>OO'
    print(get_atom_env_for_rxn(rxn_smlies17))
    
    rxn_smlies18 = 'O=C1C[C@@H]2OC(=O)C(Cl)C2O1>>CC'
    print(get_atom_env_for_rxn(rxn_smlies18)) 
    
    rxn_smlies19 = 'C[C@@H]1CC[C@@]2(OC1)O[C@H]1C[C@H]3[C@@H]4CC[C@H]5C[C@@H](O)CC[C@]5(C)[C@H]4CC[C@]3(C)[C@H]1[C@@H]2C>>CC'
    print(get_atom_env_for_rxn(rxn_smlies19)) 


    rxn_smlies20 = 'CNC(=O)O>>COC(N)=O'
    print(get_atom_env_for_rxn(rxn_smlies20)) 

    c_smlies1 = 'CNC(=O)O'
    print(get_atom_env_for_compound(c_smlies1)) 

    c_smlies2 = 'C'
    print(get_atom_env_for_compound(c_smlies2)) 

    c_smlies3 = 'CCOCC~[H-]'
    print(get_atom_env_for_compound(c_smlies3))

    c_smlies4 = 'CCOCC'
    print(get_atom_env_for_compound(c_smlies4))  

    c_smlies5 = 'CO/C=C(/OC)O[Si](C)(C)C'
    print(get_atom_env_for_compound(c_smlies5)) 

    c_smlies6 = 'COC=COC'
    print(get_atom_env_for_compound(c_smlies6)) 

    c_smlies7 = 'C[Si](C)(Cl)C=C[Si](C)(C)Cl'
    print(get_atom_env_for_compound(c_smlies7))

    c_smlies8 = 'CCOC(=O)N=NC(=O)OCC'
    print(get_atom_env_for_compound(c_smlies8))
    c_smlies9 = 'CCOC(=O)/N=N/C(=O)OCC'
    print(get_atom_env_for_compound(c_smlies9))

    c_smlies10 = 'N#Cc1ccoc1N'
    print(get_atom_env_for_compound(c_smlies10))

    c_smlies11 = 'Sc1nc2ccccc2o1'
    print(get_atom_env_for_compound(c_smlies11))

    c_smlies12 = 'Nc1nc2ccccc2o1'
    print(get_atom_env_for_compound(c_smlies12))

    c_smlies13 = 'Sc1ncco1'
    print(get_atom_env_for_compound(c_smlies13))

    c_smlies14 = 'NC(=O)Oc1ccccc1'
    print(get_atom_env_for_compound(c_smlies14))

    c_smiles15 = 'CCCCCOC(N)=O'
    print(get_atom_env_for_compound(c_smiles15))

    c_smiles16 = 'CCCCCNC(=O)O'
    print(get_atom_env_for_compound(c_smiles16))

    c_smiles17 = 'CCCCCNC(=O)OC'
    print(get_atom_env_for_compound(c_smiles17))

    c_smiles18 = 'CC(C)(C)OC(=O)NCCBr'
    print(get_atom_env_for_compound(c_smiles18))

    c_smiles19 = 'CC(C)(C)NC(=O)OCCBr'
    print(get_atom_env_for_compound(c_smiles19))

    c_smiles20 = 'CCONCc1ccccc1'
    print(get_atom_env_for_compound(c_smiles20))
    
    c_smiles21 = 'CCNOCc1ccccc1'
    print(get_atom_env_for_compound(c_smiles21))

    c_smiles22 = 'C=CC(=O)NCOC'
    print(get_atom_env_for_compound(c_smiles22))

    c_smiles22 = 'C=CC(=O)NCCO'
    print(get_atom_env_for_compound(c_smiles22))
    # OC(CCC(C(O)=O)=O)=O.C1=CC(=CC=C1C[C@@H](C(=O)O)N)O>>C(CC(=O)O)[C@@H](C(=O)O)N.OC(C(CC2=CC=C(O)C=C2)=O)=O

    rxn_smlies19 = 'OC(CCC(C(O)=O)=O)=O.C1=CC(=CC=C1C[C@@H](C(=O)O)N)O>>C(CC(=O)O)[C@@H](C(=O)O)N.OC(C(CC2=CC=C(O)C=C2)=O)=O'
    print(get_atom_env_for_rxn(rxn_smlies19)) 
    rxn_smlies20 = 'C(=O)OP(=O)(O)O>>CC'
    print(get_atom_env_for_rxn(rxn_smlies20)) 
    rxn_smlies15 = 'O=C(O)[C@]1(O)C[C@@H](O)[C@H](O)[C@H](O)C1>>N'
    print(get_atom_env_for_rxn(rxn_smlies15)) 





    
    
    

  



    

    

    

# ['C:0|d:0', 'C1=CCOC1:1,2,3,9,10|d:1,2,3,3,2', 'C=O:11,10|d:3,2', 'C=C/Cl:4,3,5|d:4,3,5', 'O=CO:6,7,8|d:5,6,6', '>>', 'CC:0,1|d:0,1']
# ['C:0|d:0', 'C1=CCOC1:1,2,3,9,10|d:1,2,3,3,2', 'C=O:11,10|d:3,2', 'C=C/Cl:4,3,5|d:4,3,5', 'O=CO:6,7,8|d:5,6,6', '>>', 'N:0|d:0']
