# Portions adapted from RXNFP.
# Source: https://github.com/rxn4chemistry/rxnfp/blob/master/rxnfp/tokenization.py
# Copyright 2020 RXN4Chemistry team / University of Bern
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


__all__ = ['get_default_tokenizer','SmilesTokenizer', 'FunctionGroupTokenizer', 'SmilesTokenizerWithAtomIndex']


import collections
import logging
import os
import re
import numpy as np
from rdkit import Chem

import torch

from typing import List, Dict, Any, Tuple, Optional
from transformers import BatchEncoding
from transformers import BertTokenizer

from .fg import get_atom_env_for_rxn


#export
class FunctionGroupTokenizer:
    """Run function group tokenization"""
    def __init__(self) -> None:
        pass

    def tokenize(self, text: str) -> List[str]:
        """Function group tokenization (original, without atom indices).
        Args:
            text: Text to tokenize.
        Returns:
            Extracted tokens (functional group SMILES only).
        """
        raw_tokens = get_atom_env_for_rxn(text)
        # Strip atom indices if present
        tokens = []
        for token in raw_tokens:
            if ':' in token and token not in ['.', '>>']:
                fg = token.rsplit(':', 1)[0]  # Get functional group SMILES
                tokens.append(fg)
            else:
                tokens.append(token)
        return tokens
    
    def tokenize_with_atom_indices(self, text: str) -> Tuple[List[str], List[List[int]]]:
        """Function group tokenization with atom indices.
        Args:
            text: Text to tokenize (reaction SMILES).
        Returns:
            Tuple of (tokens, atom_indices_list) where:
            - tokens: List of functional group SMILES
            - atom_indices_list: List of atom index lists for each token
        """
        tokens, atom_indices, _, _, _ = self.tokenize_with_atom_indices_and_distances(text)
        return tokens, atom_indices
    
    def tokenize_with_atom_indices_and_distances(self, text: str) -> Tuple[List[str], List[List[int]], List[List[int]], List[List[Tuple[int, int]]], List[List[Tuple[int, int, int, int]]]]:
        """Function group tokenization with atom indices, distances, chirality and bond info.
        
        Parses tokens in format: 'SMILES:indices|d:distances^s:chirality^b:bonds'
        Example: 'C1CC2OCCC2O1:1,2,3,4,5,7,9,10|d:1,2,3,4,5,4,3,2^s:3,3' 
                 -> ('C1CC2OCCC2O1', [1,2,...], [1,2,...], [(3,3)], [])
        Example: 'C=O:1,0|d:1,0^b:0,1,2,4'
                 -> ('C=O', [1,0], [1,0], [], [(0,1,2,4)])
        
        Args:
            text: Text to tokenize (reaction SMILES).
        Returns:
            Tuple of (tokens, atom_indices_list, distances_list, chiralities_list, bonds_list) where:
            - tokens: List of functional group SMILES
            - atom_indices_list: List of atom index lists for each token
            - distances_list: List of distance lists for each token
            - chiralities_list: List of chirality tuples (atom_idx, chirality_type) for each token
                               chirality_type: 2=R, 3=S
            - bonds_list: List of bond tuples (atom1, atom2, bond_type, stereo_type) for each token
                         bond_type: 2=double, 3=triple
                         stereo_type: 4=none, 5=Z/cis, 6=E/trans
        """
        if '|d:' in text:
            # If the text already contains the index format, it's likely pre-tokenized
            # Format is usually: "TOKEN:indices|d:dist . >> TOKEN:indices|d:dist"
            raw_tokens = text.split(' ')
        else:
            raw_tokens = get_atom_env_for_rxn(text)  # ['CN:0,1|d:0,1|...', '.', 'O=CO:3,4,5|d:3,4,5|...', '>>', ...]
        tokens = []
        atom_indices = []
        distances = []
        chiralities = []
        bonds = []
        
        for token in raw_tokens:
            if token in ['.', '>>']:
                # Special tokens have no atom indices, distances, chirality or bonds
                tokens.append(token)
                atom_indices.append([])
                distances.append([])
                chiralities.append([])
                bonds.append([])
            elif '|d:' in token:
                # New format with distances and possibly chirality/bonds
                # Format: 'SMILES:indices|d:distances^s:chiral_idx,chiral_type^b:a1,a2,btype,stereo'
                
                # First split by ^s: and ^b: to separate chirality and bond info
                main_part = token
                chirality_list = []
                bond_list = []
                
                # Parse chirality info (^s:)
                if '^s:' in main_part:
                    parts = main_part.split('^s:')
                    main_part = parts[0]
                    for chiral_part in parts[1:]:
                        # chiral_part may contain ^b: info, so split again
                        if '^b:' in chiral_part:
                            chiral_str, rest = chiral_part.split('^b:', 1)
                        else:
                            chiral_str = chiral_part
                            rest = None
                        
                        # Parse chirality: format is "atom_idx,chirality_type" (can be multiple pairs)
                        chiral_str = chiral_str.strip()
                        if chiral_str:
                            chiral_values = chiral_str.split(',')
                            # Parse pairs: idx1,type1,idx2,type2,... or just idx,type
                            for i in range(0, len(chiral_values) - 1, 2):
                                try:
                                    atom_idx = int(chiral_values[i])
                                    chiral_type = int(chiral_values[i + 1])
                                    chirality_list.append((atom_idx, chiral_type))
                                except (ValueError, IndexError):
                                    pass
                        
                        # If there was ^b: after this ^s:, parse it
                        if rest:
                            bond_str = rest.strip()
                            if '^s:' in bond_str:
                                bond_str = bond_str.split('^s:')[0]
                            bond_str = bond_str.strip()
                            if bond_str:
                                bond_values = bond_str.split(',')
                                # Parse bond: atom1,atom2,bond_type,stereo_type
                                for i in range(0, len(bond_values) - 3, 4):
                                    try:
                                        a1 = int(bond_values[i])
                                        a2 = int(bond_values[i + 1])
                                        btype = int(bond_values[i + 2])
                                        stereo = int(bond_values[i + 3])
                                        bond_list.append((a1, a2, btype, stereo))
                                    except (ValueError, IndexError):
                                        pass
                
                # Parse bond info (^b:) that are not after ^s:
                if '^b:' in main_part:
                    parts = main_part.split('^b:')
                    main_part = parts[0]
                    for bond_part in parts[1:]:
                        # bond_part may contain ^s: info, so split again
                        if '^s:' in bond_part:
                            bond_str = bond_part.split('^s:')[0]
                        else:
                            bond_str = bond_part
                        
                        bond_str = bond_str.strip()
                        if bond_str:
                            bond_values = bond_str.split(',')
                            # Parse bond: atom1,atom2,bond_type,stereo_type
                            for i in range(0, len(bond_values) - 3, 4):
                                try:
                                    a1 = int(bond_values[i])
                                    a2 = int(bond_values[i + 1])
                                    btype = int(bond_values[i + 2])
                                    stereo = int(bond_values[i + 3])
                                    bond_list.append((a1, a2, btype, stereo))
                                except (ValueError, IndexError):
                                    pass
                
                # Now parse main_part which should be 'SMILES:indices|d:distances'
                parts = main_part.split('|')
                # First part: SMILES:indices
                smiles_part = parts[0]
                if ':' in smiles_part:
                    fg, indices_str = smiles_part.rsplit(':', 1)
                    tokens.append(fg)
                    try:
                        indices = [int(i) for i in indices_str.split(',') if i]
                    except ValueError:
                        indices = []
                    atom_indices.append(indices)
                else:
                    tokens.append(smiles_part)
                    atom_indices.append([])
                
                # Second part: d:distances
                dist_list = []
                for p in parts[1:]:
                    if p.startswith('d:'):
                        dist_str = p[2:]  # Remove 'd:' prefix
                        try:
                            dist_list = [int(d) for d in dist_str.split(',') if d]
                        except ValueError:
                            dist_list = []
                        break
                distances.append(dist_list)
                chiralities.append(chirality_list)
                bonds.append(bond_list)
                
            elif ':' in token:
                # Old format without distances: 'SMILES:indices'
                fg, indices_str = token.rsplit(':', 1)
                tokens.append(fg)
                try:
                    indices = [int(i) for i in indices_str.split(',') if i]
                except ValueError:
                    indices = []
                atom_indices.append(indices)
                distances.append([])  # Empty distances for old format
                chiralities.append([])
                bonds.append([])
            else:
                # Plain token without indices
                tokens.append(token)
                atom_indices.append([])
                distances.append([])
                chiralities.append([])
                bonds.append([])
                
        return tokens, atom_indices, distances, chiralities, bonds


class SmilesTokenizer(BertTokenizer):
    """
    Constructs a SmilesBertTokenizer.
    Args:
        vocab_file: vocabulary file containing tokens.
        unk_token: unknown token. Defaults to "[UNK]".
        sep_token: separator token. Defaults to "[SEP]".
        pad_token: pad token. Defaults to "[PAD]".
        cls_token: cls token. Defaults to "[CLS]".
        mask_token: mask token. Defaults to "[MASK]".
        do_lower_case: Whether to lower case the input. Defaults to False.
        force_no_cuda: Whether to force no CUDA. Defaults to False.
        **kwargs: Additional keyword arguments passed to BertTokenizer.
    """
    def __init__(
        self,
        vocab_file: str,
        unk_token: str = "[UNK]",
        sep_token: str = "[SEP]",
        pad_token: str = "[PAD]",
        cls_token: str = "[CLS]",
        mask_token: str = "[MASK]",
        do_lower_case: bool = False,
        force_no_cuda: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            vocab_file=vocab_file,
            unk_token=unk_token,
            sep_token=sep_token,
            pad_token=pad_token,
            cls_token=cls_token,
            mask_token=mask_token,
            do_lower_case=do_lower_case,
            **kwargs,
        )
        # Define tokenization utilities
        self.tokenizer = FunctionGroupTokenizer()


    def _tokenize(self, text: str) -> List[str]:
        """Tokenize a text representing an enzymatic reaction with AA sequence information.
        Args:
            text: Text to tokenize.
        Returns:
            Extracted tokens.
        """
        return self.tokenizer.tokenize(text)


class SmilesTokenizerWithAtomIndex(BertTokenizer):
    """
    Extended SmilesTokenizer that also extracts and stores atom indices, distances, chirality and bond info.
    
    This tokenizer parses input like 'CN:0,1|d:0,1^s:0,2^b:0,1,2,4' into:
    - Token: 'CN' (used for vocabulary lookup)
    - Atom indices: [0, 1] (positions of atoms in the molecule)
    - Distances: [0, 1] (topological distances to reference atom)
    - Chiralities: [(0, 2)] (atom index 0 has R chirality)
    - Bonds: [(0, 1, 2, 4)] (bond between atoms 0 and 1, double bond, no stereo)
    """
    
    def __init__(
        self,
        vocab_file: str,
        max_atom_idx: int = 560,  
        max_distance: int = 360,  
        max_indices_per_token: int = 90,
        max_chiralities_per_token: int = 45,
        max_bonds_per_token: int = 25,
        max_chirality_type: int = 4,  # 0=padding, 1=none, 2=R, 3=S
        max_bond_type: int = 4,  # 0=padding, 1=none, 2=double, 3=triple
        max_stereo_type: int = 7,  # 0=padding, 4=none, 5=Z, 6=E
        unk_token: str = "[UNK]",
        sep_token: str = "[SEP]",
        pad_token: str = "[PAD]",
        cls_token: str = "[CLS]",
        mask_token: str = "[MASK]",
        do_lower_case: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            vocab_file=vocab_file,
            unk_token=unk_token,
            sep_token=sep_token,
            pad_token=pad_token,
            cls_token=cls_token,
            mask_token=mask_token,
            do_lower_case=do_lower_case,
            **kwargs,
        )
        self.tokenizer = FunctionGroupTokenizer()
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance
        self.max_indices_per_token = max_indices_per_token
        self.max_chiralities_per_token = max_chiralities_per_token
        self.max_bonds_per_token = max_bonds_per_token
        self.max_chirality_type = max_chirality_type
        self.max_bond_type = max_bond_type
        self.max_stereo_type = max_stereo_type
        
        # Temporary storage for atom indices, distances, chiralities and bonds during tokenization
        self._current_atom_indices: Optional[List[List[int]]] = None
        self._current_distances: Optional[List[List[int]]] = None
        self._current_chiralities: Optional[List[List[Tuple[int, int]]]] = None
        self._current_bonds: Optional[List[List[Tuple[int, int, int, int]]]] = None
        
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize and extract atom indices, distances, chiralities and bonds.
        
        Stores atom indices in self._current_atom_indices,
        distances in self._current_distances,
        chiralities in self._current_chiralities,
        bonds in self._current_bonds for later retrieval.
        """
        tokens, atom_indices, distances, chiralities, bonds = self.tokenizer.tokenize_with_atom_indices_and_distances(text)
        self._current_atom_indices = atom_indices
        self._current_distances = distances
        self._current_chiralities = chiralities
        self._current_bonds = bonds
        return tokens
    
    def encode_with_atom_indices(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: Optional[str] = "pt",
    ) -> Dict[str, Any]:
        """Backward compatible method - calls encode_with_atom_indices_and_distances."""
        return self.encode_with_atom_indices_and_distances(
            text, add_special_tokens, max_length, padding, truncation, return_tensors
        )
    
    def encode_with_atom_indices_and_distances(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: Optional[str] = "pt",
    ) -> Dict[str, Any]:
        """
        Encode text and return token IDs, atom indices, distances, chiralities and bonds.
        
        Args:
            text: Input reaction SMILES
            add_special_tokens: Add [CLS] and [SEP] tokens
            max_length: Maximum sequence length
            padding: Padding strategy
            truncation: Whether to truncate
            return_tensors: Return format ("pt" for PyTorch tensors)
            
        Returns:
            Dictionary with:
            - input_ids: Token IDs
            - attention_mask: Attention mask
            - atom_indices: Atom indices tensor (batch, seq_len, max_indices_per_token)
            - atom_mask: Valid atom index mask
            - distances: Distance tensor (batch, seq_len, max_indices_per_token)
            - distance_mask: Valid distance mask
            - chirality_atom_indices: Chiral atom indices (batch, seq_len, max_chiralities_per_token)
            - chirality_types: Chirality types 2=R, 3=S (batch, seq_len, max_chiralities_per_token)
            - chirality_mask: Valid chirality mask
            - bond_atom1_indices: Bond atom1 indices (batch, seq_len, max_bonds_per_token)
            - bond_atom2_indices: Bond atom2 indices (batch, seq_len, max_bonds_per_token)
            - bond_types: Bond types 2=double, 3=triple (batch, seq_len, max_bonds_per_token)
            - bond_stereo_types: Bond stereo 4=none, 5=Z, 6=E (batch, seq_len, max_bonds_per_token)
            - bond_mask: Valid bond mask
        """
        if max_length is None:
            max_length = self.model_max_length
            
        # Tokenize to get tokens, atom indices, distances, chiralities and bonds
        tokens, atom_indices_list, distances_list, chiralities_list, bonds_list = self.tokenizer.tokenize_with_atom_indices_and_distances(text)
        
        # Add special tokens' info (empty for [CLS] and [SEP])
        if add_special_tokens:
            atom_indices_list = [[]] + atom_indices_list + [[]]  # [CLS] tokens [SEP]
            distances_list = [[]] + distances_list + [[]]
            chiralities_list = [[]] + chiralities_list + [[]]
            bonds_list = [[]] + bonds_list + [[]]
            
        # Convert tokens to IDs using parent class
        encoding = super().encode_plus(
            text,
            add_special_tokens=add_special_tokens,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=None,  # Get lists first
        )
        
        input_ids = encoding['input_ids']
        attention_mask = encoding['attention_mask']
        seq_len = len(input_ids)
        
        # Truncate all lists to match sequence length
        if len(atom_indices_list) > seq_len:
            atom_indices_list = atom_indices_list[:seq_len]
            distances_list = distances_list[:seq_len]
            chiralities_list = chiralities_list[:seq_len]
            bonds_list = bonds_list[:seq_len]
            
        # Pad all lists to sequence length
        while len(atom_indices_list) < seq_len:
            atom_indices_list.append([])
            distances_list.append([])
            chiralities_list.append([])
            bonds_list.append([])
            
        # Create atom indices tensor and mask
        atom_indices_tensor = []
        atom_mask_tensor = []
        distances_tensor = []
        distance_mask_tensor = []
        
        # Create chirality tensors
        chirality_atom_indices_tensor = []
        chirality_types_tensor = []
        chirality_mask_tensor = []
        
        # Create bond tensors
        bond_atom1_indices_tensor = []
        bond_atom2_indices_tensor = []
        bond_types_tensor = []
        bond_stereo_types_tensor = []
        bond_mask_tensor = []
        
        for idx in range(seq_len):
            indices = atom_indices_list[idx]
            dists = distances_list[idx]
            chirals = chiralities_list[idx]
            bnds = bonds_list[idx]
            
            # Process atom indices
            indices = indices[:self.max_indices_per_token]
            dists = dists[:self.max_indices_per_token]
            
            # Clamp atom indices and distances to valid range
            indices = [min(i, self.max_atom_idx - 1) for i in indices]
            dists = [min(d, self.max_distance - 1) for d in dists]
            
            # Pad to max_indices_per_token
            padded_indices = indices + [0] * (self.max_indices_per_token - len(indices))
            atom_mask = [1] * len(indices) + [0] * (self.max_indices_per_token - len(indices))
            
            padded_dists = dists + [0] * (self.max_indices_per_token - len(dists))
            dist_mask = [1] * len(dists) + [0] * (self.max_indices_per_token - len(dists))
            
            atom_indices_tensor.append(padded_indices)
            atom_mask_tensor.append(atom_mask)
            distances_tensor.append(padded_dists)
            distance_mask_tensor.append(dist_mask)
            
            # Process chiralities
            chirals = chirals[:self.max_chiralities_per_token]
            chiral_atoms = []
            chiral_types = []
            for atom_idx, chiral_type in chirals:
                # Clamp to valid range - share embedding with atom indices
                chiral_atoms.append(min(atom_idx, self.max_atom_idx - 1))
                chiral_types.append(min(chiral_type, self.max_chirality_type - 1))
            
            # Pad chirality
            padded_chiral_atoms = chiral_atoms + [0] * (self.max_chiralities_per_token - len(chiral_atoms))
            padded_chiral_types = chiral_types + [0] * (self.max_chiralities_per_token - len(chiral_types))
            chiral_mask = [1] * len(chiral_atoms) + [0] * (self.max_chiralities_per_token - len(chiral_atoms))
            
            chirality_atom_indices_tensor.append(padded_chiral_atoms)
            chirality_types_tensor.append(padded_chiral_types)
            chirality_mask_tensor.append(chiral_mask)
            
            # Process bonds
            bnds = bnds[:self.max_bonds_per_token]
            bond_atom1s = []
            bond_atom2s = []
            bond_types = []
            bond_stereos = []
            for a1, a2, btype, stereo in bnds:
                # Bond atom indices share embedding with main atom indices
                bond_atom1s.append(min(a1, self.max_atom_idx - 1))
                bond_atom2s.append(min(a2, self.max_atom_idx - 1))
                bond_types.append(min(btype, self.max_bond_type - 1))
                bond_stereos.append(min(stereo, self.max_stereo_type - 1))
            
            # Pad bonds
            padded_bond_atom1s = bond_atom1s + [0] * (self.max_bonds_per_token - len(bond_atom1s))
            padded_bond_atom2s = bond_atom2s + [0] * (self.max_bonds_per_token - len(bond_atom2s))
            padded_bond_types = bond_types + [0] * (self.max_bonds_per_token - len(bond_types))
            padded_bond_stereos = bond_stereos + [0] * (self.max_bonds_per_token - len(bond_stereos))
            bond_mask = [1] * len(bond_atom1s) + [0] * (self.max_bonds_per_token - len(bond_atom1s))
            
            bond_atom1_indices_tensor.append(padded_bond_atom1s)
            bond_atom2_indices_tensor.append(padded_bond_atom2s)
            bond_types_tensor.append(padded_bond_types)
            bond_stereo_types_tensor.append(padded_bond_stereos)
            bond_mask_tensor.append(bond_mask)
            
        result = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'atom_indices': atom_indices_tensor,
            'atom_mask': atom_mask_tensor,
            'distances': distances_tensor,
            'distance_mask': distance_mask_tensor,
            'chirality_atom_indices': chirality_atom_indices_tensor,
            'chirality_types': chirality_types_tensor,
            'chirality_mask': chirality_mask_tensor,
            'bond_atom1_indices': bond_atom1_indices_tensor,
            'bond_atom2_indices': bond_atom2_indices_tensor,
            'bond_types': bond_types_tensor,
            'bond_stereo_types': bond_stereo_types_tensor,
            'bond_mask': bond_mask_tensor,
        }
        
        if return_tensors == "pt":
            result = {k: torch.tensor([v]) for k, v in result.items()}
            
        return result
    
    def batch_encode_with_atom_indices(
        self,
        texts: List[str],
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: str = "pt",
    ) -> Dict[str, torch.Tensor]:
        """Backward compatible method - calls batch_encode_with_atom_indices_and_distances."""
        return self.batch_encode_with_atom_indices_and_distances(
            texts, add_special_tokens, max_length, padding, truncation, return_tensors
        )
    
    def batch_encode_with_atom_indices_and_distances(
        self,
        texts: List[str],
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: str = "pt",
    ) -> Dict[str, torch.Tensor]:
        """
        Batch encode multiple texts with atom indices, distances, chiralities and bonds.
        
        Returns batched tensors for all outputs.
        """
        if max_length is None:
            max_length = self.model_max_length
            
        batch_results = [
            self.encode_with_atom_indices_and_distances(
                text,
                add_special_tokens=add_special_tokens,
                max_length=max_length,
                padding=padding,
                truncation=truncation,
                return_tensors=None,
            )
            for text in texts
        ]
        
        # Stack results
        result = {
            'input_ids': [r['input_ids'] for r in batch_results],
            'attention_mask': [r['attention_mask'] for r in batch_results],
            'atom_indices': [r['atom_indices'] for r in batch_results],
            'atom_mask': [r['atom_mask'] for r in batch_results],
            'distances': [r['distances'] for r in batch_results],
            'distance_mask': [r['distance_mask'] for r in batch_results],
            'chirality_atom_indices': [r['chirality_atom_indices'] for r in batch_results],
            'chirality_types': [r['chirality_types'] for r in batch_results],
            'chirality_mask': [r['chirality_mask'] for r in batch_results],
            'bond_atom1_indices': [r['bond_atom1_indices'] for r in batch_results],
            'bond_atom2_indices': [r['bond_atom2_indices'] for r in batch_results],
            'bond_types': [r['bond_types'] for r in batch_results],
            'bond_stereo_types': [r['bond_stereo_types'] for r in batch_results],
            'bond_mask': [r['bond_mask'] for r in batch_results],
        }
        
        if return_tensors == "pt":
            result = {k: torch.tensor(v) for k, v in result.items()}
            
        return result


def get_default_tokenizer(vocab_file: str) -> SmilesTokenizer:
    """Get the default SmilesTokenizer instance."""
    return SmilesTokenizer(vocab_file, do_lower_case=False)


def get_default_tokenizer_with_atom_index(
    vocab_file: str,
    max_atom_idx: int = 560, 
    max_distance: int = 360,
    max_indices_per_token: int = 90, 
    max_chiralities_per_token: int = 45,
    max_bonds_per_token: int = 25,
    max_chirality_type: int = 4,
    max_bond_type: int = 4,
    max_stereo_type: int = 7
) -> SmilesTokenizerWithAtomIndex:
    """Get the default SmilesTokenizerWithAtomIndex instance.
    
    Args:
        max_atom_idx: Maximum atom index value
        max_distance: Maximum distance value
        max_indices_per_token: Maximum number of atom indices per token
        max_chiralities_per_token: Maximum number of chirality entries per token
        max_bonds_per_token: Maximum number of bond entries per token
        max_chirality_type: Maximum chirality type (0=padding, 1=none, 2=R, 3=S)
        max_bond_type: Maximum bond type (0=padding, 1=none, 2=double, 3=triple)
        max_stereo_type: Maximum stereo type (0=padding, 4=none, 5=Z, 6=E)
    """
    return SmilesTokenizerWithAtomIndex(
        vocab_file,
        max_atom_idx=max_atom_idx,
        max_distance=max_distance,
        max_indices_per_token=max_indices_per_token,
        max_chiralities_per_token=max_chiralities_per_token,
        max_bonds_per_token=max_bonds_per_token,
        max_chirality_type=max_chirality_type,
        max_bond_type=max_bond_type,
        max_stereo_type=max_stereo_type,
        do_lower_case=False
    )
