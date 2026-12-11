# -*- coding: utf-8 -*-
"""
Custom BERT model with Atom Index Embeddings for FGRXNFP.

This module extends BERT to incorporate atom index information from functional groups.
Input format: ['CN:0,1', 'C:2', 'O=CO:3,4,5', ...]
- Token: 'CN' (functional group SMILES)
- Atom indices: [0, 1] (positions of atoms in the molecule)
"""

import numpy as np
import torch

import torch.nn as nn
from typing import Optional, Tuple, List
from transformers import BertPreTrainedModel, BertModel, BertConfig
from transformers.models.bert.modeling_bert import BertOnlyMLMHead, BertLMHeadModel
from transformers.modeling_outputs import MaskedLMOutput, SequenceClassifierOutput


class AtomIndexEmbedding(nn.Module):
    """
    Embedding layer for atom indices.
    
    For each token, aggregates embeddings of its associated atom indices.
    Uses mean pooling to handle variable-length atom indices per token.
    """
    
    def __init__(self, max_atom_idx: int = 560, hidden_size: int = 512, padding_idx: int = -1):
        """
        Args:
            max_atom_idx: Maximum atom index value (determines embedding vocabulary size)
            hidden_size: Dimension of embeddings (should match BERT hidden_size)
            padding_idx: Value used to pad atom indices (will be masked out)
        """
        super().__init__()
        self.max_atom_idx = max_atom_idx
        self.hidden_size = hidden_size
        self.padding_idx = padding_idx
        
        # Embedding for atom indices (index 0 is reserved for padding/no-index)
        self.atom_embedding = nn.Embedding(max_atom_idx + 1, hidden_size, padding_idx=0)
        
        # Layer norm to stabilize training
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(self, atom_indices: torch.Tensor, atom_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            atom_indices: (batch_size, seq_len, max_indices_per_token)
                Atom indices for each token. Padded with 0 for tokens with fewer indices.
            atom_mask: (batch_size, seq_len, max_indices_per_token)
                Mask indicating valid atom indices (1 for valid, 0 for padding)
                
        Returns:
            (batch_size, seq_len, hidden_size): Aggregated atom embeddings per token
        """
        batch_size, seq_len, max_indices = atom_indices.shape
        
        # Shift indices by 1 to avoid conflict with embedding padding_idx=0
        # atom_indices values: 0, 1, 2, ... -> embedding indices: 1, 2, 3, ...
        # padding value 0 stays as 0 (will be handled by mask)
        shifted_indices = atom_indices + 1
        shifted_indices = shifted_indices.clamp(min=0, max=self.max_atom_idx)
        
        # Get embeddings for all atom indices
        # Shape: (batch_size, seq_len, max_indices, hidden_size)
        embeddings = self.atom_embedding(shifted_indices)
        
        # Apply mask if provided
        if atom_mask is not None:
            # Expand mask for broadcasting: (batch, seq, max_idx, 1)
            mask_expanded = atom_mask.unsqueeze(-1).float()
            embeddings = embeddings * mask_expanded
            
            # Mean pooling over valid indices
            sum_embeddings = embeddings.sum(dim=2)
            count = mask_expanded.sum(dim=2).clamp(min=1)  # Avoid division by zero
            aggregated = sum_embeddings / count
        else:
            # Simple mean over all indices (assumes no padding)
            aggregated = embeddings.mean(dim=2)
        
        # Apply layer normalization
        aggregated = self.layer_norm(aggregated)
        
        return aggregated


class DistanceEmbedding(nn.Module):
    """
    Embedding layer for topological distances.
    
    For each token, aggregates embeddings of its associated distance values.
    Uses mean pooling to handle variable-length distances per token.
    """
    
    def __init__(self, max_distance: int = 360, hidden_size: int = 512, padding_idx: int = -1):
        """
        Args:
            max_distance: Maximum distance value (determines embedding vocabulary size)
            hidden_size: Dimension of embeddings (should match BERT hidden_size)
            padding_idx: Value used to pad distances (will be masked out)
        """
        super().__init__()
        self.max_distance = max_distance
        self.hidden_size = hidden_size
        self.padding_idx = padding_idx
        
        # Embedding for distance values (index 0 is reserved for padding/no-distance)
        self.distance_embedding = nn.Embedding(max_distance + 1, hidden_size, padding_idx=0)
        
        # Layer norm to stabilize training
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(self, distances: torch.Tensor, distance_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            distances: (batch_size, seq_len, max_indices_per_token)
                Distance values for each token. Padded with 0 for tokens with fewer values.
            distance_mask: (batch_size, seq_len, max_indices_per_token)
                Mask indicating valid distances (1 for valid, 0 for padding)
                
        Returns:
            (batch_size, seq_len, hidden_size): Aggregated distance embeddings per token
        """
        batch_size, seq_len, max_indices = distances.shape
        
        # Shift distances by 1 to avoid conflict with embedding padding_idx=0
        # distance values: 0, 1, 2, ... -> embedding indices: 1, 2, 3, ...
        shifted_distances = distances + 1
        shifted_distances = shifted_distances.clamp(min=0, max=self.max_distance)
        
        # Get embeddings for all distances
        # Shape: (batch_size, seq_len, max_indices, hidden_size)
        embeddings = self.distance_embedding(shifted_distances)
        
        # Apply mask if provided
        if distance_mask is not None:
            # Expand mask for broadcasting: (batch, seq, max_idx, 1)
            mask_expanded = distance_mask.unsqueeze(-1).float()
            embeddings = embeddings * mask_expanded
            
            # Mean pooling over valid distances
            sum_embeddings = embeddings.sum(dim=2)
            count = mask_expanded.sum(dim=2).clamp(min=1)  # Avoid division by zero
            aggregated = sum_embeddings / count
        else:
            # Simple mean over all distances (assumes no padding)
            aggregated = embeddings.mean(dim=2)
        
        # Apply layer normalization
        aggregated = self.layer_norm(aggregated)
        
        return aggregated


class ChiralityEmbedding(nn.Module):
    """
    Embedding layer for chirality information.
    
    For each token, aggregates embeddings of chiral atoms with their chirality types.
    Uses the shared atom index embedding for atom positions.
    """
    
    def __init__(self, max_atom_idx: int = 560, max_chirality_type: int = 4, hidden_size: int = 512):
        """
        Args:
            max_atom_idx: Maximum atom index value (should match AtomIndexEmbedding's max)
            max_chirality_type: Maximum chirality type (0=padding, 1=none, 2=R, 3=S)
            hidden_size: Dimension of embeddings (should match BERT hidden_size)
        """
        super().__init__()
        self.max_atom_idx = max_atom_idx
        self.max_chirality_type = max_chirality_type
        self.hidden_size = hidden_size
        
        # Embedding for chiral atom indices (shared embedding space with main atom indices)
        self.chiral_atom_embedding = nn.Embedding(max_atom_idx + 1, hidden_size, padding_idx=0)
        
        # Embedding for chirality types (0=pad, 1=none, 2=R, 3=S)
        self.chirality_type_embedding = nn.Embedding(max_chirality_type + 1, hidden_size, padding_idx=0)
        
        # Layer norm to stabilize training
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(
        self, 
        chirality_atom_indices: torch.Tensor, 
        chirality_types: torch.Tensor,
        chirality_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            chirality_atom_indices: (batch_size, seq_len, max_chiralities_per_token)
                Chiral atom indices for each token.
            chirality_types: (batch_size, seq_len, max_chiralities_per_token)
                Chirality types (2=R, 3=S) for each chiral atom.
            chirality_mask: (batch_size, seq_len, max_chiralities_per_token)
                Mask indicating valid chirality entries (1 for valid, 0 for padding)
                
        Returns:
            (batch_size, seq_len, hidden_size): Aggregated chirality embeddings per token
        """
        batch_size, seq_len, max_chirals = chirality_atom_indices.shape
        
        # Shift indices by 1 to handle padding_idx=0
        shifted_atom_indices = chirality_atom_indices + 1
        shifted_atom_indices = shifted_atom_indices.clamp(min=0, max=self.max_atom_idx)
        
        shifted_types = chirality_types + 1
        shifted_types = shifted_types.clamp(min=0, max=self.max_chirality_type)
        
        # Get embeddings
        atom_embeds = self.chiral_atom_embedding(shifted_atom_indices)
        type_embeds = self.chirality_type_embedding(shifted_types)
        
        # Combine: atom position + chirality type
        combined = atom_embeds + type_embeds
        
        # Apply mask if provided
        if chirality_mask is not None:
            mask_expanded = chirality_mask.unsqueeze(-1).float()
            combined = combined * mask_expanded
            
            # Mean pooling over valid chiralities
            sum_embeddings = combined.sum(dim=2)
            count = mask_expanded.sum(dim=2).clamp(min=1)
            aggregated = sum_embeddings / count
        else:
            aggregated = combined.mean(dim=2)
        
        # Apply layer normalization
        aggregated = self.layer_norm(aggregated)
        
        return aggregated


class BondEmbedding(nn.Module):
    """
    Embedding layer for bond information (double/triple bonds with stereochemistry).
    
    For each token, aggregates embeddings of bonds with their types and stereochemistry.
    Uses the shared atom index embedding for bond atom positions.
    """
    
    def __init__(
        self, 
        max_atom_idx: int = 560, 
        max_bond_type: int = 4, 
        max_stereo_type: int = 7, 
        hidden_size: int = 512
    ):
        """
        Args:
            max_atom_idx: Maximum atom index value (should match AtomIndexEmbedding's max)
            max_bond_type: Maximum bond type (0=padding, 1=none, 2=double, 3=triple)
            max_stereo_type: Maximum stereo type (0=padding, 4=none, 5=Z/cis, 6=E/trans)
            hidden_size: Dimension of embeddings (should match BERT hidden_size)
        """
        super().__init__()
        self.max_atom_idx = max_atom_idx
        self.max_bond_type = max_bond_type
        self.max_stereo_type = max_stereo_type
        self.hidden_size = hidden_size
        
        # Embedding for bond atom indices (shared with main atom indices)
        self.bond_atom1_embedding = nn.Embedding(max_atom_idx + 1, hidden_size, padding_idx=0)
        self.bond_atom2_embedding = nn.Embedding(max_atom_idx + 1, hidden_size, padding_idx=0)
        
        # Embedding for bond types (0=pad, 1=none, 2=double, 3=triple)
        self.bond_type_embedding = nn.Embedding(max_bond_type + 1, hidden_size, padding_idx=0)
        
        # Embedding for stereo types (0=pad, values 4-6 are actual stereo info)
        self.stereo_type_embedding = nn.Embedding(max_stereo_type + 1, hidden_size, padding_idx=0)
        
        # Layer norm to stabilize training
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(
        self, 
        bond_atom1_indices: torch.Tensor,
        bond_atom2_indices: torch.Tensor,
        bond_types: torch.Tensor,
        bond_stereo_types: torch.Tensor,
        bond_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            bond_atom1_indices: (batch_size, seq_len, max_bonds_per_token)
                First atom indices for each bond.
            bond_atom2_indices: (batch_size, seq_len, max_bonds_per_token)
                Second atom indices for each bond.
            bond_types: (batch_size, seq_len, max_bonds_per_token)
                Bond types (2=double, 3=triple).
            bond_stereo_types: (batch_size, seq_len, max_bonds_per_token)
                Stereo types (4=none, 5=Z, 6=E).
            bond_mask: (batch_size, seq_len, max_bonds_per_token)
                Mask indicating valid bond entries (1 for valid, 0 for padding)
                
        Returns:
            (batch_size, seq_len, hidden_size): Aggregated bond embeddings per token
        """
        batch_size, seq_len, max_bonds = bond_atom1_indices.shape
        
        # Shift indices by 1 to handle padding_idx=0
        shifted_atom1 = bond_atom1_indices + 1
        shifted_atom1 = shifted_atom1.clamp(min=0, max=self.max_atom_idx)
        
        shifted_atom2 = bond_atom2_indices + 1
        shifted_atom2 = shifted_atom2.clamp(min=0, max=self.max_atom_idx)
        
        shifted_bond_types = bond_types + 1
        shifted_bond_types = shifted_bond_types.clamp(min=0, max=self.max_bond_type)
        
        shifted_stereo = bond_stereo_types + 1
        shifted_stereo = shifted_stereo.clamp(min=0, max=self.max_stereo_type)
        
        # Get embeddings
        atom1_embeds = self.bond_atom1_embedding(shifted_atom1)
        atom2_embeds = self.bond_atom2_embedding(shifted_atom2)
        type_embeds = self.bond_type_embedding(shifted_bond_types)
        stereo_embeds = self.stereo_type_embedding(shifted_stereo)
        
        # Combine: atom1 + atom2 + bond_type + stereo
        combined = atom1_embeds + atom2_embeds + type_embeds + stereo_embeds
        
        # Apply mask if provided
        if bond_mask is not None:
            mask_expanded = bond_mask.unsqueeze(-1).float()
            combined = combined * mask_expanded
            
            # Mean pooling over valid bonds
            sum_embeddings = combined.sum(dim=2)
            count = mask_expanded.sum(dim=2).clamp(min=1)
            aggregated = sum_embeddings / count
        else:
            aggregated = combined.mean(dim=2)
        
        # Apply layer normalization
        aggregated = self.layer_norm(aggregated)
        
        return aggregated


class BertEmbeddingsWithAtomIndex(nn.Module):
    """
    BERT Embeddings extended with atom index, distance, chirality and bond information.
    
    **OPTIMIZED VERSION with Shared Atom Embeddings**:
    - All atom indices (main, chirality, bonds) share a single embedding table
    - Reduces parameters from 4 × (560+1) × 512 to 1 × (560+1) × 512 (75% reduction)
    - Ensures consistent atom representations across different contexts
    
    Combines:
    - Word embeddings (from vocabulary)
    - Position embeddings (standard BERT positional)
    - Token type embeddings (segment embeddings)
    - **Shared atom embedding** (used for main indices, chirality, and bonds)
    - Distance embeddings (from topological distances)
    - Chirality type embeddings (R/S configuration)
    - Bond type embeddings (double/triple)
    - Bond stereo embeddings (Z/E configuration)
    """
    
    def __init__(
        self, 
        config: BertConfig, 
        max_atom_idx: int = 560,      
        max_distance: int = 360,       
        max_chirality_type: int = 4,  # 0=pad, 1=none, 2=R, 3=S
        max_bond_type: int = 4,       # 0=pad, 1=none, 2=double, 3=triple
        max_stereo_type: int = 7      # 0=pad, 4=none, 5=Z, 6=E
    ):
        super().__init__()
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance
        self.max_chirality_type = max_chirality_type
        self.max_bond_type = max_bond_type
        self.max_stereo_type = max_stereo_type
        
        # Standard BERT embeddings
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        
        
        
        self.shared_atom_embedding = nn.Embedding(max_atom_idx + 1, config.hidden_size, padding_idx=0)
        
        
        self.distance_embedding = nn.Embedding(max_distance + 1, config.hidden_size, padding_idx=0)
        self.chirality_type_embedding = nn.Embedding(max_chirality_type + 1, config.hidden_size, padding_idx=0)
        self.bond_type_embedding = nn.Embedding(max_bond_type + 1, config.hidden_size, padding_idx=0)
        self.bond_stereo_embedding = nn.Embedding(max_stereo_type + 1, config.hidden_size, padding_idx=0)
        
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        # Register position_ids buffer
        self.register_buffer(
            "position_ids", torch.arange(config.max_position_embeddings).expand((1, -1))
        )
        self.register_buffer(
            "token_type_ids",
            torch.zeros(self.position_ids.size(), dtype=torch.long),
        )
        
    def _aggregate_embeddings(
        self, 
        embeddings: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Helper function for masked mean pooling.
        
        Args:
            embeddings: (batch, seq, max_items, hidden) Embeddings to aggregate
            mask: (batch, seq, max_items) Valid item mask
            
        Returns:
            (batch, seq, hidden) Aggregated embeddings
        """
        if mask is not None:
            # Masked mean pooling
            mask_expanded = mask.unsqueeze(-1).float()  # (B, S, M, 1)
            embeddings = embeddings.masked_fill(mask_expanded == 0, 0.0)
            sum_embeddings = embeddings.sum(dim=2)
            count = mask_expanded.sum(dim=2).clamp(min=1)
            return sum_embeddings / count
        else:
            # Simple mean
            return embeddings.mean(dim=2)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        atom_indices: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
        distances: Optional[torch.Tensor] = None,
        distance_mask: Optional[torch.Tensor] = None,
        chirality_atom_indices: Optional[torch.Tensor] = None,
        chirality_types: Optional[torch.Tensor] = None,
        chirality_mask: Optional[torch.Tensor] = None,
        bond_atom1_indices: Optional[torch.Tensor] = None,
        bond_atom2_indices: Optional[torch.Tensor] = None,
        bond_types: Optional[torch.Tensor] = None,
        bond_stereo_types: Optional[torch.Tensor] = None,
        bond_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (batch_size, seq_len) Token IDs
            token_type_ids: (batch_size, seq_len) Segment IDs
            position_ids: (batch_size, seq_len) Position IDs
            atom_indices: (batch_size, seq_len, max_indices_per_token) Atom indices
            atom_mask: (batch_size, seq_len, max_indices_per_token) Valid atom index mask
            distances: (batch_size, seq_len, max_indices_per_token) Topological distances
            distance_mask: (batch_size, seq_len, max_indices_per_token) Valid distance mask
            chirality_atom_indices: (batch_size, seq_len, max_chiralities) Chiral atom indices
            chirality_types: (batch_size, seq_len, max_chiralities) Chirality types (2=R, 3=S)
            chirality_mask: (batch_size, seq_len, max_chiralities) Valid chirality mask
            bond_atom1_indices: (batch_size, seq_len, max_bonds) Bond atom1 indices
            bond_atom2_indices: (batch_size, seq_len, max_bonds) Bond atom2 indices
            bond_types: (batch_size, seq_len, max_bonds) Bond types (2=double, 3=triple)
            bond_stereo_types: (batch_size, seq_len, max_bonds) Stereo types (4=none, 5=Z, 6=E)
            bond_mask: (batch_size, seq_len, max_bonds) Valid bond mask
            
        Returns:
            (batch_size, seq_len, hidden_size): Combined embeddings
        """
        seq_length = input_ids.size(1)
        
        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]
            
        if token_type_ids is None:
            token_type_ids = self.token_type_ids[:, :seq_length].expand(input_ids.size(0), -1)
        
        # === 1. Standard BERT embeddings ===
        word_embeds = self.word_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        token_type_embeds = self.token_type_embeddings(token_type_ids)
        
        embeddings = word_embeds + position_embeds + token_type_embeds
        
        
        if atom_indices is not None:
            # Shift and clamp
            shifted_indices = (atom_indices + 1).clamp_(min=0, max=self.max_atom_idx)
            atom_embeds = self.shared_atom_embedding(shifted_indices)
            atom_embeds_agg = self._aggregate_embeddings(atom_embeds, atom_mask)
            embeddings = embeddings + atom_embeds_agg
        
        
        if distances is not None:
            shifted_dists = (distances + 1).clamp_(min=0, max=self.max_distance)
            dist_embeds = self.distance_embedding(shifted_dists)
            dist_embeds_agg = self._aggregate_embeddings(dist_embeds, distance_mask)
            embeddings = embeddings + dist_embeds_agg
        
        
        if chirality_atom_indices is not None and chirality_types is not None:
            
            shifted_chiral_atoms = (chirality_atom_indices + 1).clamp_(min=0, max=self.max_atom_idx)
            chiral_atom_embeds = self.shared_atom_embedding(shifted_chiral_atoms)
            
            
            shifted_chiral_types = (chirality_types + 1).clamp_(min=0, max=self.max_chirality_type)
            chiral_type_embeds = self.chirality_type_embedding(shifted_chiral_types)
            
            
            chiral_combined = chiral_atom_embeds + chiral_type_embeds
            chiral_embeds_agg = self._aggregate_embeddings(chiral_combined, chirality_mask)
            embeddings = embeddings + chiral_embeds_agg
        
        
        if (bond_atom1_indices is not None and bond_atom2_indices is not None and 
            bond_types is not None and bond_stereo_types is not None):
            
            shifted_atom1 = (bond_atom1_indices + 1).clamp_(min=0, max=self.max_atom_idx)
            shifted_atom2 = (bond_atom2_indices + 1).clamp_(min=0, max=self.max_atom_idx)
            bond_atom1_embeds = self.shared_atom_embedding(shifted_atom1)
            bond_atom2_embeds = self.shared_atom_embedding(shifted_atom2)
            
            
            shifted_bond_types = (bond_types + 1).clamp_(min=0, max=self.max_bond_type)
            shifted_stereo = (bond_stereo_types + 1).clamp_(min=0, max=self.max_stereo_type)
            bond_type_embeds = self.bond_type_embedding(shifted_bond_types)
            bond_stereo_embeds = self.bond_stereo_embedding(shifted_stereo)
            
            
            bond_combined = bond_atom1_embeds + bond_atom2_embeds + bond_type_embeds + bond_stereo_embeds
            bond_embeds_agg = self._aggregate_embeddings(bond_combined, bond_mask)
            embeddings = embeddings + bond_embeds_agg
        
        
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings


class BertModelWithAtomIndex(BertPreTrainedModel):
    """
    BERT Model with Atom Index, Distance, Chirality and Bond Embeddings.
    """
    
    def __init__(self, config: BertConfig, max_atom_idx: int = 560, max_distance: int = 360, add_pooling_layer: bool = True):
        super().__init__(config)
        self.config = config
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance
        
        # Replace standard embeddings with atom-index, distance, chirality and bond-aware embeddings
        self.embeddings = BertEmbeddingsWithAtomIndex(config, max_atom_idx, max_distance)
        
        # Copy encoder from standard BertModel
        from transformers.models.bert.modeling_bert import BertEncoder, BertPooler
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config) if add_pooling_layer else None
        
        self.post_init()
        
    def get_input_embeddings(self):
        return self.embeddings.word_embeddings
    
    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        atom_indices: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
        distances: Optional[torch.Tensor] = None,
        distance_mask: Optional[torch.Tensor] = None,
        chirality_atom_indices: Optional[torch.Tensor] = None,
        chirality_types: Optional[torch.Tensor] = None,
        chirality_mask: Optional[torch.Tensor] = None,
        bond_atom1_indices: Optional[torch.Tensor] = None,
        bond_atom2_indices: Optional[torch.Tensor] = None,
        bond_types: Optional[torch.Tensor] = None,
        bond_stereo_types: Optional[torch.Tensor] = None,
        bond_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        batch_size, seq_length = input_ids.shape
        
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length), device=input_ids.device)
        if token_type_ids is None:
            token_type_ids = torch.zeros((batch_size, seq_length), dtype=torch.long, device=input_ids.device)
            
        # Extended attention mask for multi-head attention
        extended_attention_mask = self.get_extended_attention_mask(attention_mask,input_ids.shape,input_ids.device)
        
        # Get embeddings with atom index, distance, chirality and bond information
        embedding_output = self.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            atom_indices=atom_indices,
            atom_mask=atom_mask,
            distances=distances,
            distance_mask=distance_mask,
            chirality_atom_indices=chirality_atom_indices,
            chirality_types=chirality_types,
            chirality_mask=chirality_mask,
            bond_atom1_indices=bond_atom1_indices,
            bond_atom2_indices=bond_atom2_indices,
            bond_types=bond_types,
            bond_stereo_types=bond_stereo_types,
            bond_mask=bond_mask,
        )
        
        # Pass through encoder
        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        sequence_output = encoder_outputs[0]
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None
        
        if not return_dict:
            return (sequence_output, pooled_output) + encoder_outputs[1:]
            
        from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class BertForMaskedLMWithAtomIndex(BertPreTrainedModel):
    """
    BERT for Masked Language Modeling with Atom Index, Distance, Chirality and Bond Embeddings.
    
    Used for pre-training FGRXNFP on reaction data.
    """
    _tied_weights_keys = ["predictions.decoder.bias", "predictions.decoder.weight"]
    
    def __init__(self, config: BertConfig, max_atom_idx: int = 560, max_distance: int = 360):
        super().__init__(config)
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance
        
        self.bert = BertModelWithAtomIndex(config, max_atom_idx, max_distance, add_pooling_layer=False)
        self.cls = BertOnlyMLMHead(config)
        
        self.post_init()
        
    def get_output_embeddings(self):
        return self.cls.predictions.decoder
    
    def set_output_embeddings(self, new_embeddings):
        self.cls.predictions.decoder = new_embeddings
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        atom_indices: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
        distances: Optional[torch.Tensor] = None,
        distance_mask: Optional[torch.Tensor] = None,
        chirality_atom_indices: Optional[torch.Tensor] = None,
        chirality_types: Optional[torch.Tensor] = None,
        chirality_mask: Optional[torch.Tensor] = None,
        bond_atom1_indices: Optional[torch.Tensor] = None,
        bond_atom2_indices: Optional[torch.Tensor] = None,
        bond_types: Optional[torch.Tensor] = None,
        bond_stereo_types: Optional[torch.Tensor] = None,
        bond_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> MaskedLMOutput:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            atom_indices=atom_indices,
            atom_mask=atom_mask,
            distances=distances,
            distance_mask=distance_mask,
            chirality_atom_indices=chirality_atom_indices,
            chirality_types=chirality_types,
            chirality_mask=chirality_mask,
            bond_atom1_indices=bond_atom1_indices,
            bond_atom2_indices=bond_atom2_indices,
            bond_types=bond_types,
            bond_stereo_types=bond_stereo_types,
            bond_mask=bond_mask,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
       
        
        sequence_output = outputs[0]
        prediction_scores = self.cls(sequence_output)
        
        masked_lm_loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            masked_lm_loss = loss_fct(prediction_scores.view(-1, self.config.vocab_size), labels.view(-1))
            
        if not return_dict:
            output = (prediction_scores,) + outputs[2:]
            return ((masked_lm_loss,) + output) if masked_lm_loss is not None else output
            
        return MaskedLMOutput(
            loss=masked_lm_loss,
            logits=prediction_scores,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class BertForSequenceClassificationWithAtomIndex(BertPreTrainedModel):
    """
    BERT for Sequence Classification with Atom Index, Distance, Chirality and Bond Embeddings.
    
    Used for fine-tuning FGRXNFP on classification tasks.
    """
    
    def __init__(self, config: BertConfig, max_atom_idx: int = 560, max_distance: int = 360):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance
        # V1 behavior: default to CLS token features, with optional pooler fallback.
        self.use_pooler_for_classification = getattr(config, "use_pooler_for_classification", False)
        # MLM pretraining path usually has no pooler checkpoint.
        # Default to CLS token features to avoid relying on randomly initialized pooler.
        self.use_pooler_for_classification = getattr(config, "use_pooler_for_classification", False)
        
        self.bert = BertModelWithAtomIndex(config, max_atom_idx, max_distance, add_pooling_layer=True)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        
        self.post_init()
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        atom_indices: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
        distances: Optional[torch.Tensor] = None,
        distance_mask: Optional[torch.Tensor] = None,
        chirality_atom_indices: Optional[torch.Tensor] = None,
        chirality_types: Optional[torch.Tensor] = None,
        chirality_mask: Optional[torch.Tensor] = None,
        bond_atom1_indices: Optional[torch.Tensor] = None,
        bond_atom2_indices: Optional[torch.Tensor] = None,
        bond_types: Optional[torch.Tensor] = None,
        bond_stereo_types: Optional[torch.Tensor] = None,
        bond_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> SequenceClassifierOutput:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            atom_indices=atom_indices,
            atom_mask=atom_mask,
            distances=distances,
            distance_mask=distance_mask,
            chirality_atom_indices=chirality_atom_indices,
            chirality_types=chirality_types,
            chirality_mask=chirality_mask,
            bond_atom1_indices=bond_atom1_indices,
            bond_atom2_indices=bond_atom2_indices,
            bond_types=bond_types,
            bond_stereo_types=bond_stereo_types,
            bond_mask=bond_mask,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        if self.use_pooler_for_classification and outputs[1] is not None:
            pooled_output = outputs[1]
        else:
            pooled_output = outputs[0][:, 0] 
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            if self.num_labels == 1:
                loss_fct = nn.MSELoss()
                loss = loss_fct(logits.squeeze(), labels.squeeze())
            else:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
                
        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output
            
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class BertForSequenceClassificationWithAtomIndexAndTokenExchange(BertPreTrainedModel):
    """
    BERT for Sequence Classification with Atom Index, Distance, Chirality, Bond Embeddings
    AND Token Exchange Data Augmentation for Order-Invariant Learning.
    
    This class extends BertForSequenceClassificationWithAtomIndex by adding a token exchange
    mechanism that swaps reactants and products in reaction SMILES (A+B>>C+D becomes B+A>>D+C).
    The model computes classification loss on both original and augmented inputs, then averages them.
    
    Token IDs (from vocab.txt):
    - [CLS] = 12
    - [SEP] = 13
    - '.' (molecule separator) = 16
    - '>>' (reaction arrow) = 58
    """
    
    # Token IDs from vocab.txt (following cl_loss.py)
    # [CLS] = 12
    # [SEP] = 13
    # '.' (molecule separator) = 16
    # '>>' (reaction arrow) = 58
    CLS_TOKEN_ID = 12
    SEP_TOKEN_ID = 13
    DOT_TOKEN_ID = 20  # '.' molecule separator; fixed for vocab with [FG_MASK]
    ARROW_TOKEN_ID = 62  # '>>' reaction arrow; fixed for vocab with [FG_MASK]
    
    def __init__(self, config: BertConfig, max_atom_idx: int = 560, max_distance: int = 360):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance
        # Align with BertForSequenceClassificationWithAtomIndex:
        # default to CLS token features, optionally switch to pooler via config.
        self.use_pooler_for_classification = getattr(config, "use_pooler_for_classification", False)
        
        self.bert = BertModelWithAtomIndex(config, max_atom_idx, max_distance, add_pooling_layer=True)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        
        self.post_init()
    
    def swap_commas(self, part: list) -> list:
        """
        Swap molecules around the comma separator (following cl_loss.py logic).
        
        For A.B -> B.A
        For A.B.C -> C.B.A (first and last swapped, middle kept)
        
        Args:
            part: List of token IDs representing molecules separated by DOT
            
        Returns:
            Swapped list of token IDs
        """
        comma_indices = [i for i, v in enumerate(part) if v == self.DOT_TOKEN_ID]
        
        if len(comma_indices) > 0:
            if len(comma_indices) == 1:
                # A.B -> B.A
                first_comma_index = comma_indices[0]
                a = part[:first_comma_index]
                b = part[first_comma_index + 1:]
                result = b + [self.DOT_TOKEN_ID] + a
            else:
                # A.B.C -> C.B.A (swap first and last, keep middle including dots)
                first_comma_index = comma_indices[0]
                last_comma_index = comma_indices[-1]

                a = part[:first_comma_index]
                b = part[first_comma_index:last_comma_index + 1]  # includes dots
                c = part[last_comma_index + 1:]

                result = c + b + a
            return result
        return part  # No swap if no comma found

    def augment_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Augment input_ids by swapping reactants and products.
        A+B>>C+D becomes B+A>>D+C (following cl_loss.py logic).
        
        Args:
            input_ids: (batch_size, seq_length) tensor of token IDs
            
        Returns:
            (batch_size, seq_length) tensor of augmented token IDs
        """
        input_ids_np = input_ids.detach().cpu().numpy()
        batch_size, seq_length = input_ids_np.shape

        shuffled_input_ids_np = input_ids_np.copy()

        for i in range(batch_size):
            try:
                input_list = list(input_ids_np[i])
                cls_idx = input_list.index(self.CLS_TOKEN_ID)
                arrow_idx = input_list.index(self.ARROW_TOKEN_ID)
                sep_idx = input_list.index(self.SEP_TOKEN_ID)

                # Extract left (reactants) and right (products) parts
                left_part = input_list[cls_idx + 1: arrow_idx]
                right_part = input_list[arrow_idx + 1: sep_idx]

                # Swap molecules in each part
                new_left_part = self.swap_commas(left_part)
                new_right_part = self.swap_commas(right_part)

                # Reconstruct the sequence
                new_input_ids = (
                    input_list[:cls_idx + 1] +
                    new_left_part +
                    [self.ARROW_TOKEN_ID] +
                    new_right_part +
                    [self.SEP_TOKEN_ID]
                )

                # Truncate to seq_length or pad with 0
                if len(new_input_ids) > seq_length:
                    new_input_ids = new_input_ids[:seq_length]
                elif len(new_input_ids) < seq_length:
                    new_input_ids += [0] * (seq_length - len(new_input_ids))

                shuffled_input_ids_np[i] = new_input_ids
            except ValueError:
                # If CLS, ARROW, or SEP not found, keep original
                pass

        return torch.tensor(shuffled_input_ids_np, dtype=input_ids.dtype, device=input_ids.device)

    def augment_all_inputs(self, **kwargs) -> dict:
        """
        Augment all input tensors synchronously by applying the same swap logic to each.
        
        For input_ids, uses augment_input_ids directly.
        For other tensors (atom_indices, distances, etc.), applies the same structural swap.
        
        Args:
            **kwargs: Dictionary of input tensors
            
        Returns:
            Dictionary of augmented tensors
        """
        input_ids = kwargs.get('input_ids')
        if input_ids is None:
            return kwargs
            
        input_ids_np = input_ids.detach().cpu().numpy()
        batch_size, seq_length = input_ids_np.shape
        
        # Pre-compute swap mapping for each sample
        swap_mappings = []
        for i in range(batch_size):
            try:
                input_list = list(input_ids_np[i])
                cls_idx = input_list.index(self.CLS_TOKEN_ID)
                arrow_idx = input_list.index(self.ARROW_TOKEN_ID)
                sep_idx = input_list.index(self.SEP_TOKEN_ID)
                
                # Create index mapping for the swap
                # Original: [CLS] + left + [ARROW] + right + [SEP] + padding
                # New:      [CLS] + new_left + [ARROW] + new_right + [SEP] + padding
                
                left_part = list(range(cls_idx + 1, arrow_idx))
                right_part = list(range(arrow_idx + 1, sep_idx))
                
                def get_swapped_indices(part_indices: list, input_list: list) -> list:
                    """Get swapped indices based on DOT positions."""
                    if not part_indices:
                        return []
                    # Find DOT positions within this part
                    dot_positions = []
                    for j, idx in enumerate(part_indices):
                        if input_list[idx] == self.DOT_TOKEN_ID:
                            dot_positions.append(j)
                    
                    if len(dot_positions) == 0:
                        return part_indices
                    elif len(dot_positions) == 1:
                        # A.B -> B.A
                        dot_pos = dot_positions[0]
                        a = part_indices[:dot_pos]
                        b = part_indices[dot_pos + 1:]
                        dot_idx = part_indices[dot_pos]
                        return b + [dot_idx] + a
                    else:
                        # A.B.C -> C.B.A
                        first_dot = dot_positions[0]
                        last_dot = dot_positions[-1]
                        a = part_indices[:first_dot]
                        b = part_indices[first_dot:last_dot + 1]  # includes dots
                        c = part_indices[last_dot + 1:]
                        return c + b + a
                
                new_left_indices = get_swapped_indices(left_part, input_list)
                new_right_indices = get_swapped_indices(right_part, input_list)
                
                # Build the new index mapping
                new_indices = (
                    list(range(0, cls_idx + 1)) +
                    new_left_indices +
                    [arrow_idx] +
                    new_right_indices +
                    [sep_idx] +
                    list(range(sep_idx + 1, seq_length))
                )
                
                # Ensure correct length
                if len(new_indices) > seq_length:
                    new_indices = new_indices[:seq_length]
                elif len(new_indices) < seq_length:
                    new_indices += list(range(len(new_indices), seq_length))
                
                swap_mappings.append(np.array(new_indices))
            except ValueError:
                swap_mappings.append(np.arange(seq_length))
        
        # Convert to tensor
        swap_indices = torch.tensor(np.stack(swap_mappings), dtype=torch.long, device=input_ids.device)
        batch_indices = torch.arange(batch_size, device=input_ids.device).unsqueeze(-1)
        
        # Apply swap to all tensors
        augmented_inputs = {}
        for key, tensor in kwargs.items():
            if tensor is not None and isinstance(tensor, torch.Tensor):
                if key == 'input_ids':
                    # Use the direct augment method for input_ids (modifies content)
                    augmented_inputs[key] = self.augment_input_ids(tensor)
                else:
                    # For other tensors, use index-based reordering
                    augmented_inputs[key] = tensor[batch_indices, swap_indices]
            else:
                augmented_inputs[key] = tensor
                
        return augmented_inputs

    

    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        atom_indices: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
        distances: Optional[torch.Tensor] = None,
        distance_mask: Optional[torch.Tensor] = None,
        chirality_atom_indices: Optional[torch.Tensor] = None,
        chirality_types: Optional[torch.Tensor] = None,
        chirality_mask: Optional[torch.Tensor] = None,
        bond_atom1_indices: Optional[torch.Tensor] = None,
        bond_atom2_indices: Optional[torch.Tensor] = None,
        bond_types: Optional[torch.Tensor] = None,
        bond_stereo_types: Optional[torch.Tensor] = None,
        bond_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
         
    ) -> SequenceClassifierOutput:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            atom_indices=atom_indices,
            atom_mask=atom_mask,
            distances=distances,
            distance_mask=distance_mask,
            chirality_atom_indices=chirality_atom_indices,
            chirality_types=chirality_types,
            chirality_mask=chirality_mask,
            bond_atom1_indices=bond_atom1_indices,
            bond_atom2_indices=bond_atom2_indices,
            bond_types=bond_types,
            bond_stereo_types=bond_stereo_types,
            bond_mask=bond_mask,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        if self.use_pooler_for_classification and outputs[1] is not None:
            pooled_output = outputs[1]
        else:
            pooled_output = outputs[0][:, 0]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        # === Forward pass on AUGMENTED input (SYNCHRONOUS token and feature exchange) ===
        augmented_inputs = self.augment_all_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            atom_indices=atom_indices,
            atom_mask=atom_mask,
            distances=distances,
            distance_mask=distance_mask,
            chirality_atom_indices=chirality_atom_indices,
            chirality_types=chirality_types,
            chirality_mask=chirality_mask,
            bond_atom1_indices=bond_atom1_indices,
            bond_atom2_indices=bond_atom2_indices,
            bond_types=bond_types,
            bond_stereo_types=bond_stereo_types,
            bond_mask=bond_mask,
        )
        
        outputs_aug = self.bert(
            input_ids=augmented_inputs['input_ids'],
            attention_mask=augmented_inputs['attention_mask'],
            token_type_ids=augmented_inputs['token_type_ids'],
            position_ids=augmented_inputs['position_ids'],
            atom_indices=augmented_inputs['atom_indices'],
            atom_mask=augmented_inputs['atom_mask'],
            distances=augmented_inputs['distances'],
            distance_mask=augmented_inputs['distance_mask'],
            chirality_atom_indices=augmented_inputs['chirality_atom_indices'],
            chirality_types=augmented_inputs['chirality_types'],
            chirality_mask=augmented_inputs['chirality_mask'],
            bond_atom1_indices=augmented_inputs['bond_atom1_indices'],
            bond_atom2_indices=augmented_inputs['bond_atom2_indices'],
            bond_types=augmented_inputs['bond_types'],
            bond_stereo_types=augmented_inputs['bond_stereo_types'],
            bond_mask=augmented_inputs['bond_mask'],
            head_mask=head_mask,
            inputs_embeds=None,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        # print("=== ORIGINAL input_ids ===")
        # print(input_ids[0].tolist())

        # print("=== distances ===")
        # # print(distances[0].tolist())
        # print(distances[0][1].tolist())
        # print(distances[0][2].tolist())
        # print(distances[0][3].tolist())
        # print(distances[0][4].tolist())
        # print(distances[0][5].tolist())
        # print(distances[0][6].tolist())
        # print(distances[0][7].tolist())
        # print(distances[0][8].tolist())
        
        # print("=== AUG input_ids ===")
        # print(augmented_inputs['input_ids'][0].tolist())

        # print("=== AUG distances ===")
        # print(augmented_inputs['distances'][0][1].tolist())
        # print(augmented_inputs['distances'][0][2].tolist())
        # print(augmented_inputs['distances'][0][3].tolist())
        # print(augmented_inputs['distances'][0][4].tolist())
        # print(augmented_inputs['distances'][0][5].tolist())
        # print(augmented_inputs['distances'][0][6].tolist())
        # print(augmented_inputs['distances'][0][7].tolist())
        # print(augmented_inputs['distances'][0][8].tolist())
      

        if self.use_pooler_for_classification and outputs_aug[1] is not None:
            pooled_output_aug = outputs_aug[1]
        else:
            pooled_output_aug = outputs_aug[0][:, 0]
        pooled_output_aug = self.dropout(pooled_output_aug)
        logits_aug = self.classifier(pooled_output_aug)
      
        # === Compute loss ===
        loss = None
        if labels is not None:
            if self.num_labels == 1:
                # Regression task
                loss_fct = nn.MSELoss()
                loss_original = loss_fct(logits.squeeze(), labels.squeeze())
                loss_augmented = loss_fct(logits_aug.squeeze(), labels.squeeze())
            else:
                # Classification task
                loss_fct = nn.CrossEntropyLoss()
                loss_original = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
                loss_augmented = loss_fct(logits_aug.view(-1, self.num_labels), labels.view(-1))
            
            # Average the losses from original and augmented inputs
            loss = (loss_original + loss_augmented) / 2
        
        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output
        
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


import torch.nn.functional as F


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss.
    
    Reference: "Supervised Contrastive Learning" (https://arxiv.org/abs/2004.11362)
    
    This loss encourages representations of samples with the same label to be similar,
    while pushing apart representations of samples with different labels.
    """
    
    def __init__(self, temperature: float = 0.07):
        """
        Args:
            temperature: Temperature scaling factor for softmax (default: 0.07)
        """
        super().__init__()
        self.temperature = temperature

    def nt_xent_loss(self, anchor: torch.Tensor, target: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Normalized Temperature-scaled Cross Entropy Loss.
        
        Args:
            anchor: (batch_size, hidden_dim) Feature vectors from original input
            target: (batch_size, hidden_dim) Feature vectors from augmented input
            labels: (batch_size,) Class labels
            
        Returns:
            Scalar contrastive loss
        """
        with torch.no_grad():
            labels = labels.unsqueeze(-1)
            mask = torch.eq(labels, labels.transpose(0, 1))
            # Delete diagonal elements
            mask = mask ^ torch.diag_embed(torch.diag(mask))
        
        # Compute logits
        anchor_dot_target = torch.einsum('bd,cd->bc', anchor, target) / self.temperature
        # Delete diagonal elements
        anchor_dot_target = anchor_dot_target - torch.diag_embed(torch.diag(anchor_dot_target))
        
        # For numerical stability
        logits_max, _ = torch.max(anchor_dot_target, dim=1, keepdim=True)
        logits = anchor_dot_target - logits_max.detach()
        
        # Compute log prob
        exp_logits = torch.exp(logits)
        # Mask out positives
        logits = logits * mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)
        
        # In case that mask.sum(1) is zero
        mask_sum = mask.sum(dim=1)
        mask_sum = torch.where(mask_sum == 0, torch.ones_like(mask_sum), mask_sum)
        
        # Compute log-likelihood
        pos_logits = (mask * log_prob).sum(dim=1) / mask_sum.detach()
        loss = -1 * pos_logits.mean()
        return loss

    def forward(self, anchor: torch.Tensor, target: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            anchor: (batch_size, hidden_dim) Feature vectors from original input
            target: (batch_size, hidden_dim) Feature vectors from augmented input
            labels: (batch_size,) Class labels
            
        Returns:
            Scalar contrastive loss
        """
        # Normalize the input features
        anchor = F.normalize(anchor, dim=-1)
        target = F.normalize(target, dim=-1)
        return self.nt_xent_loss(anchor, target, labels)


class BertForSequenceClassificationWithAtomIndexAndSupCon(BertPreTrainedModel):
    """
    BERT for Sequence Classification with Atom Index, Distance, Chirality, Bond Embeddings,
    Token Exchange Data Augmentation, AND Supervised Contrastive Learning.
    
    This class combines:
    1. Atom Index embeddings for functional group representation
    2. Token exchange for order-invariant learning (A+B>>C+D becomes B+A>>D+C)
    3. Supervised contrastive loss to cluster same-class reactions together
    
    Loss = 0.8 * classification_loss + 0.2 * contrastive_loss
    
    Token IDs (from vocab.txt):
    - [CLS] = 12
    - [SEP] = 13
    - '.' (molecule separator) = 19
    - '>>' (reaction arrow) = 61
    """
    
    # Token IDs from vocab.txt
    CLS_TOKEN_ID = 12
    SEP_TOKEN_ID = 13
    DOT_TOKEN_ID = 20  # '.' molecule separator; fixed for vocab with [FG_MASK]
    ARROW_TOKEN_ID = 62  # '>>' reaction arrow; fixed for vocab with [FG_MASK]
    
    def __init__(
        self,
        config: BertConfig,
        max_atom_idx: int = 560,
        max_distance: int = 360,
        temperature: float = 0.07,
        cls_loss_weight: float = 0.8,
        con_loss_weight: float = 0.2
    ):
        """
        Args:
            config: BERT configuration
            max_atom_idx: Maximum atom index value
            max_distance: Maximum topological distance value
            temperature: Temperature for contrastive loss (default: 0.07)
            cls_loss_weight: Weight for classification loss (default: 0.8)
            con_loss_weight: Weight for contrastive loss (default: 0.2)
        """
        super().__init__(config)
        self.num_labels = config.num_labels
        self.max_atom_idx = max_atom_idx
        self.max_distance = max_distance
        # V1 behavior: default to CLS token features, with optional pooler fallback.
        self.use_pooler_for_classification = getattr(config, "use_pooler_for_classification", False)
        self.temperature = temperature
        self.cls_loss_weight = cls_loss_weight
        self.con_loss_weight = con_loss_weight
        
        self.bert = BertModelWithAtomIndex(config, max_atom_idx, max_distance, add_pooling_layer=True)
        self.dropout = nn.Dropout(0.5)  # Higher dropout as in cl_loss.py
        self.cls_head = nn.Linear(config.hidden_size, 768)  # Feature projection head
        self.classifier = nn.Linear(768, config.num_labels)
        
        # Supervised contrastive loss
        self.supcon_loss_fn = SupConLoss(temperature)
        
        self.post_init()
    
    def swap_commas(self, part: list) -> list:
        """Reuse the same swap_commas logic from TokenExchange class"""
        return BertForSequenceClassificationWithAtomIndexAndTokenExchange.swap_commas(self, part)

    def augment_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Reuse the same augment_input_ids logic"""
        return BertForSequenceClassificationWithAtomIndexAndTokenExchange.augment_input_ids(self, input_ids)

    def augment_all_inputs(self, **kwargs) -> dict:
        """Synchronously augment all input tensors"""
        return BertForSequenceClassificationWithAtomIndexAndTokenExchange.augment_all_inputs(self, **kwargs)

    

    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        atom_indices: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
        distances: Optional[torch.Tensor] = None,
        distance_mask: Optional[torch.Tensor] = None,
        chirality_atom_indices: Optional[torch.Tensor] = None,
        chirality_types: Optional[torch.Tensor] = None,
        chirality_mask: Optional[torch.Tensor] = None,
        bond_atom1_indices: Optional[torch.Tensor] = None,
        bond_atom2_indices: Optional[torch.Tensor] = None,
        bond_types: Optional[torch.Tensor] = None,
        bond_stereo_types: Optional[torch.Tensor] = None,
        bond_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> SequenceClassifierOutput:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        # === Forward pass on ORIGINAL input ===
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            atom_indices=atom_indices,
            atom_mask=atom_mask,
            distances=distances,
            distance_mask=distance_mask,
            chirality_atom_indices=chirality_atom_indices,
            chirality_types=chirality_types,
            chirality_mask=chirality_mask,
            bond_atom1_indices=bond_atom1_indices,
            bond_atom2_indices=bond_atom2_indices,
            bond_types=bond_types,
            bond_stereo_types=bond_stereo_types,
            bond_mask=bond_mask,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        if self.use_pooler_for_classification and outputs[1] is not None:
            pooled_output = outputs[1]
        else:
            pooled_output = outputs[0][:, 0]
        cls_feats = self.cls_head(pooled_output)  # Project to 768-dim for contrastive loss
        cls_feats_dropout = self.dropout(cls_feats)
        logits = self.classifier(cls_feats_dropout)
        
        # === Forward pass on AUGMENTED input (SYNCHRONOUS token and feature exchange) ===
        augmented_inputs = self.augment_all_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            atom_indices=atom_indices,
            atom_mask=atom_mask,
            distances=distances,
            distance_mask=distance_mask,
            chirality_atom_indices=chirality_atom_indices,
            chirality_types=chirality_types,
            chirality_mask=chirality_mask,
            bond_atom1_indices=bond_atom1_indices,
            bond_atom2_indices=bond_atom2_indices,
            bond_types=bond_types,
            bond_stereo_types=bond_stereo_types,
            bond_mask=bond_mask,
        )
        
        outputs_aug = self.bert(
            input_ids=augmented_inputs['input_ids'],
            attention_mask=augmented_inputs['attention_mask'],
            token_type_ids=augmented_inputs['token_type_ids'],
            position_ids=augmented_inputs['position_ids'],
            atom_indices=augmented_inputs['atom_indices'],
            atom_mask=augmented_inputs['atom_mask'],
            distances=augmented_inputs['distances'],
            distance_mask=augmented_inputs['distance_mask'],
            chirality_atom_indices=augmented_inputs['chirality_atom_indices'],
            chirality_types=augmented_inputs['chirality_types'],
            chirality_mask=augmented_inputs['chirality_mask'],
            bond_atom1_indices=augmented_inputs['bond_atom1_indices'],
            bond_atom2_indices=augmented_inputs['bond_atom2_indices'],
            bond_types=augmented_inputs['bond_types'],
            bond_stereo_types=augmented_inputs['bond_stereo_types'],
            bond_mask=augmented_inputs['bond_mask'],
            head_mask=head_mask,
            inputs_embeds=None,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )


        # print("=== ORIGINAL input_ids ===")
        # print(input_ids[0].tolist())

        # print("=== distances ===")
        # # print(distances[0].tolist())
        # print(distances[0][1].tolist())
        # print(distances[0][2].tolist())
        # print(distances[0][3].tolist())
        # print(distances[0][4].tolist())
        # print(distances[0][5].tolist())
        # print(distances[0][6].tolist())
        # print(distances[0][7].tolist())
        # print(distances[0][8].tolist())
        
        # print("=== AUG input_ids ===")
        # print(augmented_inputs['input_ids'][0].tolist())

        # print("=== AUG distances ===")
        # print(augmented_inputs['distances'][0][1].tolist())
        # print(augmented_inputs['distances'][0][2].tolist())
        # print(augmented_inputs['distances'][0][3].tolist())
        # print(augmented_inputs['distances'][0][4].tolist())
        # print(augmented_inputs['distances'][0][5].tolist())
        # print(augmented_inputs['distances'][0][6].tolist())
        # print(augmented_inputs['distances'][0][7].tolist())
        # print(augmented_inputs['distances'][0][8].tolist())
        
        if self.use_pooler_for_classification and outputs_aug[1] is not None:
            pooled_output_aug = outputs_aug[1]
        else:
            pooled_output_aug = outputs_aug[0][:, 0]
        cls_feats_aug = self.cls_head(pooled_output_aug)
        cls_feats_aug_dropout = self.dropout(cls_feats_aug)
        logits_aug = self.classifier(cls_feats_aug_dropout)
        
        # === Compute losses ===
        loss = None
        if labels is not None:
            if self.num_labels == 1:
                # Regression task
                loss_fct = nn.MSELoss()
                cls_loss_1 = loss_fct(logits.squeeze(), labels.squeeze())
                cls_loss_2 = loss_fct(logits_aug.squeeze(), labels.squeeze())
                classification_loss = (cls_loss_1 + cls_loss_2) / 2
                contrastive_loss = torch.tensor(0.0, device=logits.device)
            else:
                # Classification task
                loss_fct = nn.CrossEntropyLoss()
                cls_loss_1 = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
                cls_loss_2 = loss_fct(logits_aug.view(-1, self.num_labels), labels.view(-1))
                classification_loss = (cls_loss_1 + cls_loss_2) / 2
                
                # Supervised contrastive loss between original and augmented features
                contrastive_loss = self.supcon_loss_fn(cls_feats, cls_feats_aug, labels)
            
            # Combine losses: 0.8 * classification + 0.2 * contrastive
            loss = self.cls_loss_weight * classification_loss + self.con_loss_weight * contrastive_loss
        
        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output
        
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
