import os, yaml, re, warnings
import itertools as itr
import multiprocessing as mp
from argparse import ArgumentParser, Namespace
from functools import partial
from collections.abc import Callable, Container, Sequence
from collections import defaultdict
from logging import getLogger
from pathlib import Path as _Path
from typing import Literal
import numpy as np, pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import LambdaLR
from torch.distributions import Dirichlet
from rdkit import Chem
from rdkit.Chem.rdchem import BondType
from scipy.spatial.transform import Rotation as R
from scipy.optimize import linear_sum_assignment
from egnn_pytorch import EGNN
from src.utils.logger import get_logger, add_file_handler
from src.utils.random import set_random_seed
from src.fm.train import train_fm, Path, FMModel, Loss, Streamer
from src.fm.utils import Optimizer, Streamers, LogStepStreamer, SaveModelStreamer, SaveLossStreamer, SaveGradStreamer, LogCallStreamer, AmpContainer, RepeatContainer, CatContainer, StepStopCriterion
from src.data.datasets.unimol import UniMolLigandDataset
from mol.graph_attn import get_dist, AbsCoordEmbedding, GraphAttnLayer

# Data
Mol = tuple[Tensor, Tensor, Tensor, Tensor] # atoms, coords, charges, bond

with open(_Path(__file__).parent / "atoms.txt") as f:
    ATOMS = f.read().splitlines()
MAX_ABS_CHARGE = 4
BONDS = list(BondType.names.values())

def get_random_rotation_matrix(rng: np.random.Generator) -> Tensor:
    # get axes
    axes = []
    while(len(axes) < 2):
        new_axis = rng.random(3)*2-1.0
        new_norm = np.sqrt(np.sum(new_axis**2))
        if (new_norm < 0.1 or 1 <= new_norm): continue
        new_axis = new_axis / new_norm
        if np.any([np.abs(np.sum(axis*new_axis)) >= 0.9 for axis in axes]):
            continue
        axes.append(new_axis)

    # get rotation matrix
    axis0, axis1b = axes
    axis1 = np.cross(axis0, axis1b)
    axis1 = axis1 / np.linalg.norm(axis1)
    axis2 = np.cross(axis0, axis1)
    axis2 = axis2 / np.linalg.norm(axis2)
    return torch.tensor(np.array([axis0, axis1, axis2]), dtype=torch.float)

def _permute_rotate_ot(coord0: Tensor, coord1: Tensor) -> Tensor:
    coord0 = coord0.numpy()
    coord1 = coord1.numpy()
    dist = np.sqrt(np.abs((coord1**2).sum(axis=1)[:, np.newaxis]+(coord0**2).sum(axis=1)[np.newaxis,:] - np.matmul(coord1, coord0.T)*2)) # [N1, N0]
    _, col_ind = linear_sum_assignment(dist)
    coord0 = coord0[col_ind]
    rotation, _ = R.align_vectors(coord1, coord0)
    coord0 = rotation.apply(coord0)
    coord0 = torch.tensor(coord0, dtype=torch.float)    
    return coord0

def centerize(coord: Tensor) -> Tensor:
    return coord - coord.mean(dim=0)

def extend_tensor(x: Tensor, fill_value: int|float, n: int, dim: int=0):
    shape = list(x.shape)
    shape[dim] = n-shape[dim]
    return torch.cat([x, torch.full(shape, fill_value, dtype=x.dtype, device=x.device)], dim=dim)

class MolDataset(Dataset[tuple[Mol, Mol]]):
    logger = getLogger(f"{__module__}.{__qualname__}")
    def __init__(self, mol_data: Dataset[Chem.Mol], n_atom: int,
        init_atom: Literal['mask', 'pad', 'random'], 
        init_bond: Literal['mask', 'pad', 'random'], 
        bond_none: Literal['mask', 'none', 'pad'],
        padding: Literal['pad_random_ot', 'pad_ot_same', 'pad_ignore', 'ignore'],
        continuous: bool,
        init_coord_std: float, 
        init_charge_std: float,
    ):
        """
        Parameters
        ----------
        init_coord_std: 
            Used for both padded atoms of data1 and all atoms of data0
        init_atom, init_bond:
            'mask': All token at t=0 is MASK (not PAD at t=1).
            'pad': All token at t=0 is PAD.
            'random': All atoms are randomly initialized (including PAD).
        padding: 
            'pad_random_ot': Add random coord to data0 and data1 -> OT in all atoms (previous default)
            'pad_ot_same': OT in molecule -> same random coord to data0 and data1
            'pad_ignore': OT in molecule -> same random coord to data0 and data1, ignore at loss
            'ignore': No padding atom, ignore padded area at both model and loss.
        """
        ## constructor parameters
        self.mol_data = mol_data
        self.n_atom = n_atom
        self.init_coord_std = init_coord_std
        self.init_charge_std = init_charge_std # continuous only
        self.padding = padding
        self.continuous = continuous
        self.rng = np.random.default_rng(0)
        ## atom tokens
        self.atoms = ['PAD']+ATOMS
        if init_atom == 'MASK':
            self.atoms.append('MASK')
        self.atom2idx = {atom: i for i, atom in enumerate(self.atoms)}
        self.init_atom_idx = None if init_atom == 'random' \
            else self.atom2idx[{'mask': 'MASK', 'pad': 'PAD'}[init_atom]]
        self.n_atom_idx = len(self.atoms)
        ## bond tokens
        self.bonds = ['PAD']
        if bond_none == 'none':
            self.bonds.append('None')
        self.bonds += BONDS
        if init_bond == 'mask' or bond_none == 'mask':
            self.bonds.append('MASK')
        self.bond2idx = {bond: i for i, bond in enumerate(self.bonds)}
        self.init_bond_idx = None if init_bond == 'random' \
            else self.bond2idx[{'mask': 'MASK', 'pad': 'PAD'}[init_bond]]
        self.bond_none_idx = self.bond2idx[{'mask': 'MASK', 'none': 'None', 'pad': 'PAD'}[bond_none]]
        self.n_bond_idx = len(self.bond2idx)
        self.n_charge_idx = MAX_ABS_CHARGE*2+1

    def _random_coord(self, n: int, centerize: bool) -> Tensor:
        x = torch.randn((n, 3), dtype=torch.float)*self.init_coord_std
        if centerize:
            x -= torch.mean(x, dim=0)
        return x

    def __getitem__(self, idx: int):

        # get raw mol
        mol = self.mol_data[idx]
        mol = Chem.AddHs(mol)

        # get n_mol_atom
        n_mol_atom = mol.GetNumAtoms()
        if n_mol_atom > self.n_atom:
            raise ValueError(f"{n_mol_atom=} > {self.n_atom=}")
        n_pad_atom = self.n_atom - n_mol_atom

        # data1
        atom1 = torch.tensor([self.atom2idx[mol.GetAtomWithIdx(i).GetSymbol()] for i in range(n_mol_atom)], dtype=torch.long)
        coord1 = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float)
        coord1 = centerize(coord1)
        coord1 = torch.matmul(coord1, get_random_rotation_matrix(self.rng))
        charge1 = torch.tensor([mol.GetAtomWithIdx(i).GetFormalCharge() for i in range(n_mol_atom)], dtype=torch.long)
        bond1 = torch.full((n_mol_atom, n_mol_atom), fill_value=self.bond_none_idx, dtype=torch.long)
        for idx0, idx1 in itr.combinations(range(n_mol_atom), 2):
            b = mol.GetBondBetweenAtoms(idx0, idx1)
            if b is not None:
                bond1[idx0, idx1] = bond1[idx1, idx0] = self.bond2idx[b.GetBondType()]
        # OT: be careful not to disturb distribution at t=0 (especially about centerization)
        atom0, coord0, charge0, bond0 = self.sample0(n_mol_atom if self.padding == 'ignore' else None)
        if self.padding != 'ignore':
            atom1 = extend_tensor(atom1, self.atom2idx['PAD'], self.n_atom)
            charge1 = extend_tensor(charge1, 0.0, self.n_atom)
            bond1 = extend_tensor(bond1, self.bond2idx['PAD'], self.n_atom, 0)
            bond1 = extend_tensor(bond1, self.bond2idx['PAD'], self.n_atom, 1)
        if self.continuous:
            atom1 = F.one_hot(atom1, num_classes=self.n_atom_idx).to(torch.float)
            bond1 = F.one_hot(bond1, num_classes=self.n_bond_idx).to(torch.float)
            charge1 = charge1.to(torch.float)
        else:
            if (max_charge:=torch.max(charge1).item()) > MAX_ABS_CHARGE:
                self.logger.warning(f"[{idx}] {max_charge=}")
            if (min_charge:=torch.min(charge1).item()) < -MAX_ABS_CHARGE:
                self.logger.warning(f"[{idx}] {min_charge=}")
            charge1.clamp_(-MAX_ABS_CHARGE, MAX_ABS_CHARGE).add_(MAX_ABS_CHARGE)


        

        if self.padding == 'pad_random_ot':
            coord1 = torch.cat([coord1, self._random_coord(n_pad_atom, True)])
            coord0 = _permute_rotate_ot(coord0, coord1)
        elif self.padding == 'pad_ot_same':
            coord0, pad_coord0 = torch.split(coord0, [n_mol_atom, n_pad_atom])
            coord0 = _permute_rotate_ot(coord0, coord1)
            coord0 = torch.cat([coord0, pad_coord0])
            coord1 = torch.cat([coord1, pad_coord0])
        elif self.padding == 'pad_same_ot':
            coord1 = torch.cat([coord1, coord0[:n_pad_atom]])
            coord0 = _permute_rotate_ot(coord0, coord1)
        elif self.padding == 'pad_same_center_ot':
            coord1 = torch.cat([coord1, centerize(coord0[:n_pad_atom])])
            coord0 = _permute_rotate_ot(coord0, coord1)
        elif self.padding == 'ignore':
            coord0 = _permute_rotate_ot(coord0, coord1)
        else:
            raise ValueError(f"{self.padding=}")
        return (atom0, coord0, charge0, bond0), (atom1, coord1, charge1, bond1)

    def __len__(self):
        return len(self.mol_data)

    def idx2charge(self, idx: int):
        return idx-MAX_ABS_CHARGE

    def sample0(self, n_atom: int|None=None) -> Mol:
        # n_atom
        if self.padding == 'ignore':
            if n_atom is None:
                mol = self.mol_data[self.rng.integers(len(self.mol_data))]
                mol = Chem.AddHs(mol)
                n_atom = mol.GetNumAtoms()
        else:
            assert n_atom is None
            n_atom = self.n_atom
        # sample
        coord0 = self._random_coord(n_atom, True)
        uind0, uind1 = torch.triu_indices(n_atom, n_atom)
        if self.continuous:
            atom0 = Dirichlet(torch.ones(self.n_atom_idx)).sample((n_atom,))
            charge0 = torch.randn((n_atom,), dtype=torch.float)*self.init_charge_std
            bond0 = torch.zeros((n_atom, n_atom, self.n_bond_idx), dtype=torch.float)
            bond0[uind0, uind1] = bond0[uind1, uind0] = Dirichlet(torch.ones(self.n_bond_idx)).sample(((n_atom*(n_atom+1))//2,))
        else:
            atom0 = torch.multinomial(self.atom_init_prob(), num_samples=n_atom, replacement=True)
            charge0 = torch.multinomial(self.charge_init_prob(), num_samples=n_atom, replacement=True)
            bond0 = torch.zeros((n_atom, n_atom), dtype=torch.long)
            bond0[uind0, uind1] = bond0[uind1, uind0] = torch.multinomial(self.bond_init_prob(), num_samples=len(uind0), replacement=True)
        return atom0, coord0, charge0, bond0

    def atom_init_prob(self) -> Tensor:
        if self.init_atom_idx is None:
            prob = torch.full((self.n_atom_idx,), fill_value=1/self.n_atom_idx, dtype=torch.float)
        else:
            prob = torch.zeros((self.n_atom_idx,), dtype=torch.float)
            prob[self.init_atom_idx] = 1.0
        return prob
    def bond_init_prob(self) -> Tensor:
        if self.init_bond_idx is None:
            prob = torch.full((self.n_bond_idx,), fill_value=1/self.n_bond_idx, dtype=torch.float)
        else:
            prob = torch.zeros((self.n_bond_idx,), dtype=torch.float)
            prob[self.init_bond_idx] = 1.0
        return prob
    def charge_init_prob(self) -> Tensor:
        prob = torch.zeros((self.n_charge_idx,), dtype=torch.float)
        prob[MAX_ABS_CHARGE] = 1.0
        return prob

class PathSampleDataset[D, Tgt, BPred](Dataset):
    def __init__(self, dataset: Dataset[tuple[D, D]], path: Path[D, Tgt, BPred], ts: list[float]):
        self.dataset = dataset
        self.path = path
        self.ts = ts
        assert (self.ts[0], self.ts[-1]) == (0.0, 1.0)

    def __getitem__(self, idx):
        data0, data1 = self.dataset[idx]
        t = np.random.choice(self.ts[:-1])
        data, tgt = self.path.sample(data0, data1, t)
        return data, t, tgt

    def __len__(self):
        return len(self.dataset)

ERROR_FORMATS = {
    'large_mol': (ValueError, re.compile(r"n_mol_atom=(\d+) > self\.n_atom=(\d+)")), 
    'no_atom': (KeyError, re.compile(r"[A-Z][a-z]?")),
}
class ErrorNoneDataset(Dataset):
    logger = getLogger(f"{__module__}.{__qualname__}")

    def __init__(self, dataset: Dataset, raise_unknown: bool):
        self.dataset = dataset
        self.raise_unknown = raise_unknown
        self.error_count = defaultdict(int)
        self.n = 0
        self.log_ns = AmpContainer(1000)
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx: int):
        if idx < 0 or len(self) <= idx:
            raise IndexError
        try:
            item = self.dataset[idx]
        except RuntimeWarning as e:
            raise e
        except Exception as e:
            for ename, (ecls, earg) in ERROR_FORMATS.items():
                if isinstance(e, ecls) and re.fullmatch(earg, e.args[0]):
                    self.error_count[ename] += 1
                    break
            else:
                if self.raise_unknown:
                    raise e
                self.logger.warning(f"Unknown error: {type(e)}{e.args}")
            item = None

        self.n += 1
        if self.n in self.log_ns:
            self.logger.debug(f"Error in {self.n} __getitem__:")
            for ename, ecount in sorted(self.error_count.items(), key=lambda x: -x[1]):
                self.logger.debug(f"    {ename}: {ecount}")
        return item

# Path
class DenoiseDiscPath(Path[Tensor, Tensor, Tensor]):
    """
    D: [L]
    Tgt: [L]
    BPred: [B, L, V] logits
    V = n_atom_idx
    
    """
    def __init__(self, init_prob: Tensor, kappa: Callable[[float], float], alpha: Callable[[float, float], float]|None=None):
        self.k = kappa
        self.alpha = alpha
        self.init_prob = init_prob
    def sample(self, data0, data1, t):
        k = self.k(t)
        # data
        data = data0.clone().detach()
        r = torch.rand_like(data, dtype=torch.float)
        is_data1 = r < k
        data[is_data1] = data1[is_data1]
        return data, data1
    def update(self, datas, bpred, t0, t1):
        k0 = self.k(t0)
        k1 = self.k(t1)
        a = self.alpha(t0, t1)
        assert a <= (1-k1)/(1-k0), f"Invalid alpha at {t0=}: {a=}. {(1-k1)/(1-k0)=}"
        p_pred = (k1-k0)/(1-k0)+a*k0
        p_backward = a*(1-k0)
        for idx, data in enumerate(datas):
            r = torch.rand_like(data, dtype=torch.float, device=data.device)
            is_pred = r < p_pred
            if torch.any(is_pred):
                prob = F.softmax(bpred[idx][is_pred], dim=-1)
                data[is_pred] = torch.multinomial(prob, num_samples=1).squeeze(-1).to(data.device)
            is_backward = (p_pred <= r) & (r < p_pred+p_backward)
            if torch.any(is_backward):
                data[is_backward] = torch.multinomial(self.init_prob, num_samples=is_backward.sum(), replacement=True).to(data.device)
        return datas
    def criterion(self, targets, bpred):
        B, N, V = bpred.shape
        btarget = torch.cat(targets).to(bpred.device) # [B*N, ]
        bpred = bpred.reshape(B*N, V)
        loss = F.cross_entropy(bpred, btarget)
        return Loss([loss], ['loss'], [1.0])

class SymPath(Path[Tensor, Tensor, Tensor]):
    def __init__(self, raw_path: DenoiseDiscPath):
        self.raw_path = raw_path
    def sample(self, data0, data1, t):
        N, _ = data0.shape
        assert data0.shape == data1.shape == (N, N)
        assert torch.all(data0 == data0.T)
        assert torch.all(data1 == data1.T)
        uind0, uind1 = torch.triu_indices(N, N, device=data0.device)
        udata, _ = self.raw_path.sample(data0[uind0, uind1], data1[uind0, uind1], t)
        data = torch.zeros_like(data0)
        data[uind0, uind1] = data[uind1, uind0] = udata
        tgt = data1[uind0, uind1]
        return data, tgt
    def update(self, datas, bpred, t0, t1):
        N, _ = datas[0].shape
        uind0, uind1 = torch.triu_indices(N, N, device=datas[0].device)
        udatas = self.raw_path.update(
            [data[uind0, uind1] for data in datas],
            ((bpred+bpred.transpose(-2, -3))/2)[:, uind0, uind1], t0, t1
        )
        for b in range(len(datas)):
            datas[b][uind0, uind1] = datas[b][uind1, uind0] = udatas[b]
        return datas
    def criterion(self, targets, bpred):
        B, N, _, V = bpred.shape
        uind0, uind1 = torch.triu_indices(N, N, device=bpred.device)
        bpred = ((bpred+bpred.transpose(-2, -3))*0.5)[:, uind0, uind1, :]
        return self.raw_path.criterion(targets, bpred)

class DenoiseContPath(Path[Tensor, tuple[float, Tensor], Tensor]):
    def __init__(self, kappa: Callable[[float], float], weight_by_kappa: bool):
        self.kappa = kappa
        self.weight_by_kappa = weight_by_kappa
    def sample(self, data0, data1, t):
        k = self.kappa(t)
        data = data0*(1-k)+data1*k
        return data, (t, data1)
    def update(self, datas, bpred, t0, t1):
        bpred = bpred.to(datas[0].device)
        k0 = self.kappa(t0)
        k1 = self.kappa(t1)
        datas = [data+(bpred[b]-data)*(k1-k0)/(1-k0) for b, data in enumerate(datas)]
        return datas
    def criterion(self, targets: list[Tensor], bpred: Tensor):
        ts, targets = zip(*targets)
        btarget = torch.stack(targets).to(bpred.device)
        assert btarget.dtype == torch.float and bpred.dtype == torch.float, f"{btarget.dtype=} {bpred.dtype=}"
        if self.weight_by_kappa:
            B, *tgt_shape = btarget.shape
            ks = torch.tensor([self.kappa(t) for t in ts]).to(bpred.device)
            loss = torch.mean(F.mse_loss(bpred, btarget, reduction='none') * 1/(1-ks.reshape(B, *[1 for t in tgt_shape]))**2)
        else:
            loss = F.mse_loss(bpred, btarget, reduction='mean')
        return Loss([loss], ['loss'], [1.0])

class VectorContPath(Path[Tensor, Tensor, Tensor]):
    def __init__(self, kappa: Callable[[float], float], dt: float):
        self.kappa = kappa
        self.dt = dt
    def sample(self, data0, data1, t):
        k = self.kappa(t)
        k1 = self.kappa(t+self.dt)
        data = data0*(1-k)+data1*k
        vec = (data1-data0)*(k1-k)
        return data, vec
    def update(self, datas, bpred, t0, t1):
        bpred = bpred.to(datas[0].device)
        k0 = self.kappa(t0)
        k1 = self.kappa(t1)
        k0_dt = self.kappa(t0+self.dt)
        datas = [data+bpred[b]*(k1-k0)/(k0_dt-k0) for b, data in enumerate(datas)]
        return datas
    def criterion(self, targets, bpred):
        btarget = torch.stack(targets).to(bpred.device)
        loss = F.mse_loss(bpred, btarget)
        return Loss([loss], ['loss'], [1.0])

class TuplePath(Path):
    def __init__(self, paths: list[Path], names: list[str], weights: list[float]):
        self.paths = paths
        self.names = names
        self.weights = weights
    def sample(self, data0, data1, t):
        outs = [path.sample(d0, d1, t) for path, d0, d1 in zip(self.paths, data0, data1)]
        return tuple(zip(*outs))
    def update(self, datas, bpred, t0, t1):
        p2datas = list(zip(*datas))
        datas = [path.update(datas, bpred0, t0, t1) for path, datas, bpred0
                in zip(self.paths, p2datas, bpred)] # [P, B]
        return list(zip(*datas)) # [B, P]
    def criterion(self, targets, bpred):
        """
        targets: [n_data, n_path]
        bpred: [n_path]
        """
        targets = list(zip(*targets)) # [n_path, n_data]
        losses = [path.criterion(ts, bp) for path, ts, bp in zip(self.paths, targets, bpred)]
        loss = Loss.cat(losses, self.names, self.weights)
        return loss

def cubic_kappa(t: float, linear: float, a: float, b: float):
    """
    常に k'(t) >= 0 となる条件: 
        linear=1.0, 概ね -1 <= a <= 2, -2 <= b <= 1 の領域 (より少し大きい)
        ... Appendix D. で探索していた範囲
    (linear, a, b) = (1, -1, -1) で f(t) = t^2 になる。
    aが前半, bが後半を増やす。
    """
    return t*linear+t*(1-t)**2*a+t**2*(1-t)*b

# Model
## Head
class GraphHead(nn.Module):
    def __call__(self, x_node_inv: Tensor, x_node_equiv: Tensor|None, x_pair: Tensor|None, coord: Tensor):
        """
        Parameters
        ----------
        x_node_inv: [B, N, node_inv_size]
            rotation-invariant, translation-invariant
        x_node_equiv: [B, N, 3]
            rotation-equivariant, translation-equivariant
        x_pair: [B, N, N, pair_size]
            rotation, translation-invariant
        coord: [B, N, 3]
            input coord (rotation, translation-equivariant)

        Notes
        -----
        Some of the inputs can be None according to the backbone.
        Choose proper head dependent on the backbone.
        """
        return super().__call__(x_node_inv, x_node_equiv, x_pair, coord)

    def forward(self, x_node_inv: Tensor, x_node_equiv: Tensor|None, x_pair: Tensor|None, coord: Tensor):
        raise NotImplementedError
    
class NodeInvHead(nn.Sequential, GraphHead):
    def forward(self, x_node_inv, x_node_equiv, x_pair, coord):
        return super().forward(x_node_inv)

class CombInvHead(nn.Sequential, GraphHead):
    def forward(self, x_node_inv, x_node_equiv, x_pair, coord):
        x_pair = (x_pair+x_pair.transpose(-2, -3))*0.5
        return super().forward(x_pair)

class IgnoreCombHead(GraphHead):
    def __init__(self, item_shape: Sequence[int]):
        super().__init__()
        self.item_shape = tuple(item_shape)
    def forward(self, x_node_inv, x_node_equiv, x_pair, coord):
        B, N, D = x_node_inv.shape
        return torch.zeros((B,N,N)+self.item_shape).to(x_node_inv)

class RawCoordHead(GraphHead):
    def __init__(self, centerize: bool, t_inv: bool):
        super().__init__()
        self.centerize = centerize
    def forward(self, x_node_inv, x_node_equiv, x_pair, coord):
        if self.centerize:
            x_node_equiv = x_node_equiv-torch.mean(x_node_equiv, dim=1, keepdim=True)
        return x_node_equiv

class EquivCoordHead(nn.Sequential, GraphHead):
    def forward(self, x_node_inv, x_node_equiv, x_pair, coord):
        B, N, _ = coord.shape
        pair_coef = super().forward(x_pair) # [B, N, N, 1]
        coord_diff = coord.reshape(B, N, 1, 3) - coord.reshape(B, 1, N, 3) # [B, Na, Na, 3]
        coord_vecs = torch.sum(coord_diff * pair_coef, dim=2) / N # [B, Na, 3]
        return coord+coord_vecs

class TInvCoordHead(GraphHead):
    def __init__(self, equiv_coord_head: GraphHead):
        super().__init__()
        self.head = equiv_coord_head
    def forward(self, x_node_inv, x_node_equiv, x_pair, coord):
        equiv_coord = self.head(x_node_inv, x_node_equiv, x_pair, coord)
        return equiv_coord - coord

## Backbone
class MolBackbone(nn.Module):
    def __call__(self, atoms: Tensor, coords: Tensor, charges: Tensor, bonds: Tensor, ts: Tensor) -> tuple[Tensor, Tensor|None, Tensor|None]:
        """
        Parameters
        ----------
        atoms: [B, N]
        coords: [B, N, 3]
        charges: [B, N]
        bonds: [B, N, N]
        ts: [B,]

        Returns
        -------
        x_node_inv: [B, N, node_inv_size]
            rotation, translation-invariant feature
        x_node_equiv: optional, [B, N, 3]
            rotation, translation-equivariant feature
        x_pair: optional, [B, N, N, pair_size]
        """
        return super().__call__(atoms, coords, charges, bonds, ts)
    def forward(self, atoms: Tensor, coords: Tensor, charges: Tensor, bonds: Tensor|None, ts: Tensor) -> tuple[Tensor, Tensor|None, Tensor|None]:
        raise NotImplementedError

### EGNN
class EGNNMolBackbone(MolBackbone):
    def __init__(self, n_atom_idx: int, n_charge_idx: int, d_model: int, n_layer: int, norm_coors: bool):
        super().__init__()

        # backbone
        self.layers = nn.ModuleList([EGNN(dim=d_model, norm_coors=norm_coors) for _ in range(n_layer)])
        # embedding, head
        self.atom_emb = nn.Embedding(n_atom_idx, d_model)
        self.charge_emb = nn.Embedding(n_charge_idx, d_model)
        self.t_emb = nn.Linear(1, d_model)

    def forward(self, atoms, coords, charges, bonds, ts):
        raise NotImplementedError # 261113 not added bond information
        x_node = self.atom_emb(atoms)+self.charge_emb(charges)
        t_emb = self.t_emb(ts.unsqueeze(1)).unsqueeze(1) # [B,] -> [B,1] -> [B, 512] -> [B, 1(N), 512]
        x_node = x_node + t_emb
        for i, layer in enumerate(self.layers):
            x_node, coords = layer(x_node, coords)
        return x_node, coords, None

## Attention
class AtomPairEmbedding(nn.Module):
    def __init__(self, d_pair: int, n_atom_idx: int, n_charge_idx: int, continuous: bool):
        super().__init__()
        emb_size = 128

        self.n_atom_idx = n_atom_idx
        self.n_charge_idx = n_charge_idx
        self.continuous = continuous
        if continuous:
            self.atom_weight_emb = nn.Linear(n_atom_idx**2, emb_size)
            self.atom_bias_emb = nn.Linear(n_atom_idx**2, emb_size)
            self.charge_weight_emb0 = nn.Linear(1, emb_size)
            self.charge_weight_emb1 = nn.Linear(1, emb_size)
            self.charge_bias_emb0 = nn.Linear(1, emb_size)
            self.charge_bias_emb1 = nn.Linear(1, emb_size)
            # Initialization in 3dVAE
            nn.init.normal_(self.charge_weight_emb0.weight, 0.0, 0.5)
            nn.init.normal_(self.charge_bias_emb0.weight, 0.0, 0.5)
            nn.init.normal_(self.charge_weight_emb1.weight, 0.0, 0.5)
            nn.init.normal_(self.charge_bias_emb1.weight, 0.0, 0.5)
        else:
            self.atom_weight_emb = nn.Embedding(n_atom_idx**2, emb_size)
            self.atom_bias_emb = nn.Embedding(n_atom_idx**2, emb_size)
            self.charge_weight_emb = nn.Embedding(n_charge_idx**2, emb_size)
            self.charge_bias_emb = nn.Embedding(n_charge_idx**2, emb_size)
            # Initialization in 3dVAE
            nn.init.normal_(self.charge_weight_emb.weight, 0.0, 1.0)
            nn.init.normal_(self.charge_bias_emb.weight, 0.0, 1.0)
        self.means = nn.Parameter(torch.zeros((emb_size,), dtype=torch.float))
        self.stds = nn.Parameter(torch.ones((emb_size,), dtype=torch.float))
        self.linear = nn.Linear(emb_size, d_pair)
        # Initialization from Uni-Mol
        # nn.init.uniform_(self.means, 0, 3)
        # nn.init.uniform_(self.stds, 0, 3)
        # nn.init.constant_(self.atom_weight_emb.weight, 1)
        # nn.init.constant_(self.atom_bias_emb.weight, 0)
        # nn.init.constant_(self.charge_weight_emb.weight, 1)
        # nn.init.constant_(self.charge_bias_emb.weight, 0)
                
        # Initialization in 3dVAE
        nn.init.normal_(self.atom_weight_emb.weight, 0.0, 1.0)
        nn.init.normal_(self.atom_bias_emb.weight, 0.0, 1.0)
        
    def forward(self, atoms: Tensor, charges: Tensor, coord: Tensor) -> Tensor:
        """
        Parameters
        ----------
        atoms: (long)[B, Na]
        coord: (float)[B, Na, 3]
        """

        
        if self.continuous:
            B, Na, n_atom_idx = atoms.shape
            atom_pair_type = (atoms.reshape(B, Na, 1, n_atom_idx, 1) \
                    * atoms.reshape(B, 1, Na, 1, n_atom_idx)) \
                    .reshape(B, Na, Na, n_atom_idx**2)
            dist_weight = self.atom_weight_emb(atom_pair_type) \
                    + self.charge_weight_emb0(charges.unsqueeze(-1)).reshape(B, Na, 1, -1) \
                    + self.charge_weight_emb1(charges.unsqueeze(-1)).reshape(B, 1, Na, -1)
            dist_bias = self.atom_bias_emb(atom_pair_type) \
                    + self.charge_bias_emb0(charges.unsqueeze(-1)).reshape(B, Na, 1, -1) \
                    + self.charge_bias_emb1(charges.unsqueeze(-1)).reshape(B, 1, Na, -1)
        else:
            B, Na = atoms.shape
            atom_pair_type = (atoms.reshape(B, Na, 1)*self.n_atom_idx+atoms.reshape(B, 1, Na))
            charge_pair_type = (charges.reshape(B, Na, 1)*self.n_charge_idx+charges.reshape(B, 1, Na))
            dist_weight = self.atom_weight_emb(atom_pair_type) \
                    + self.charge_weight_emb(charge_pair_type) # [B, Na, Na, Dpair]
            dist_bias = self.atom_bias_emb(atom_pair_type) \
                    + self.charge_bias_emb(charge_pair_type) # [B, Na, Na, Dpair]
        dist = get_dist(coord) # [B, Na, Na]
        pair_g = dist.unsqueeze(-1) * dist_weight + dist_bias
        stds = self.stds.abs() + 1e-5
        pair_dist_emb = torch.exp(-0.5*(((pair_g-self.means)/stds)**2)) / ((2*torch.pi)**0.5*stds)
        pair_emb = self.linear(pair_dist_emb)
        return pair_emb

class AttnMolBackbone(MolBackbone):
    def __init__(self, n_atom_idx: int, n_charge_idx: int, n_bond_idx, d_model: int, n_layer: int, n_head: int, abs_coord_emb: bool, continuous: bool):
        super().__init__()
        self.n_head = n_head
        self.continuous = continuous
        # embedding
        if continuous:
            self.atom_emb = nn.Linear(n_atom_idx, d_model)
            self.charge_emb = nn.Linear(1, d_model)
        else:
            self.atom_emb = nn.Embedding(n_atom_idx, d_model)
            self.charge_emb = nn.Embedding(n_charge_idx, d_model)
        self.pair_emb = AtomPairEmbedding(n_head, n_atom_idx, n_charge_idx, continuous)
        self.t_emb = nn.Linear(1, d_model)
        self.abs_coord_emb = AbsCoordEmbedding(d_model) if abs_coord_emb else lambda x: 0
        if self.continuous:
            self.bond_emb = nn.Linear(n_bond_idx, n_head)
        else:
            self.bond_emb = nn.Embedding(n_bond_idx, n_head)
        # layers
        self.layers = nn.ModuleList(GraphAttnLayer(d_model, n_head) 
                for _ in range(n_layer))

    def forward(self, atoms, coords, charges, bonds, ts):
        # Embedding
        x_node = self.atom_emb(atoms) \
                + self.abs_coord_emb(coords) \
                + self.t_emb(ts.unsqueeze(-1)).unsqueeze(-2) # [B, Na, D]
        if self.continuous:
            x_node += self.charge_emb(charges.unsqueeze(-1))
        else:
            x_node += self.charge_emb(charges)
        x_pair_0 = self.pair_emb(atoms, charges, coords) + self.bond_emb(bonds) # [B, Na(Q), Na(K), Dh]
        x_pair = x_pair_0
        # Main
        B, N, _ = x_node.shape
        x_node_shaped = x_node.permute(1, 0, 2)
        x_pair_shaped = x_pair.permute(0, 3, 1, 2).reshape(B*self.n_head, N, N) # [B*Dh, Q, K]
        for i, layer in enumerate(self.layers):
            x_node_shaped, x_pair_shaped = layer(x_node_shaped, x_pair_shaped)
        x_pair_final = x_pair_shaped.reshape(B, self.n_head, N, N).permute(0, 2, 3, 1)
        x_node = x_node_shaped.permute(1, 0, 2)

        return x_node, None, x_pair_final-x_pair_0

## FMModel Bond の有無でクラスを分けてもよいかもしれない
MolTgt = tuple[Tensor, tuple[float, Tensor], Tensor, Tensor]
class MolFMModel(FMModel[Mol, MolTgt]):
    def __init__(self, backbone: MolBackbone, atom_head: GraphHead, coord_head: GraphHead, charge_head: GraphHead, bond_head: GraphHead):
        super().__init__()
        self.backbone = backbone
        self.heads = nn.ModuleList([atom_head, coord_head, charge_head, bond_head])
    def forward(self, datas, ts):
        device = self.device()
        datas = list(zip(*datas))
        atoms, coords, charges, bonds = datas
        atoms = torch.stack(atoms).to(device)
        coords = torch.stack(coords).to(device) # [B, N, 3]
        charges = torch.stack(charges).to(device)
        bonds = torch.stack(bonds).to(device)
        ts = torch.tensor(ts, dtype=torch.float).to(device) # [B,] dtype is necessary
        x_node_inv, x_node_equiv, x_pair = self.backbone(atoms, coords, charges, bonds, ts)
        return tuple(head(x_node_inv, x_node_equiv, x_pair, coords) for head in self.heads)
    def device(self) -> torch.device:
        return next(self.parameters()).device

class SaveBatchStreamer(Streamer[Mol, MolTgt]):
    def __init__(self, dir_format: str, steps: Container[int], n_sample_per_step: int, mdata: MolDataset):
        self.dir_format = dir_format
        self.steps = steps
        self.n_sample_per_step = n_sample_per_step
        self.mdata = mdata
        self.step = 0
    def put_data(self, batch):
        self.step += 1
        if self.step not in self.steps:
            return
        if len(batch) > self.n_sample_per_step:
            idxs = np.random.choice(len(batch), size=self.n_sample_per_step, replace=False)
        else:
            idxs = np.arange(len(batch))
        batch = [batch[idx] for idx in idxs]
        _, ts, _ = zip(*batch)
        dir = self.dir_format.format(step=self.step)
        os.makedirs(dir, exist_ok=True)
        for idx, data in zip(idxs, batch):
            (atom, coord, charge, bond), t, (atom_tgt, (_t, coord_tgt), charge_tgt, bond_tgt) = data
            N, *_ = atom.shape
            os.makedirs(f"{dir}/{idx}", exist_ok=True)
            if self.mdata.continuous:
                _, atom_tgt = atom_tgt
                _, charge_tgt = charge_tgt
                _, bond_tgt = bond_tgt
                # TODO: add save when continuous
            else:
                pd.DataFrame({
                    'atom': [self.mdata.atoms[a] for a in atom.tolist()], 
                    'atom_tgt': [self.mdata.atoms[a] for a in atom_tgt.tolist()], # Discreteであることを前提としている。。
                    'charge': [self.mdata.idx2charge(c) for c in charge.tolist()],
                    'charge_tgt': [self.mdata.idx2charge(c) for c in charge_tgt.tolist()], 
                    **{f'coord_{i}': coord[:,i] for i in range(3)}, 
                    **{f'coord_tgt_{i}': coord_tgt[:,i] for i in range(3)}
                }).to_string(f"{dir}/{idx}/nodes.txt", index=False)
                bond_tgt_m = torch.zeros_like(bond)
                uind0, uind1 = torch.triu_indices(N, N, device=bond.device)
                bond_tgt_m[uind0, uind1] = bond_tgt_m[uind1, uind0] = bond_tgt
                pd.DataFrame({
                    **{(i, 'data'): bond[i] for i in range(N)},
                    **{(i, 'tgt'): bond_tgt_m[i] for i in range(N)},
                }).T.sort_index().to_string(f"{dir}/{idx}/bond.txt")
        pd.DataFrame({'idx': idxs, 't': ts}).to_csv(f"{dir}/t.tsv", sep='\t', index=False)

# Training
def get_ts(args: Namespace) -> list[float]:
    if args.t_scheduler == 'linear':
        return np.linspace(0, 1, args.t_n+1).tolist()
    elif args.t_scheduler == 'last_pow':
        """
        Parameters: a, b
        t(s) = 
            c*s when 0≦s≦b
            1-d*(1-s)^a when b≦s≦1
        c and d is determined so that t(s) is smooth.
        """
        a = 2
        b = 0.8
        c = a/(1-b+a*b)
        d = 1/(1-b)**(a-1)/(1-b+a*b)
        return [s*c if s <= b else 1-d*(1-s)**a 
                for s in np.linspace(0, 1, args.t_n+1).tolist()]
    else:
        raise ValueError(f"{args.t_scheduler=}")

def get_mol_path(args: Namespace, gargs: Namespace|None, split: str):
    dataset = UniMolLigandDataset(split, 'rdkit')
    mdata = MolDataset(dataset, args.n_atom, args.init_atom, args.init_bond, getattr(args, 'bond_none', 'none'), args.padding, getattr(args, 'continuous', False), args.init_coord_std, getattr(args, 'init_charge_std', 3.0))

    coord_kappa = partial(cubic_kappa, linear=1, a=0, b=0)
    if args.coord_path == 'denoise':
        coord_path = DenoiseContPath(coord_kappa, args.coord_weight_by_kappa)
    elif args.coord_path == 'vector':
        assert args.t_scheduler == 'linear'
        coord_path = VectorContPath(coord_kappa, 1/args.t_n)
    else:
        raise ValueError

    tgt_k = partial(cubic_kappa, linear=1, a=args.atom_tgt_a, b=args.atom_tgt_b)
    alpha = None
    if gargs is not None:
        alpha = lambda t0, t1: (1-tgt_k(t1))/(1-tgt_k(t0)) * gargs.alpha_ratio
    if getattr(args, 'continuous', False):
        atom_path = DenoiseContPath(tgt_k, args.coord_weight_by_kappa)
        charge_path = DenoiseContPath(tgt_k, args.coord_weight_by_kappa)
        bond_path = DenoiseContPath(tgt_k, args.coord_weight_by_kappa)
    else:
        atom_path = DenoiseDiscPath(mdata.atom_init_prob(), tgt_k, alpha)
        charge_path = DenoiseDiscPath(mdata.charge_init_prob(), tgt_k, alpha)
        bond_path = SymPath(DenoiseDiscPath(mdata.bond_init_prob(), tgt_k, alpha))

    return mdata, TuplePath([atom_path, coord_path, charge_path, bond_path],
            ["atom", "coord", "charge", "bond"], [1, args.coord_loss, 1, args.bond_loss])

def get_model(args: Namespace, mdata: MolDataset) -> MolFMModel:
    if args.backbone == "egnn":
        backbone = EGNNMolBackbone(mdata.n_atom_idx, mdata.n_charge_idx, d_model=512, n_layer=6, norm_coors=args.norm_coors)
        coord_head = RawCoordHead(centerize=True)
    elif args.backbone == "attn":
        backbone = AttnMolBackbone(mdata.n_atom_idx, mdata.n_charge_idx, mdata.n_bond_idx, d_model=512, n_layer=8, n_head=64, abs_coord_emb=args.abs_coord in ['emb', 'emb_head'], continuous=mdata.continuous)
        if args.abs_coord == 'emb_head':
            coord_head = NodeInvHead(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 3))
        else:
            coord_head = EquivCoordHead(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 3))
    else:
        raise ValueError(f"{args.backbone=}")
    if args.coord_path == 'vector' and not isinstance(coord_head, NodeInvHead):
        coord_head = TInvCoordHead(coord_head)
    atom_head = NodeInvHead(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, mdata.n_atom_idx))
    if mdata.continuous:
        charge_head = NodeInvHead(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 1), nn.Flatten(-2, -1))
    else:
        charge_head = NodeInvHead(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, mdata.n_charge_idx))
    bond_head = CombInvHead(nn.Linear(64, 512), nn.GELU(), nn.Linear(512, mdata.n_bond_idx))
    return MolFMModel(backbone, atom_head, coord_head, charge_head, bond_head)

def main():
    # parameters
    parser = ArgumentParser()
    parser.add_argument("--studyname", required=True)
    parser.add_argument("--num-workers", type=int, default=16)
    ## data
    parser.add_argument("--n-atom", type=int, default=80)
    parser.add_argument("--init-coord-std", type=float, default=3.0)
    parser.add_argument("--init-charge-std", type=float, default=3.0)
    parser.add_argument("--padding", choices=['pad_random_ot', 'pad_ot_same', 'pad_same_ot', 'ignore'], default='pad_same_ot')
    ### get_ts, get_mol_path
    parser.add_argument("--t-n", type=int, default=100)
    parser.add_argument("--t-scheduler", choices=['linear', 'last_pow'], default='linear')
    ### get_mol_path
    # k_tgt(t) = t+atom_tgt_a*(max at t=1/3)+atom_tgt_b*(max at t=2/3)
    # atom_tgt_a = atom_tgt_b = -1 means k0(t) = t**2
    parser.add_argument("--atom-tgt-a", type=float, default=0.0) 
    parser.add_argument("--atom-tgt-b", type=float, default=0.0)
    parser.add_argument("--init-atom", choices=['mask', 'pad', 'random'], default='random')
    parser.add_argument("--init-bond", choices=['mask', 'pad', 'random'], default='random')
    parser.add_argument("--bond-none", choices=['mask', 'none', 'pad'], default='none')
    parser.add_argument("--coord-path", choices=['denoise', 'vector'], default='denoise')
    parser.add_argument("--coord-weight-by-kappa", action='store_true') # recommended only when coord_path == 'denoise'
    parser.add_argument("--continuous", action='store_true')
    ## model
    parser.add_argument("--backbone", choices=['egnn', 'attn'], default='attn')
    ### egnn
    parser.add_argument("--norm-coors", action='store_true')
    ### attn
    parser.add_argument("--abs-coord", choices=['emb_head', 'emb', 'none'], default='emb_head')
    ## training
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-step", type=int, default=100000)
    parser.add_argument("--item-lr", type=float, default=3e-4/512) # original: batch_size=512, max_lr=3e-4
    parser.add_argument("--coord-loss", type=float, default=1.0)
    parser.add_argument("--bond-loss", type=float, default=1.0)
    ## debug
    parser.add_argument("--raise-unknown-error", action='store_true')
    args = parser.parse_args()

    # training
    result_dir = f"mol/trains/{args.studyname}"
    if os.path.exists(result_dir):
        raise ValueError(f"{result_dir=} already exists.")
    logger = get_logger(stream=True)
    add_file_handler(logger, f"{result_dir}/debug.log")
    set_random_seed(0)
    device = torch.device('cuda')
    with open(f"{result_dir}/args.yaml", 'w') as f:
        yaml.dump(vars(args), f, sort_keys=False)

    # data_iter
    mdata, path = get_mol_path(args, None, 'train')

    # data2: PathSample
    dataset = PathSampleDataset(mdata, path, get_ts(args))
    dataset = ErrorNoneDataset(dataset, args.raise_unknown_error)
    data_loader = DataLoader(dataset, batch_size=None, shuffle=True, num_workers=args.num_workers)
    data_iter = itr.chain.from_iterable(itr.repeat(data_loader))
    data_iter = itr.filterfalse(lambda x: x is None, data_iter)
    data_iter = itr.batched(data_iter, args.batch_size)

    # model
    model = get_model(args, mdata).to(device)

    optim = torch.optim.Adam(model.parameters(), lr=args.item_lr*args.batch_size)
    optimizer = Optimizer(
        optimizer=optim, 
        scheduler=LambdaLR(optim, lambda step: step/5000 if step < 5000 else 1/(step/5000)**0.5), # original: warmup=2500
        clip_grad_norm=1.0
    )

    # other
    streamer = Streamers([
        LogStepStreamer(logger, AmpContainer(1, 10000)), 
        SaveModelStreamer(result_dir+"/models/{step}.pth", RepeatContainer(0, 10000)),
        SaveLossStreamer(result_dir+"/loss.csv"),
#         SaveGradStreamer(result_dir+"/grads/{step}/{k}.pth", CatContainer([1], AmpContainer(100, 10000))),
        SaveBatchStreamer(result_dir+"/sample_data/{step}",range(10), 3, mdata)
    ])
    # streamer = LogCallStreamer(logger, streamer)
    stop_criterion = StepStopCriterion(args.max_step)
    train_fm(model, optimizer, data_iter, path, streamer, stop_criterion)

def update_old_args(args: dict):
    pass

if __name__ == '__main__':
    mp.set_start_method('fork')
    # warnings.simplefilter('error') 261105 miyabiでDataLoader workerエラーが何故か発生したので
    warnings.filterwarnings('ignore', 'numpy.core.numeric is deprecated and has been renamed to numpy._core.numeric. The numpy._core namespace contains private NumPy internals and its use is discouraged, as NumPy internals can change without warning in any release. In practice, most real-world usage of numpy.core is to access functionality in the public NumPy API. If that is the case, use the public NumPy API. If not, you are using NumPy internals. If you would still like to access an internal attribute, use numpy._core.numeric._frombuffer.', DeprecationWarning)
    main()