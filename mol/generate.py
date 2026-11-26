import os, math, yaml
import itertools as itr
from argparse import ArgumentParser, Namespace
from copy import deepcopy
import numpy as np
import torch
from rdkit import Chem
from .train import get_mol_path, get_model, get_ts
from src.data.datasets.unimol import UniMolLigandDataset
from src.utils.logger import get_logger
from src.chem import array_to_conf, atoms_coords_to_mol

if __name__ == '__main__':
    # arguments
    parser = ArgumentParser()
    parser.add_argument("--studyname", required=True)
    parser.add_argument("--step", type=int, default=10000)
    parser.add_argument("--gname", required=True)
    parser.add_argument("--alpha-ratio", type=float, default=0.0)
    parser.add_argument("--n-gen", type=int, default=7)
    args = parser.parse_args()
    batch_size = 128

    # environment
    gen_dir = f"mol/generates/{args.gname}/{args.studyname}/{args.step}"
    os.makedirs(f"{gen_dir}/mols", exist_ok=True)
    logger = get_logger(stream=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with open(f"{gen_dir}/args.yaml", 'w') as f:
        yaml.dump(vars(args), f, sort_keys=False)
    train_dir = f"mol/trains/{args.studyname}"
    with open(f"{train_dir}/args.yaml") as f:
        targs = Namespace(**yaml.safe_load(f))
    n_atom = targs.n_atom
    init_coord_std = targs.init_coord_std

    # mdata (encoder), path
    dataset = UniMolLigandDataset('train', 'rdkit')
    mdata, path = get_mol_path(targs, args, 'valid')
    ts = get_ts(targs)

    # model
    model = get_model(targs, mdata).to(device)
    model.load_state_dict(torch.load(f"{train_dir}/models/{args.step}.pth", map_location=device))
    model.eval()

    processes = [] # [B, T, P, D]
    for i_step in range(math.ceil(args.n_gen/batch_size)):
        B = min(batch_size, args.n_gen-i_step*batch_size)
        datas = [mdata.sample0() for b in range(B)]
        bprocess = [deepcopy(datas)] # [T, B, P, D]
        for s in range(len(ts)-1):
            
            t0 = ts[s]
            t1 = ts[s+1]
            with torch.inference_mode():
                bpred = model(datas, [t0]*B)
            datas = path.update(datas, bpred, t0, t1) # [B, P, D]
            bprocess.append(deepcopy(datas))

        processes += list(zip(*bprocess)) # [B, T, P, D]
    if getattr(targs, 'generate_bond', False):
        atoms, coords, charges, bonds = zip(*itr.chain(*processes)) # [P, B*T, D]
        bonds = torch.stack(bonds).reshape(B, len(ts), n_atom, n_atom).numpy()
        np.save(f"{gen_dir}/bonds.npy", bonds)
    else:
        atoms, coords, charges = zip(*itr.chain(*processes))
    atoms = torch.stack(atoms).reshape(B, len(ts), n_atom).numpy()
    coords = torch.stack(coords).reshape(B, len(ts), n_atom, 3).numpy()
    charges = torch.stack(charges).reshape(B, len(ts), n_atom).numpy()
    np.save(f"{gen_dir}/atom.npy", atoms)
    np.save(f"{gen_dir}/coord.npy", coords)
    np.save(f"{gen_dir}/charge.npy", charges)

    logger.info("Parsing...")
    for idx in range(B):
        atom = atoms[idx,-1]
        coord = coords[idx,-1]
        charge = charges[idx,-1]
        mask = np.where(atom != mdata.atom2idx['PAD'])[0]
        atom = [mdata.atoms[a] for a in atom[mask]]
        coord = coord[mask]
        if getattr(targs, 'generate_bond', False):
            bond = bonds[idx,-1]
            bond = bond[mask][:,mask]
            mol = Chem.RWMol()
            for a in atom:
                try:
                    mol.AddAtom(Chem.Atom(a))
                except Exception as e:
                    print(f"{a=}")
                    raise e
            for i, j in itr.combinations(range(len(atom)), 2):
                b = mdata.bonds[bond[i,j]]
                if b not in ['PAD', 'None']:
                    mol.AddBond(i, j, b)
            mol.AddConformer(array_to_conf(coord))
        else:
            try:
                    mol = atoms_coords_to_mol(atom, coord, 'rdkit')
            except Exception as e:
                continue
        with open(f"{gen_dir}/mols/{idx}.sdf", 'w') as f:
            try:
                f.write(Chem.MolToMolBlock(mol))
            except Exception:
                f.write(Chem.MolToMolBlock(mol, kekulize=False))

    