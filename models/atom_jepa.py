"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from atom_jepa import AtomJEPA
from models.readouts import build_readout
from models.regularization import L2SP


class Conformers(Dataset):
    def __init__(self, frame, folder, targets):
        self.frame, self.folder = frame.reset_index(drop=True), folder
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        with np.load(self.folder / f'{self.frame.iloc[i].key}.npz') as d:
            return {'atomic_numbers': torch.tensor(d['z'], dtype=torch.long),
                    'node_coordinates': torch.tensor(d['pos'], dtype=torch.float32),
                    'y': torch.tensor(self.y[i])}


class AtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir / 'conformers'
        self.encoder = AtomJEPA.from_pretrained(cfg.checkpoint, device=device,
                                                precision=cfg.precision, cuequivariance=False)
        self.l2sp_lambda = float(cfg.get("l2sp_lambda", 0.0))
        if not np.isfinite(self.l2sp_lambda) or self.l2sp_lambda < 0:
            raise ValueError("l2sp_lambda must be finite and non-negative")
        self.l2sp = (
            L2SP(self.encoder)
            if self.l2sp_lambda > 0
            else None
        )
        self.encoder_frozen = (
            cfg.freeze_encoder or cfg.get("freeze_epochs", 0) > 0
        )
        self.set_encoder_frozen(self.encoder_frozen)
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)

    def set_encoder_frozen(self, frozen):
        self.encoder_frozen = frozen

        self.encoder.requires_grad_(not frozen)
        self.encoder.set_grad_checkpointing(not frozen)

        if frozen:
            self.encoder.eval()
        else:
            self.encoder.train(self.training)

        
    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        return DataLoader(Conformers(frame, self.folder, targets), batch_size=batch_size,
                          shuffle=shuffle, collate_fn=self.encoder.collate, num_workers=0)

    def param_groups(self):
        groups = [
            {
                'params': list(self.readout.parameters()),
                'lr': self.cfg.readout_lr
            }
        ]

        if not self.encoder_frozen:
            groups.append({
                'params': list(self.encoder.parameters()),
                'lr': self.cfg.encoder_lr
            })

        return groups
    
    def regularization_loss(self):
        if self.l2sp is None or self.encoder_frozen:
            return torch.zeros(
                (),
                device=self.device,
                dtype=torch.float32
            )

        return self.l2sp_lambda * self.l2sp.penalty(self.encoder)

    def forward(self, batch):
        return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().
