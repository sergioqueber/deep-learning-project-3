
"""Pretrained ChemBERTa encoder with a molecular prediction head."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel

from models.readouts import build_readout


class SMILESDataset(Dataset):
    """Dataset containing molecular SMILES strings and target labels."""

    def __init__(self, frame, targets):
        self.smiles = frame["canonical_smiles"].tolist()
        self.y = frame.reindex(columns=targets).to_numpy(
            dtype=np.float32
        )

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, i):
        return {
            "smiles": self.smiles[i],
            "y": torch.tensor(self.y[i], dtype=torch.float32)
        }


class ChemBERTaModel(nn.Module):
    """ChemBERTa encoder followed by a configurable readout head."""

    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()

        self.cfg = cfg

        # Load the pretrained tokenizer.
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.checkpoint
        )

        # Load the pretrained molecular encoder.
        self.encoder = AutoModel.from_pretrained(
            cfg.checkpoint,
            add_pooling_layer=False
        ).to(device)

        # Freeze or unfreeze the pretrained encoder.
        self.encoder.requires_grad_(not cfg.freeze_encoder)

        # Determine the size of the molecular embeddings.
        embedding_dim = self.encoder.config.hidden_size

        # Build the prediction head using the shared implementation.
        self.readout = build_readout(
            readout,
            embedding_dim,
            n_targets
        ).to(device)

        if cfg.freeze_encoder:
            self.encoder.eval()

    @property
    def device(self):
        return next(self.encoder.parameters()).device

    def train(self, mode=True):
        super().train(mode)

        # Disable encoder dropout when the encoder is frozen.
        if self.cfg.freeze_encoder:
            self.encoder.eval()

        return self

    def fit_preprocessing(self, train):
        # The pretrained tokenizer does not require fitting.
        pass

    def collate(self, samples):
        """Tokenize and pad molecular strings within a batch."""

        smiles = [sample["smiles"] for sample in samples]

        tokens = self.tokenizer(
            smiles,
            padding=True,
            truncation=True,
            max_length=self.cfg.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "y": torch.stack([sample["y"] for sample in samples])
        }

    def loader(self, frame, targets, batch_size, shuffle=False):
        """Create a DataLoader compatible with the training pipeline."""

        return DataLoader(
            SMILESDataset(frame, targets),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.collate,
            num_workers=0
        )

    def param_groups(self):
        """Configure separate learning rates for encoder and readout."""

        groups = [
            {
                "params": list(self.readout.parameters()),
                "lr": self.cfg.readout_lr
            }
        ]

        if not self.cfg.freeze_encoder:
            groups.append({
                "params": list(self.encoder.parameters()),
                "lr": self.cfg.encoder_lr
            })

        return groups

    def forward(self, batch):
        """Encode molecules and generate target predictions."""

        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)

        # Generate contextual token embeddings.
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not self.cfg.freeze_encoder
        ):
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            token_embeddings = outputs.last_hidden_state

            # Masked mean pooling: exclude padding tokens.
            mask = attention_mask.unsqueeze(-1).to(
                token_embeddings.dtype
            )

            embeddings = (
                (token_embeddings * mask).sum(dim=1)
                / mask.sum(dim=1).clamp(min=1.0)
            )

        # Convert molecular embeddings into predictions.
        return self.readout(embeddings)
