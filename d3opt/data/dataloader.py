"""Load matrix-valued diffusion training data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat
from torch.utils.data import Dataset


class MatrixDataset(Dataset):
    """Dataset backed by matrix.mat with MATLAB cell arrays T and P."""

    def __init__(self, root: str | Path):
        payload = loadmat(Path(root) / "matrix.mat")
        self.data = payload["T"]
        self.label = payload["P"]
        if len(self.data) != len(self.label):
            raise ValueError(
                f"data and label counts differ: {len(self.data)} vs {len(self.label)}"
            )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.data[index][0].astype(np.float32),
            self.label[index][0].astype(np.float32),
        )
