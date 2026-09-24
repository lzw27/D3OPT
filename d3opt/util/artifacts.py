"""Write portable training-data artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import savemat


def write_artifacts(
    output_dir: Path,
    decisions: np.ndarray,
    conditions: np.ndarray,
    metadata: dict[str, Any],
    *,
    mat_shapes: tuple[int, ...],
    extra_arrays: dict[str, np.ndarray] | None = None,
    npz_name: str = "dataset.npz",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    values = np.asarray(decisions, dtype=np.float64)
    labels = np.asarray(conditions, dtype=np.float64)
    cells_x = np.empty((len(values), 1), dtype=object)
    cells_p = np.empty((len(values), 1), dtype=object)
    for index, (decision, condition) in enumerate(zip(values, labels)):
        cells_x[index, 0] = decision.reshape(mat_shapes)
        cells_p[index, 0] = np.asarray([[condition]], dtype=np.float64)
    savemat(output_dir / "matrix.mat", {"T": cells_x, "P": cells_p})
    arrays = {"x": values, "condition": labels}
    arrays.update(extra_arrays or {})
    np.savez_compressed(output_dir / npz_name, **arrays)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
