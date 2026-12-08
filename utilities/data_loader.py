"""Load paired standardized PCE inputs and scalar outputs from MAT or CSV."""
import sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat

# Mesh generation log; draws whose status is not "ok" (e.g. non-watertight
# meshes) are bad draws and must never be used for training or evaluation.
DEFAULT_MESH_LOG = Path(__file__).resolve().parents[1] / 'data/project/meshes/generated/meshes.csv'


def failed_draws(mesh_log: str | Path = DEFAULT_MESH_LOG) -> list[int]:
    """Return the draw IDs marked as failed (status != "ok") in the mesh log."""
    import pandas as pd
    log = pd.read_csv(mesh_log)
    if 'draw' not in log or 'status' not in log or log['draw'].isna().any():
        raise ValueError(f'{mesh_log} must contain draw and status columns')
    return sorted(int(draw) for draw in log.loc[log['status'] != 'ok', 'draw'])


def load_samples(data_dir: str | Path,
                 mesh_log: str | Path = DEFAULT_MESH_LOG) -> tuple[np.ndarray, np.ndarray]:
    """Read y_samples/u_samples; CSV rows are joined by draw, sorted by draw.

    CSV inputs use xi_* columns in file order (physical columns are ignored).
    CSV outputs use n_events, or a single non-draw output column. Draw IDs
    must be unique. Draws marked as failed in mesh_log are always removed from
    both files before pairing; the mesh log is required for CSV data. Only
    matched draws are used; invalid paired values fail validation rather than
    being silently dropped. MAT inputs retain row order.
    """
    root = Path(data_dir)
    if (root / 'y_samples.csv').exists() and (root / 'u_samples.csv').exists():
        import pandas as pd
        inputs = pd.read_csv(root / 'y_samples.csv')
        outputs = pd.read_csv(root / 'u_samples.csv')
        for name, frame in [('y_samples.csv', inputs), ('u_samples.csv', outputs)]:
            if 'draw' not in frame or frame['draw'].isna().any() or frame['draw'].duplicated().any():
                raise ValueError(f'{name} must contain unique, nonmissing draw IDs')
        if not Path(mesh_log).is_file():
            raise ValueError(f'Mesh log {mesh_log} is required to exclude failed draws')
        bad = failed_draws(mesh_log)
        inputs = inputs[~inputs['draw'].isin(bad)]
        outputs = outputs[~outputs['draw'].isin(bad)]
        print(f'Excluded {len(bad)} failed draws marked in {Path(mesh_log).name}: {bad}',
              file=sys.stderr)
        columns = [name for name in inputs.columns if name.startswith('xi_')]
        if not columns:
            raise ValueError('y_samples.csv must contain standardized xi_* input columns')
        output_columns = [name for name in outputs.columns if name != 'draw']
        if 'n_events' in outputs:
            output_column = 'n_events'
        elif len(output_columns) == 1:
            output_column = output_columns[0]
        else:
            raise ValueError('u_samples.csv must contain n_events or one non-draw output column')
        paired = inputs.set_index('draw')[columns].join(
            outputs.set_index('draw')[[output_column]], how='inner', validate='one_to_one'
        ).sort_index()
        y = paired[columns].to_numpy(dtype=float)
        u = paired[output_column].to_numpy(dtype=float)
    else:
        y = np.asarray(loadmat(root / 'y_samples.mat')['y_samples'], dtype=float)
        u = np.asarray(loadmat(root / 'u_samples.mat')['u_samples'], dtype=float).reshape(-1)
    if y.ndim != 2 or u.ndim != 1 or y.shape[0] != len(u) or not len(u) or y.shape[1] < 1:
        raise ValueError('Expected nonempty matched inputs (n,d) and scalar outputs (n,)')
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(u)):
        raise ValueError('Data contain non-finite samples.')
    if np.any(np.abs(y) > 1.0 + 1e-12):
        raise ValueError('Legendre PCE requires standardized inputs on [-1, 1].')
    return y, u


def load_input_names(data_dir, dimension):
    """Return input names in the same xi_* column order as load_samples."""
    import csv
    path = Path(data_dir) / 'y_samples.csv'
    if path.exists():
        with path.open(newline='') as stream:
            columns = next(csv.reader(stream))
        names = [name[3:] for name in columns if name.startswith('xi_')]
        if len(names) != dimension or len(set(names)) != dimension:
            raise ValueError('CSV xi_* names must be unique and match the input dimension')
        return names
    return [f'y{i+1}' for i in range(dimension)]
