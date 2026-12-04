import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

from src.shape_model import MeshGenerationError, body_mesh, semi_axes_from_ratios

logger = logging.getLogger(__name__)

# Input parameters and their (lower, upper) bounds, in table order. All are
# sampled independently and uniformly. Angles are in degrees.
BOUNDS = {
    # Shape
    "ba_A":   (0.3, 1.0),
    "cb_A":   (0.3, 1.0),
    "a_B":    (0.3, 1.0),
    "ba_B":   (0.3, 1.0),
    "cb_B":   (0.3, 1.0),
    "theta":  (0.0, 60.0),
    "phi":    (0.0, 90.0),
    "s":      (0.0, 0.95),
    "tau":    (-90.0, 90.0),
    "k":      (0.1, 1.0),
    "eps1":   (1.0, 1.4),
    # Spin
    "alpha0": (0.0, 360.0),
    "delta0": (-90.0, 90.0),
    "W0":     (0.0, 360.0),
    # Orbit
    "R_a":    (0.01, 0.95),
    "inc":    (0.0, 180.0),
    "T_P":    (0.17, 27.0),
}
SHAPE_COLUMNS = ["ba_A", "cb_A", "a_B", "ba_B", "cb_B",
                 "theta", "phi", "s", "tau", "k", "eps1"]

DESIGN_INFO = "design.json"
DESIGN_TABLE = "design.csv"
MESH_TABLE = "meshes.csv"
TIME_LOG = "core_time.txt"


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def draw_unit(seed, draw):
    """Standard uniform variables of one random draw.

    Each draw has its own generator, seeded from (seed, draw), so a draw's
    values depend only on the seed and its index: draw 42 is the same whether
    it is generated alone, in the first batch of 500, or in a later extension.

    Args:
        seed (int): Design seed.
        draw (int): Draw index (0, 1, 2, ...).

    Returns:
        np.ndarray: xi, independent standard uniforms on [-1, 1], one per input
            in BOUNDS order, shape (len(BOUNDS),).
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, draw]))
    return rng.uniform(-1.0, 1.0, size=len(BOUNDS))


def to_physical(xi):
    """Map standard uniforms on [-1, 1] to the physical parameter bounds.

    Args:
        xi (np.ndarray): Standard uniforms in BOUNDS order, shape (..., d).

    Returns:
        np.ndarray: Physical values, same shape as xi.
    """
    lo, hi = np.array(list(BOUNDS.values())).T
    return lo + 0.5 * (np.asarray(xi) + 1.0) * (hi - lo)


def design_table(seed, draws):
    """Design table of the given draws.

    Args:
        seed (int): Design seed.
        draws (array-like): Draw indices.

    Returns:
        pd.DataFrame: One row per draw, indexed by draw, with the physical
            values (columns named as in BOUNDS) followed by the standard
            uniforms used for the PCE basis (columns "xi_<name>").
    """
    draws = np.asarray(draws, dtype=int)
    xi = np.array([draw_unit(seed, d) for d in draws]).reshape(-1, len(BOUNDS))
    phys = pd.DataFrame(to_physical(xi), index=draws, columns=list(BOUNDS))
    unit = pd.DataFrame(xi, index=draws, columns=[f"xi_{c}" for c in BOUNDS])
    table = phys.join(unit)
    table.index.name = "draw"
    return table


def mesh_filename(seed, draw, fmt="ply"):
    """File name of a draw's mesh.

    Args:
        seed (int): Design seed.
        draw (int): Draw index.
        fmt (str, optional): File extension understood by trimesh. Defaults to
            "ply".

    Returns:
        str: File name, e.g. "mesh_s1234_d000042.ply".
    """
    return f"mesh_s{seed}_d{draw:06d}.{fmt}"


# ---------------------------------------------------------------------------
# Single mesh
# ---------------------------------------------------------------------------

def generate_one(draw, params, path, resolution=96, max_resolution=192):
    """Generate, normalize and save the mesh of one draw.

    The mesh is centered on its center of mass and scaled to unit enclosing
    radius (largest center-of-mass-to-surface distance R = 1), so the
    occultation code can apply R/a directly. The mesh z axis is the spin axis
    and the x axis is lobe A's long axis.

    Args:
        draw (int): Draw index.
        params (dict): Shape inputs keyed by SHAPE_COLUMNS (angles in degrees).
        path (str): Output file path.
        resolution (int, optional): Starting grid resolution. Defaults to 96.
        max_resolution (int, optional): Largest resolution tried. Defaults to
            192.

    Returns:
        dict: Metadata row: draw, file, status ("ok" or "failed"), error,
            cpu_time_s (CPU time spent on this draw, including any retries at
            higher resolution and the file export), and the diagnostics of
            body_mesh (R and the center-of-mass offset in units of lobe A's
            semi-major axis; volume = V / R^3).
    """
    t0 = time.process_time()
    row = dict(draw=draw, file=os.path.basename(path), status="ok", error="")
    axes = semi_axes_from_ratios(params["ba_A"], params["cb_A"], params["a_B"],
                                 params["ba_B"], params["cb_B"])
    try:
        mesh, info = body_mesh(**axes,
                               theta=np.radians(params["theta"]),
                               phi=np.radians(params["phi"]),
                               s=params["s"], k=params["k"],
                               tau=np.radians(params["tau"]),
                               eps1=params["eps1"],
                               resolution=resolution,
                               max_resolution=max_resolution,
                               return_info=True)
    except (MeshGenerationError, ValueError) as err:
        row.update(status="failed", error=str(err),
                   cpu_time_s=time.process_time() - t0)
        return row

    radius = info["radius"]                 # in units of a_A (scale = 1)
    mesh.apply_scale(1.0 / radius)
    mesh.export(path)

    com = info["com_offset"]
    row.update(cpu_time_s=time.process_time() - t0,
               resolution=info["resolution"],
               radius_aA=radius,
               com_offset_x=com[0], com_offset_y=com[1], com_offset_z=com[2],
               volume=mesh.volume,
               n_faces=len(mesh.faces),
               spin_axis_offset_deg=np.degrees(info["spin_axis_offset"]),
               spin_inertia_ratio=info["spin_inertia_ratio"])
    return row


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------

def _check_design_info(out_dir, info):
    """Write the design settings, or check them against an earlier run.

    A directory holds the draws of a single design. Reusing it with a different
    seed, bounds or mesh settings would mix meshes from different designs under
    the same draw numbers, so that is refused.

    Args:
        out_dir (str): Output directory.
        info (dict): Design settings (seed, bounds, format, resolutions).

    Raises:
        ValueError: If the directory holds a design with different settings.
    """
    path = os.path.join(out_dir, DESIGN_INFO)
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        old["bounds"] = {k: tuple(v) for k, v in old["bounds"].items()}
        if old != info:
            changed = [k for k in info if old.get(k) != info[k]]
            raise ValueError(
                f"{out_dir} holds a design with different settings "
                f"({', '.join(changed)}). Use a new output directory.")
    else:
        with open(path, "w") as f:
            json.dump(info, f, indent=2)


def _merge_table(path, new):
    """Merge rows into a CSV table indexed by draw, replacing repeated draws.

    Args:
        path (str): CSV path.
        new (pd.DataFrame): New rows, indexed by draw.

    Returns:
        pd.DataFrame: Merged table, sorted by draw (also written to path).
    """
    if os.path.exists(path):
        old = pd.read_csv(path, index_col="draw")
        new = pd.concat([old.drop(new.index, errors="ignore"), new])
    new = new.sort_index()
    new.index.name = "draw"
    new.to_csv(path)
    return new


def _log_run(out_dir, start, n, rows, workers, wall_s, meta):
    """Append one line describing a run to the core-time log.

    Args:
        out_dir (str): Output directory.
        start (int): First draw index of the run.
        n (int): Number of draws requested.
        rows (list[dict]): Metadata rows of the meshes generated in this run.
        workers (int): Number of worker processes.
        wall_s (float): Wall-clock time of the run [s].
        meta (pd.DataFrame): Mesh metadata of all draws in out_dir.
    """
    path = os.path.join(out_dir, TIME_LOG)
    core_s = sum(r.get("cpu_time_s", 0.0) for r in rows)
    n_failed = sum(r["status"] == "failed" for r in rows)
    total_s = (meta["cpu_time_s"].sum()
               if len(meta) and "cpu_time_s" in meta else core_s)
    header = (f"{'timestamp':<19}  {'draws':>13}  {'generated':>9}  "
              f"{'failed':>6}  {'workers':>7}  {'wall_s':>10}  "
              f"{'core_s':>10}  {'core_s/mesh':>11}  {'total_core_h':>12}\n")
    line = (f"{datetime.now():%Y-%m-%d %H:%M:%S}  "
            f"{f'{start}-{start + n - 1}':>13}  {len(rows):>9d}  "
            f"{n_failed:>6d}  {workers:>7d}  {wall_s:>10.1f}  {core_s:>10.1f}  "
            f"{core_s / max(len(rows), 1):>11.3f}  {total_s / 3600:>12.4f}\n")
    new_file = not os.path.exists(path)
    with open(path, "a") as f:
        if new_file:
            f.write(header)
        f.write(line)


def generate_draws(out_dir, n, seed, start=0, fmt="ply", resolution=96,
                   max_resolution=192, workers=None):
    """Draw random samples and generate the mesh of each.

    Generates draws start, ..., start + n - 1 of the design with the given
    seed. A draw whose mesh file already exists is skipped, so a run can be
    resumed or extended (e.g. draws 0-499 for a pilot, then n=1000 to add
    500-999) without regenerating anything. Draws that failed earlier are
    retried.

    Writes to out_dir:
        design.json: seed, bounds and mesh settings of the design.
        design.csv: every draw's inputs (physical values and standard uniforms
            xi on [-1, 1]), including spin and orbit, indexed by draw.
        meshes.csv: per-draw mesh file, status, CPU time and diagnostics.
        core_time.txt: one line per run with the draws requested, meshes
            generated and failed, workers, wall-clock time, core time (summed
            CPU time of the meshes generated), and the total core time of all
            meshes in out_dir so far.
        mesh_s<seed>_d<draw>.<fmt>: the meshes.

    Args:
        out_dir (str): Output directory.
        n (int): Number of draws.
        seed (int): Design seed.
        start (int, optional): First draw index. Defaults to 0.
        fmt (str, optional): Mesh file format. Defaults to "ply" (binary).
        resolution (int, optional): Starting grid resolution. Defaults to 96.
        max_resolution (int, optional): Largest resolution tried. Defaults to
            192.
        workers (int, optional): Number of processes. Defaults to the number of
            CPUs.

    Returns:
        pd.DataFrame: Mesh metadata of all draws in out_dir, sorted by draw.
    """
    t_wall = time.perf_counter()
    workers = workers or os.cpu_count()
    os.makedirs(out_dir, exist_ok=True)
    _check_design_info(out_dir, dict(seed=int(seed), bounds=BOUNDS, fmt=fmt,
                                     resolution=int(resolution),
                                     max_resolution=int(max_resolution)))

    draws = np.arange(start, start + n)
    design = design_table(seed, draws)
    _merge_table(os.path.join(out_dir, DESIGN_TABLE), design)

    paths = {d: os.path.join(out_dir, mesh_filename(seed, d, fmt)) for d in draws}
    todo = [d for d in draws if not os.path.exists(paths[d])]
    logger.info("Draws %d-%d: %d meshes exist, generating %d.",
                start, start + n - 1, n - len(todo), len(todo))

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(generate_one, int(d),
                               design.loc[d, SHAPE_COLUMNS].to_dict(), paths[d],
                               resolution, max_resolution)
                   for d in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            if i % 100 == 0 or i == len(futures):
                logger.info("%d / %d meshes done", i, len(futures))

    meta_path = os.path.join(out_dir, MESH_TABLE)
    if rows:
        meta = _merge_table(meta_path, pd.DataFrame(rows).set_index("draw"))
    elif os.path.exists(meta_path):
        meta = pd.read_csv(meta_path, index_col="draw")
    else:
        meta = pd.DataFrame()

    _log_run(out_dir, start, n, rows, workers, time.perf_counter() - t_wall, meta)

    if len(meta):
        failed = meta.index[(meta["status"] == "failed") & meta.index.isin(draws)]
        if len(failed):
            logger.warning("%d of %d draws failed (%s); see the error column "
                           "of %s.", len(failed), n, list(failed), meta_path)
    return meta


# region Run
if __name__ == "__main__":
    # need this in the main for multiprocessing
    out_dir = 'data/project/meshes/generated'
    n_draws = 3
    seed = 123

    design_path = os.path.join(out_dir, DESIGN_TABLE)
    start = (int(pd.read_csv(design_path, index_col="draw").index.max()) + 1
             if os.path.exists(design_path) else 0)

    generate_draws(out_dir, n_draws, seed, start = start)