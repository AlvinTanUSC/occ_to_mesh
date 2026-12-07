"""Marching-cubes baselines on occupancy fields in the normalised [-1, 1]^3 frame."""

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from dataset.occupancy import occupancy_from_moments

from .marching_cubes import marching_cubes


def cell_centre_frame(res: int) -> Tuple[float, float]:
    """(origin, spacing) of voxel centres for an res^3 grid on [-1, 1]^3."""
    h = 2.0 / res
    return -1.0 + 0.5 * h, h


def mc_grid(occ: np.ndarray, iso: float = 0.5, ambiguity: str = "separate"):
    origin, h = cell_centre_frame(occ.shape[0])
    return marching_cubes(occ, iso, spacing=h, origin=(origin,) * 3, ambiguity=ambiguity)


def upsample_trilinear(occ: np.ndarray, factor: int) -> np.ndarray:
    """Trilinear interpolation of a cell-centred R^3 grid to the cell centres of (R*factor)^3."""
    R = occ.shape[0]
    Rf = R * factor
    u = (np.arange(Rf) + 0.5) / factor - 0.5
    U = np.meshgrid(u, u, u, indexing="ij")
    return map_coordinates(occ.astype(np.float64), U, order=1, mode="nearest")


def mc_grid_up(occ: np.ndarray, factor: int = 4, iso: float = 0.5, ambiguity: str = "separate"):
    return mc_grid(upsample_trilinear(occ, factor), iso, ambiguity)


def mc_field(lam: np.ndarray, order: int, res_field: int = 128, iso: float = 0.5,
             ambiguity: str = "separate"):
    f = occupancy_from_moments(lam, res_field, order=order, mode="point", clip=False)
    return mc_grid(f, iso, ambiguity)


@dataclass
class BaselineConfig:
    name: str
    kind: str
    source: str = "moment"
    res: int = 32
    order: Optional[int] = 32
    factor: int = 4
    res_field: int = 128
    iso: float = 0.5
    ambiguity: str = "separate"


def standard_configs(order: int = 32, res: int = 32, factor: int = 4, res_field: int = 128):
    """Baselines compared in evaluation/scripts/evaluate.py by default."""
    return [
        BaselineConfig(f"mc_exact_R{res}", "mc_grid", "exact", res),
        BaselineConfig(f"mc_exact_R{res}_up{factor}", "mc_grid_up", "exact", res, factor=factor),
        BaselineConfig(f"mc_moment_N{order}_R{res}", "mc_grid", "moment", res, order),
        BaselineConfig(f"mc_moment_N{order}_R{res}_up{factor}", "mc_grid_up", "moment", res, order, factor=factor),
        BaselineConfig(f"mc_field_N{order}_{res_field}", "mc_field", "moment", res, order, res_field=res_field),
    ]


def run_baseline(npz, cfg: BaselineConfig):
    """Run one baseline on a shape's npz arrays; returns (vertices, faces, seconds)."""
    t0 = time.perf_counter()
    if cfg.kind in ("mc_grid", "mc_grid_up"):
        if cfg.source == "exact":
            occ = np.asarray(npz[f"occ_exact_{cfg.res}"], dtype=np.float64)
        else:
            occ = occupancy_from_moments(np.asarray(npz["moments"], dtype=np.float64), cfg.res,
                                         order=cfg.order)
        if cfg.kind == "mc_grid":
            v, f = mc_grid(occ, cfg.iso, cfg.ambiguity)
        else:
            v, f = mc_grid_up(occ, cfg.factor, cfg.iso, cfg.ambiguity)
    elif cfg.kind == "mc_field":
        v, f = mc_field(np.asarray(npz["moments"], dtype=np.float64), cfg.order,
                        cfg.res_field, cfg.iso, cfg.ambiguity)
    else:
        raise ValueError(f"unknown baseline kind {cfg.kind!r}")
    return v, f, time.perf_counter() - t0
