"""Surface accuracy metrics (Chamfer, F-score, normal consistency) and the NMC/NDC protocol."""

from typing import Dict, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def sample_surface(vertices: np.ndarray, faces: np.ndarray, n: int,
                   seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Area-uniform surface samples and their face normals."""
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts), np.asarray(mesh.face_normals[fidx])


def point_to_mesh(pts: np.ndarray, vertices: np.ndarray, faces: np.ndarray,
                  seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Distance from each point to the mesh surface and the unit normal of the closest face."""
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    normals = np.asarray(mesh.face_normals)
    try:
        import igl
        sqr, fidx, _ = igl.point_mesh_squared_distance(
            np.ascontiguousarray(pts, dtype=np.float64),
            np.ascontiguousarray(vertices, dtype=np.float64),
            np.ascontiguousarray(faces, dtype=np.int64))
        return np.sqrt(np.maximum(sqr, 0.0)), normals[np.asarray(fidx, dtype=np.int64)]
    except ImportError:
        dense, didx = trimesh.sample.sample_surface(mesh, 1_000_000, seed=seed)
        d, i = cKDTree(dense).query(pts, workers=-1)
        return d, normals[didx[i]]


def surface_metrics(
    pred_pts: np.ndarray, pred_nrm: np.ndarray, pred_v: np.ndarray, pred_f: np.ndarray,
    gt_pts: np.ndarray, gt_nrm: np.ndarray, gt_v: np.ndarray, gt_f: np.ndarray,
    scale: float = 1.0, tau: float = 0.005,
) -> Dict[str, float]:
    """Metrics from samples of each surface against the other surface."""
    d_pg, n_g_at_p = point_to_mesh(pred_pts, gt_v, gt_f)
    d_gp, n_p_at_g = point_to_mesh(gt_pts, pred_v, pred_f)
    d_pg = d_pg * scale
    d_gp = d_gp * scale
    precision = float(np.mean(d_pg < tau))
    recall = float(np.mean(d_gp < tau))
    fscore = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    nc_pg = np.abs(np.sum(pred_nrm * n_g_at_p, axis=1))
    nc_gp = np.abs(np.sum(gt_nrm * n_p_at_g, axis=1))
    return {
        "chamfer_l1": float(0.5 * (d_pg.mean() + d_gp.mean())),
        "chamfer_l2": float(0.5 * ((d_pg ** 2).mean() + (d_gp ** 2).mean())),
        "precision": precision,
        "recall": recall,
        "fscore": float(fscore),
        "normal_consistency": float(0.5 * (nc_pg.mean() + nc_gp.mean())),
    }


def mesh_metrics(
    pred_vertices: np.ndarray, pred_faces: np.ndarray,
    gt_vertices: np.ndarray, gt_faces: np.ndarray,
    gt_pts: Optional[np.ndarray] = None, gt_nrm: Optional[np.ndarray] = None,
    n_samples: int = 100_000, bound: float = 0.9375, tau: float = 0.005, seed: int = 0,
) -> Dict[str, float]:
    """Compare a predicted mesh with the GT mesh."""
    if len(pred_faces) == 0:
        return {"chamfer_l1": float("nan"), "chamfer_l2": float("nan"), "precision": 0.0,
                "recall": 0.0, "fscore": 0.0, "normal_consistency": 0.0}
    if gt_pts is None:
        gt_pts, gt_nrm = sample_surface(gt_vertices, gt_faces, n_samples, seed + 1)
    pts, nrm = sample_surface(pred_vertices, pred_faces, n_samples, seed)
    return surface_metrics(pts, nrm, pred_vertices, pred_faces, gt_pts, gt_nrm,
                           gt_vertices, gt_faces, scale=1.0 / (2.0 * bound), tau=tau)


# NMC / NDC protocol (Chen & Zhang 2021, Chen et al. 2022): GT bbox centred with diagonal 1,
# 100k area-uniform samples per mesh, point-to-point distances, Chamfer = SUM of the two
# directional means, F1 at 0.003, edge samples = points with a neighbour within 0.004 whose
# |normal dot| < 0.2, edge F1 at 0.005.
NMC_F1_THRESHOLD = 0.003
NMC_EF1_RADIUS = 0.004
NMC_EF1_DOT = 0.2
NMC_EF1_THRESHOLD = 0.005


def _nmc_edge_points(pts: np.ndarray, nrm: np.ndarray, tree: cKDTree) -> np.ndarray:
    pairs = tree.query_pairs(NMC_EF1_RADIUS, output_type="ndarray")
    sharp = np.abs(np.sum(nrm[pairs[:, 0]] * nrm[pairs[:, 1]], axis=1)) < NMC_EF1_DOT
    flags = np.zeros(len(pts), dtype=bool)
    flags[pairs[sharp].ravel()] = True
    return pts[flags]


def _nmc_f1(d_gp: np.ndarray, d_pg: np.ndarray, tau: float) -> float:
    recall, precision = float(np.mean(d_gp < tau)), float(np.mean(d_pg < tau))
    return 2 * recall * precision / (recall + precision) if recall + precision > 0 else 0.0


def nmc_metrics(
    pred_vertices: np.ndarray, pred_faces: np.ndarray,
    gt_vertices: np.ndarray, gt_faces: np.ndarray,
    n_samples: int = 100_000, seed: int = 0,
) -> Dict[str, float]:
    """CD-L1, CD-L2, F1, NC, ECD (squared) and EF1 under the NMC/NDC evaluation protocol."""
    if len(pred_faces) == 0:
        return {"nmc_cd_l1": float("nan"), "nmc_cd_l2": float("nan"), "nmc_f1": 0.0,
                "nmc_nc": 0.0, "nmc_ecd": float("nan"), "nmc_ef1": 0.0}
    gv = np.asarray(gt_vertices, dtype=np.float64)
    lo, hi = gv.min(0), gv.max(0)
    centre, diag = 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))
    gt_pts, gt_nrm = sample_surface((gv - centre) / diag, gt_faces, n_samples, seed + 1)
    pts, nrm = sample_surface((np.asarray(pred_vertices, np.float64) - centre) / diag,
                              pred_faces, n_samples, seed)

    pred_tree, gt_tree = cKDTree(pts), cKDTree(gt_pts)
    d_gp, i_gp = pred_tree.query(gt_pts, workers=-1)
    d_pg, i_pg = gt_tree.query(pts, workers=-1)
    nc = 0.5 * (np.abs(np.sum(gt_nrm * nrm[i_gp], 1)).mean() + np.abs(np.sum(nrm * gt_nrm[i_pg], 1)).mean())

    gt_edge = _nmc_edge_points(gt_pts, gt_nrm, gt_tree)
    pred_edge = _nmc_edge_points(pts, nrm, pred_tree)
    if len(gt_edge) == 0:
        ecd, ef1 = 0.0, 1.0
    else:
        if len(pred_edge) == 0:
            pred_edge = np.zeros((486, 3))
        de_gp, _ = cKDTree(pred_edge).query(gt_edge, workers=-1)
        de_pg, _ = cKDTree(gt_edge).query(pred_edge, workers=-1)
        ecd = float((de_gp ** 2).mean() + (de_pg ** 2).mean())
        ef1 = _nmc_f1(de_gp, de_pg, NMC_EF1_THRESHOLD)

    return {
        "nmc_cd_l1": float(d_gp.mean() + d_pg.mean()),
        "nmc_cd_l2": float((d_gp ** 2).mean() + (d_pg ** 2).mean()),
        "nmc_f1": _nmc_f1(d_gp, d_pg, NMC_F1_THRESHOLD),
        "nmc_nc": float(nc),
        "nmc_ecd": ecd,
        "nmc_ef1": ef1,
    }
