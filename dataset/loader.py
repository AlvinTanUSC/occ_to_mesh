"""Reader for the processed occupancy / mesh dataset."""

import json
import os
from typing import Optional

import numpy as np

from .occupancy import occupancy_from_moments


class OccupancyMeshDataset:
    """Occupancy grids with their GT meshes and surface samples, one item per shape."""

    def __init__(self, root: str, split: Optional[str] = "train", res: int = 32,
                 source: str = "moment", order: Optional[int] = None,
                 clip: bool = True, binary: bool = False, load_surface: bool = True):
        self.root, self.res, self.source = root, res, source
        self.order, self.clip, self.binary, self.load_surface = order, clip, binary, load_surface
        self.input_order = None
        cfg_path = os.path.join(root, "config_shard0.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                self.input_order = json.load(f).get("input_order")
        if split is None:
            with open(os.path.join(root, "index.jsonl")) as f:
                self.ids = [json.loads(line)["id"] for line in f]
        else:
            with open(os.path.join(root, "splits.json")) as f:
                self.ids = json.load(f)[split]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        sid = self.ids[i]
        with np.load(os.path.join(self.root, "shapes", sid + ".npz")) as z:
            if self.source == "exact":
                occ = z[f"occ_exact_{self.res}"]
            elif self.source == "moment":
                key = f"occ_moment_{self.res}"
                if self.order is None and self.clip and key in z.files:
                    occ = z[key]
                else:
                    lam = z["moments"].astype(np.float64)
                    order = self.order
                    if order is None and self.input_order is not None:
                        order = min(self.input_order, lam.shape[0] - 1)
                    occ = occupancy_from_moments(lam, self.res, order=order,
                                                 clip=self.clip).astype(np.float32)
            else:
                raise ValueError(f"unknown source {self.source!r}")
            item = {"id": sid, "vertices": z["vertices"], "faces": z["faces"]}
            if self.load_surface and "surface_points" in z.files:
                item["surface_points"] = z["surface_points"]
                item["surface_normals"] = z["surface_normals"]
        if self.binary:
            occ = (occ > 0.5).astype(np.float32)
        item["occupancy"] = occ
        return item
