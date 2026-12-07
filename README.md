# 3D Mesh Prediction from Coarse Occupancy Fields

Code for the paper. The input is a 64^3 occupancy grid rebuilt from the order-63 Legendre moments of an
ABC CAD shape (Koch et al., 2019). The output is a closed, manifold, consistently oriented triangle mesh.
The method predicts vertices per voxel (SlotNet), predicts each vertex's one-ring autoregressively
(RingNet), assembles the rings into a manifold mesh and closes the remaining holes. Marching cubes on
the same grid is the baseline.

| Directory | Contents |
|---|---|
| [`dataset/`](dataset/) | Legendre moments, occupancy reconstruction, ABC processing pipeline, loader |
| [`baseline/`](baseline/) | marching cubes (always closed and outward oriented) |
| [`evaluation/`](evaluation/) | Chamfer / F-score / normal consistency, NMC/NDC protocol, watertightness and self-intersections |
| [`method/`](method/) | targets, SlotNet, RingNet, assembly and closure, training and inference scripts |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt torch
source .venv/bin/activate
```

Run everything from the repository root. Tests:

```bash
for t in dataset/tests/test_moments.py dataset/tests/test_occupancy.py baseline/tests/test_marching_cubes.py \
         baseline/tests/test_run_baseline.py evaluation/tests/test_evaluation.py; do .venv/bin/python $t; done
.venv/bin/python method/tests/run_all.py
```

## Dataset

We built our own dataset of paired (coarse occupancy grid, ground-truth mesh) examples from the
**ABC dataset** of CAD models (Koch et al., CVPR 2019). ABC is a public collection of about one
million CAD models. We used only its first OBJ chunk, which holds 10,000 models.

- ABC website (terms of use, all chunks): <https://deep-geometry.github.io/abc-dataset/>
- Chunk we used, `abc_0000_obj_v00.7z` (7.9 GB compressed, about 80 GB extracted):
  <https://archive.nyu.edu/rest/bitstreams/89085/retrieve>
- List of all OBJ chunk URLs: <https://deep-geometry.github.io/abc-dataset/data/obj_v00.txt>

The processed dataset is too large for this repository. It can be rebuilt from ABC with one command,
which runs every step below (it is resumable, and needs a CUDA GPU for the exact moments):

```bash
bash dataset/scripts/run_server_pipeline.sh
```

How each shape is produced:

1. **Download.** [`download_abc.py`](dataset/scripts/download_abc.py) fetches the chunk from the
   official list, checks the archive size against its 7z header and extracts the OBJ files.
2. **Clean and filter** ([`mesh_io.py`](dataset/mesh_io.py)). Each mesh is loaded with trimesh;
   duplicate vertices are merged and degenerate or duplicate faces removed. Meshes that are not a
   closed, consistently oriented volume are rejected. Meshes over 20k faces are quadric-decimated to
   20k (rejected if that opens them). Faces are oriented outward.
3. **Normalise.** Each mesh is centred and scaled so its longest side spans [-0.9375, 0.9375], inside
   the [-1, 1]^3 moment domain.
4. **Reject overlapping shells** ([`pipeline.py`](dataset/pipeline.py)). Interpenetrating or nested
   parts would be counted twice by the occupancy and the moments, so shapes where more than 10^-4 of
   the volume is covered twice (measured by ray casting) are rejected.
5. **Moments.** Exact Legendre volume moments λ_mnp for 0 ≤ m, n, p ≤ 63 (a 64^3 tensor), computed on
   GPU with the divergence theorem and exact triangle quadrature ([`moments.py`](dataset/moments.py)).
6. **Occupancy grids.** The model input is the 64^3 grid rebuilt from the moments
   ([`occupancy.py`](dataset/occupancy.py)); its values can fall slightly outside [0, 1] because the
   series is truncated. Exact voxel occupancy fractions (by ray integration) are also stored; they are
   never given to the model, and are used for the thick/thin split of the test set.
7. **Surface samples.** 100k area-uniform points with normals on the GT mesh, seeded per shape, used
   by the metrics.
8. **Splits.** [`make_splits.py`](dataset/scripts/make_splits.py) shuffles the valid shapes with
   seed 0 and splits them 75 / 12.5 / 12.5 %. Chunk 0000 gives **5801** valid shapes:
   **4351 train, 725 dev, 725 test**.
9. **Learning targets** for the method ([`build_targets.py`](method/scripts/build_targets.py)): every
   GT mesh is remeshed to edge length h = 1/32 with feature-preserving isotropic remeshing (PyMeshLab,
   30° feature angle).

## Reproducing the results

**1. Dataset**: see [Dataset](#dataset) above.

Optional occupancy reconstruction evaluation:

```bash
python dataset/scripts/eval_reconstruction.py \
    --data data/processed/abc --split test --res 64 \
    --orders 8 16 24 32 48 63 --figure results/recon_slices.png
```

**2. Marching-cubes baseline** on the moment-rebuilt 64^3 grid:

```bash
python baseline/scripts/run_baseline.py --data data/processed/abc --split test --orders 63 --res 64 --workers 8
```

**3. Targets** (feature-preserving remesh, flags, one-rings, active voxels, slot assignment):

```bash
python method/scripts/build_targets.py --data data/processed/abc --split all --workers 8
```

**4. SlotNet**: train, then fine-tune with boundary-tolerant matching, then calibrate extraction on dev:

Training and fine-tuning use `torchrun`, with one process per GPU. The commands below use 8 GPUs.
For a different GPU count, change `--nproc_per_node=8` in each training command to
`--nproc_per_node=4` for 4 GPUs or `--nproc_per_node=1` for 1 GPU. This also applies to
RingNet below. `--workers` controls CPU workers, not the number of GPUs.

```bash
torchrun --standalone --nproc_per_node=8 -m method.scripts.train_slots --data data/processed/abc \
    --batch 8 --epochs 10 --run slots_base
torchrun --standalone --nproc_per_node=8 -m method.scripts.train_slots --data data/processed/abc \
    --init_ckpt results/method/slots/slots_base/best.pt --epochs 5 --lr 1e-4 --batch 8 \
    --max_active 16384 --boundary_tol 0.1 --run slots_ft
python -m method.scripts.sweep_extract --data data/processed/abc --split dev \
    --ckpt results/method/slots/slots_ft/best.pt
```

**5. RingNet** on clean, simulated and cached predicted vertex sets (30 / 30 / 40 %):

```bash
python -m method.scripts.dump_slot_predictions --data data/processed/abc --splits train dev \
    --ckpt results/method/slots/slots_base/best.pt --tau 0.5 --out data/processed/abc/slotpred_base
torchrun --standalone --nproc_per_node=8 -m method.scripts.train_rings --data data/processed/abc \
    --out results/method/rings/final --pred_sets data/processed/abc/slotpred_base \
    --shapes 4 --p_del_max 0.2 --p_ins_max 0.08 --sigma_max 0.5
```

**6. Inference** (τ = 0.5, merge distance 0.3h, full closure) and **evaluation**:

```bash
python -m method.scripts.predict_meshes --data data/processed/abc --split test \
    --slots_ckpt results/method/slots/slots_ft/best.pt --rings_ckpt results/method/rings/final/best.pt \
    --tau 0.5 --merge_dist 0.3 --close_holes full --out results/method/meshes/final
python evaluation/scripts/evaluate.py --data data/processed/abc --split test --include_gt \
    --pred_dirs results/baselines/mc_moment_N63_R64 results/method/meshes/final --out results/eval
python method/scripts/hole_stats.py --pred_dir results/method/meshes/final --records
```

**Optional: repair existing meshes and evaluate before/after closure.** Set `RAW_MESHES` to
the directory containing the existing meshes. This is unnecessary for fresh inference with
`--close_holes full` above, which already performs closure.

```bash
RAW_MESHES=results/method/meshes/raw
python method/scripts/close_existing.py \
    --in "$RAW_MESHES" --out results/method/meshes/closed --workers 8
python evaluation/scripts/evaluate.py \
    --data data/processed/abc --split test --include_gt \
    --pred_dirs results/baselines/mc_moment_N63_R64 \
    "$RAW_MESHES" results/method/meshes/closed \
    --workers 8 --out results/eval_closed
```

The commands show the main settings; the paper gives the exact schedules and checkpoint selection.
Every script prints its options with `--help`. `predict_meshes`, `dump_slot_predictions`
and `build_dataset` shard with `--shard k --num_shards n`.

## Data format

`data/processed/<name>/shapes/<id>.npz`:

| key | shape | meaning |
|---|---|---|
| `vertices`, `faces` | (V,3) f32, (F,3) i32 | normalised GT mesh in [-0.9375, 0.9375]^3, outward oriented |
| `moments` | (64,64,64) f32 | Legendre volume moments on [-1,1]^3 |
| `occ_exact_{16,32,64}` | (R,R,R) f32 | reference voxel occupancy fractions |
| `occ_moment_{16,32,64}` | (R,R,R) f32 | occupancy rebuilt from the moments, clipped to [0,1] |
| `surface_points`, `surface_normals` | (100k,3) f32 | surface samples for the metrics |

The method reads the unclipped occupancy with `OccupancyMeshDataset(root, split, res=64, order=63, clip=False)`.


## References

- S. Koch et al. *ABC: A Big CAD Model Dataset for Geometric Deep Learning.* CVPR 2019.
- W. E. Lorensen, H. E. Cline. *Marching Cubes.* SIGGRAPH 1987.
- P. Liepa. *Filling Holes in Meshes.* SGP 2003.
