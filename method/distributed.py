"""Device selection and multi-GPU gradient averaging for the training scripts (no DDP)."""

import builtins
import gc
import os

import torch
import torch.distributed as dist


class Dist:
    def __init__(self, rank=0, world=1, local_rank=0, device=None):
        self.rank, self.world, self.local_rank, self.device = rank, world, local_rank, device

    @property
    def main(self):
        return self.rank == 0

    @property
    def on(self):
        return self.world > 1


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def setup(device=None):
    """Device + process group."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device(device or default_device())
    if dev.type == "cuda":
        if dev.index is None:
            dev = torch.device("cuda", local_rank if world > 1 else 0)
        torch.cuda.set_device(dev)
    if world > 1:
        if dev.type == "mps":
            raise SystemExit("multi-process training needs CUDA (or CPU with gloo), not MPS")
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo")
        if rank != 0:
            _print = builtins.print

            def quiet(*a, force=False, **kw):
                if force:
                    _print(*a, **kw)
            builtins.print = quiet
    return Dist(rank, world, local_rank, dev)


def cleanup(d):
    if d.on and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def broadcast_params(model, d):
    """Make every replica start from rank 0's weights."""
    if d.on:
        for t in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(t.data, 0)


def allreduce_grads(model, d):
    """Sum the gradients over ranks, in one flat buffer."""
    if not d.on:
        return
    ps = [p for p in model.parameters() if p.requires_grad]
    for p in ps:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    flat = torch.cat([p.grad.reshape(-1) for p in ps])
    dist.all_reduce(flat)
    o = 0
    for p in ps:
        n = p.numel()
        p.grad.copy_(flat[o:o + n].view_as(p.grad))
        o += n


def allreduce(values, d, op="sum"):
    """Reduce a list of Python numbers over ranks (float64 on the process-group device)."""
    if not d.on:
        return list(values)
    t = torch.tensor([float(v) for v in values], dtype=torch.float64, device=d.device)
    dist.all_reduce(t, {"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX}[op])
    return t.tolist()


def gather_objects(obj, d):
    """List of `obj` from every rank (rank order)."""
    if not d.on:
        return [obj]
    out = [None] * d.world
    dist.all_gather_object(out, obj)
    return out


def broadcast_object(obj, d):
    if not d.on:
        return obj
    box = [obj]
    dist.broadcast_object_list(box, 0)
    return box[0]


def free(device):
    """Release cached allocator blocks (the batch shapes change every step)."""
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def peak_gb(device, reset=False):
    """
    GPU memory high-water mark: MPS driver allocation, or the CUDA allocator peak since the last
    reset.
    """
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    if device.type == "cuda":
        g = torch.cuda.max_memory_allocated(device) / 1e9
        if reset:
            torch.cuda.reset_peak_memory_stats(device)
        return g
    return 0.0
