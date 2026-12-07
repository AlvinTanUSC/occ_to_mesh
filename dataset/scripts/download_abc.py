"""
Download and extract ABC OBJ chunks (Koch et al., CVPR 2019).

    python dataset/scripts/download_abc.py --chunks 0 --extract
"""

import argparse
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.request

LIST_URL = "https://deep-geometry.github.io/abc-dataset/data/obj_v00.txt"


def chunk_list(cache: str):
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        urllib.request.urlretrieve(LIST_URL, cache)
    out = []
    with open(cache) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                out.append((parts[0], parts[1]))
    return out


def parse_chunks(spec: str, n: int):
    if spec == "all":
        return list(range(n))
    ids = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            ids.extend(range(int(a), int(b) + 1))
        else:
            ids.append(int(part))
    return ids


def expected_7z_size(path: str):
    """Total archive size from the 7z start header (signature + next-header offset/size)."""
    with open(path, "rb") as f:
        head = f.read(32)
    if len(head) < 32 or head[:6] != b"7z\xbc\xaf\x27\x1c":
        return None
    off, size = struct.unpack("<QQ", head[12:28])
    return 32 + off + size


def is_complete(path: str) -> bool:
    if not os.path.exists(path):
        return False
    exp = expected_7z_size(path)
    return exp is not None and os.path.getsize(path) == exp


def download(url: str, dest: str, retries: int = 5) -> None:
    if is_complete(dest):
        print(f"  {os.path.basename(dest)} already complete")
        return
    part = dest + ".part"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                done, t0, last = 0, time.time(), 0.0
                while True:
                    buf = r.read(1 << 22)
                    if not buf:
                        break
                    f.write(buf)
                    done += len(buf)
                    if time.time() - last > 30:
                        last = time.time()
                        print(f"    {done / 1e9:.2f} GB  {done / 1e6 / (last - t0):.1f} MB/s", flush=True)
            os.replace(part, dest)
            if is_complete(dest):
                return
            print(f"  size check failed for {dest} (attempt {attempt})")
        except Exception as e:
            print(f"  download error {e!r} (attempt {attempt})")
        time.sleep(10 * attempt)
    raise RuntimeError(f"failed to download {url}")


def extract(archive: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    exe = shutil.which("7z") or shutil.which("7zz") or shutil.which("7za")
    if exe:
        subprocess.run([exe, "x", "-y", f"-o{out_dir}", archive], check=True, stdout=subprocess.DEVNULL)
    else:
        import py7zr
        with py7zr.SevenZipFile(archive, "r") as z:
            z.extractall(out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", default="0", help='e.g. "0", "0-9", "0,5,7", "all"')
    ap.add_argument("--root", default="data/raw/abc")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--delete_archive", action="store_true", help="remove the .7z after extraction")
    ap.add_argument("--list", action="store_true", help="print URLs and exit")
    args = ap.parse_args()

    chunks = chunk_list(os.path.join(args.root, "obj_v00.txt"))
    ids = parse_chunks(args.chunks, len(chunks))
    for i in ids:
        url, name = chunks[i]
        if args.list:
            print(url, name)
            continue
        archive = os.path.join(args.root, name)
        out_dir = os.path.join(args.root, name[: -len(".7z")])
        done_flag = os.path.join(out_dir, ".extracted")
        if os.path.exists(done_flag):
            print(f"[{i:04d}] already extracted -> {out_dir}")
            continue
        print(f"[{i:04d}] downloading {name}", flush=True)
        download(url, archive)
        if args.extract:
            print(f"[{i:04d}] extracting -> {out_dir}", flush=True)
            extract(archive, out_dir)
            open(done_flag, "w").close()
            if args.delete_archive:
                os.remove(archive)
    return 0


if __name__ == "__main__":
    sys.exit(main())
