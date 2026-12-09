"""moex/tools/ling3/stream_pipeline.py - Crash-resumable single-pass streaming FP8 -> IQ2_M GGUF driver
for inclusionAI/Ling-3.2-flash.

Provenance: drives ling3_stream_convert.cu, which follows llama.cpp's bailingmoe3 GGUF layout (MIT)
and inclusionAI/Ling-3.2-flash's modeling_bailing_moe_v3_vl.py (Apache-2.0; see THIRD_PARTY_NOTICES.md).

Downloads only 1-2 FP8 safetensors shards at a time (SHA-256 verified against the pinned HF commit),
feeds each layer to ling3_stream_convert for GPU FP8 calibration + imatrix + multi-thread
ggml_quantize_chunk + direct-offset split GGUF writing, and unlinks every finished shard immediately
to keep peak scratch disk usage bounded.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + "[pipeline] " + msg, flush=True)


def free_gib(path: pathlib.Path) -> float:
    return shutil.disk_usage(path).free / 1073741824.0


def fetch_shard_fast(base: str, f: dict, out: pathlib.Path, conns: int = 1) -> bool:
    """Download one shard with resume, low-speed reconnect watchdog, and SHA-256 verification.

    When conns <= 1, streams sequentially with on-the-fly SHA-256 and reconnects immediately if
    a CDN edge throttles below 2.5 MB/s for 20s.
    """
    name = f["name"].split("/")[-1]
    size = int(f["size"])
    want_sha = f["sha256"]
    dst = out / name
    ok = out / (name + ".sha256")
    if dst.exists() and dst.stat().st_size == size and ok.exists() and ok.read_text().split()[0] == want_sha:
        log(f"{name}: already present and SHA-256 verified")
        return True
    if conns <= 1:
        part = out / (name + ".part")
        sha, have = hashlib.sha256(), 0
        if part.exists():
            with open(part, "rb") as fh:
                while b := fh.read(4 << 20):
                    sha.update(b)
                    have += len(b)
            if have > size:
                part.unlink()
                sha, have = hashlib.sha256(), 0
            else:
                log(f"{name}: resuming after {have / 1e9:.2f}/{size / 1e9:.2f} GB")
        t0, last_log, n0, tries = time.time(), time.time(), have, 0
        url = base + f["name"]
        with open(part, "ab") as fh:
            while have < size:
                try:
                    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        if have and r.status != 206:
                            raise IOError(f"Range {have}- got HTTP {r.status}")
                        win_t = time.time()
                        win_b = 0
                        while have < size:
                            b = r.read(min(2 << 20, size - have))
                            if not b:
                                if have < size:
                                    raise IOError(f"truncated HTTP response at {have}/{size}")
                                break
                            fh.write(b)
                            sha.update(b)
                            have += len(b)
                            win_b += len(b)
                            tries = 0
                            now = time.time()
                            if now - last_log >= 60:
                                last_log = now
                                rate = (have - n0) / max(1e-9, now - t0)
                                eta = (size - have) / max(rate, 1.0) / 60.0
                                log(f"{name}: {have / 1e9:6.2f}/{size / 1e9:.2f} GB, {rate / 1e6:5.1f} MB/s, {eta:4.1f} min left")
                            if now - win_t >= 20:
                                w_rate = win_b / (now - win_t)
                                if w_rate < 2.5e6 and have < size:
                                    raise IOError(f"slow CDN edge ({w_rate / 1e6:.2f} MB/s over 20s) - reconnecting")
                                win_t, win_b = now, 0
                except (urllib.error.URLError, IOError, TimeoutError, ConnectionError) as e:
                    is_slow = "slow CDN edge" in str(e)
                    if not is_slow:
                        tries += 1
                        if tries > 40:
                            log(f"{name}: giving up after 40 retries at {have / 1e9:.2f} GB ({e})")
                            return False
                    fh.flush()
                    wait_s = 3 if is_slow else min(60, 5 * tries)
                    log(f"{name}: reconnect at {have / 1e9:.2f} GB ({e}); retrying in {wait_s} s")
                    time.sleep(wait_s)
        got = sha.hexdigest()
        if have != size or got != want_sha:
            part.rename(out / (name + ".bad"))
            log(f"{name}: SHA-256 mismatch got={got} want={want_sha}")
            return False
        part.rename(dst)
        ok.write_text(f"{got}  {name}\n")
        dt = time.time() - t0
        log(f"{name}: done, SHA-256 matches ({size / 1e9:.2f} GB in {dt / 60:.1f} min, {(size - n0) / max(dt, 1e-6) / 1e6:.1f} MB/s)")
        return True

    part = out / (name + ".part")
    done_meta = out / (name + ".ranges.json")
    n_parts = max(1, min(conns, 8))
    chunk = (size + n_parts - 1) // n_parts
    ranges = [(i * chunk, min(size, (i + 1) * chunk)) for i in range(n_parts) if i * chunk < size]

    # Resume completed stripe offsets if compatible
    completed: list[bool] = [False] * len(ranges)
    if part.exists() and part.stat().st_size == size and done_meta.exists():
        try:
            st = json.loads(done_meta.read_text())
            if st.get("size") == size and st.get("ranges") == [list(r) for r in ranges]:
                completed = [bool(x) for x in st["completed"]]
        except Exception:
            pass
    if not part.exists() or part.stat().st_size != size:
        with open(part, "wb") as fh:
            fh.truncate(size)
        completed = [False] * len(ranges)

    meta_lock = threading.Lock()
    bytes_done = [sum(b - a for (a, b), c in zip(ranges, completed) if c)]
    t0 = time.time()
    last_log = [t0]
    url = base + f["name"]

    def save_meta() -> None:
        done_meta.write_text(json.dumps({"size": size, "ranges": [list(r) for r in ranges], "completed": completed}))

    def dl_stripe(idx: int) -> bool:
        if completed[idx]:
            return True
        a, b = ranges[idx]
        cur = a
        tries = 0
        fd = os.open(str(part), os.O_WRONLY)
        try:
            while cur < b:
                try:
                    req = urllib.request.Request(url, headers={"Range": f"bytes={cur}-{b - 1}"})
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        if resp.status != 206:
                            raise IOError(f"stripe {idx}: HTTP {resp.status} for {cur}-{b-1}")
                        while cur < b:
                            buf = resp.read(min(2 << 20, b - cur))
                            if not buf:
                                if cur < b:
                                    raise IOError(f"stripe {idx}: truncated HTTP response at {cur}/{b}")
                                break
                            os.pwrite(fd, buf, cur)
                            cur += len(buf)
                            tries = 0
                            with meta_lock:
                                bytes_done[0] += len(buf)
                                now = time.time()
                                if now - last_log[0] >= 30:
                                    last_log[0] = now
                                    rate = bytes_done[0] / max(1e-9, now - t0)
                                    eta = (size - bytes_done[0]) / max(rate, 1.0) / 60.0
                                    log(f"{name}: {bytes_done[0]/1e9:6.2f}/{size/1e9:.2f} GB, "
                                        f"{rate/1e6:5.1f} MB/s ({n_parts} conns), {eta:4.1f} min left")
                except (urllib.error.URLError, IOError, TimeoutError, ConnectionError) as e:
                    tries += 1
                    if tries > 30:
                        log(f"{name} stripe {idx}: failed after 30 tries ({e})")
                        return False
                    time.sleep(min(60, 3 * tries))
        finally:
            os.close(fd)
        with meta_lock:
            completed[idx] = True
            save_meta()
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as ex:
        results = list(ex.map(dl_stripe, range(len(ranges))))
    if not all(results):
        return False

    # Verify full-file SHA-256 streaming from disk
    sha = hashlib.sha256()
    with open(part, "rb") as fh:
        while blk := fh.read(8 << 20):
            sha.update(blk)
    got = sha.hexdigest()
    if got != want_sha:
        part.rename(out / (name + ".bad"))
        if done_meta.exists():
            done_meta.unlink()
        log(f"{name}: SHA-256 mismatch got={got} want={want_sha}")
        return False
    part.rename(dst)
    if done_meta.exists():
        done_meta.unlink()
    ok.write_text(f"{got}  {name}\n")
    dt = time.time() - t0
    log(f"{name}: done, SHA-256 matches ({size/1e9:.2f} GB in {dt/60:.1f} min, {size/max(dt,1e-6)/1e6:.1f} MB/s)")
    return True


def extract_vision_safetensors(shards: list[pathlib.Path], out_path: pathlib.Path) -> None:
    """Save all model.visual.* + linear_proj.* tensors verbatim across dense shards into a standalone safetensors file."""
    if out_path.exists() and out_path.stat().st_size > 100_000_000:
        log(f"vision weights already saved at {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    found: dict[str, tuple[pathlib.Path, dict, int, int]] = {}
    sources: list[str] = []
    for sh_path in shards:
        with open(sh_path, "rb") as src:
            hlen = struct.unpack("<Q", src.read(8))[0]
            hdr = json.loads(src.read(hlen))
            base = 8 + hlen
            hit = False
            for k, info in hdr.items():
                if k.startswith(("model.visual.", "linear_proj.")) and k not in found:
                    a, b = info["data_offsets"]
                    found[k] = (sh_path, info, base + a, b - a)
                    hit = True
            if hit:
                sources.append(sh_path.name)
    if not found:
        log("no vision tensors found in dense shards - skipping")
        return
    vis_keys = sorted(found.keys())
    new_hdr: dict = {"__metadata__": {"source": "inclusionAI/Ling-3.2-flash", "extracted_from": ",".join(sources)}}
    cur = 0
    copies: list[tuple[pathlib.Path, int, int]] = []
    for k in vis_keys:
        sh_path, info, off, n = found[k]
        new_hdr[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [cur, cur + n]}
        copies.append((sh_path, off, n))
        cur += n
    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    # Pad header JSON with spaces to 8-byte alignment
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    tmp = out_path.with_suffix(".safetensors.tmp")
    open_files: dict[pathlib.Path, object] = {}
    try:
        with open(tmp, "wb") as dst:
            dst.write(struct.pack("<Q", len(hdr_bytes)))
            dst.write(hdr_bytes)
            for sh_path, off, n in copies:
                src = open_files.get(sh_path)
                if src is None:
                    src = open(sh_path, "rb")
                    open_files[sh_path] = src
                src.seek(off)
                rem = n
                while rem > 0:
                    buf = src.read(min(rem, 8 << 20))
                    if not buf:
                        raise IOError(f"short read extracting vision tensors from {sh_path.name}")
                    dst.write(buf)
                    rem -= len(buf)
    finally:
        for f in open_files.values():
            f.close()
    tmp.rename(out_path)
    log(f"saved {len(vis_keys)} vision tensors to {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)")


class Worker:
    def __init__(self, cmd: list[str], log_path: pathlib.Path) -> None:
        self.log_f = open(log_path, "a", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._err_thread = threading.Thread(target=self._pump_err, daemon=True)
        self._err_thread.start()

    def _pump_err(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            sys.stderr.write(line)
            sys.stderr.flush()
            self.log_f.write(line)
            self.log_f.flush()

    def send(self, line: str, expect_prefix: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            rc = self.proc.wait()
            raise RuntimeError(f"worker exited early (rc={rc}) waiting for {expect_prefix}")
        resp = resp.strip()
        if not resp.startswith(expect_prefix):
            raise RuntimeError(f"worker unexpected reply {resp!r}, expected prefix {expect_prefix!r}")
        return resp

    def close(self) -> int:
        try:
            if self.proc.poll() is None:
                self.send("QUIT", "OK QUIT")
        except Exception:
            pass
        rc = self.proc.wait()
        self._err_thread.join(timeout=5)
        self.log_f.close()
        return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True, help="path to ling3_stream_convert binary")
    ap.add_argument("--repo", default="inclusionAI/Ling-3.2-flash")
    ap.add_argument("--rev", default="e3042e5f03c61d012b1574a0956bb03b16f464fc")
    ap.add_argument("--model-dir", required=True, help="FP8 scratch directory with config/index/schedule")
    ap.add_argument("--meta-kvs", required=True)
    ap.add_argument("--calib-tokens", required=True)
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--out", required=True, help="output GGUF prefix")
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--save-vision", default="", help="optional path to save extracted vision.safetensors from shard 1")
    ap.add_argument("--layers", type=int, default=72, help="trunk layers (default 72)")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--split-gb", type=float, default=38.0)
    ap.add_argument("--threads", type=int, default=19)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--conns", type=int, default=4, help="parallel Range connections per shard download")
    ap.add_argument("--min-free-gib", type=float, default=22.0, help="abort before downloading if free disk < this")
    ap.add_argument("--keep-shards", action="store_true", help="do not unlink finished FP8 shards (for slice tests)")
    ap.add_argument("--cleanup-dense", action="store_true", help="delete dense shards 1-2 after FINALIZE passes")
    a = ap.parse_args()

    if a.layers < 1 or a.layers > 72:
        raise SystemExit("--layers must be in 1..72 (Ling-3.2-flash 72-layer backbone)")
    if a.layers != 72 and not a.no_mtp:
        raise SystemExit("--layers != 72 requires --no-mtp (NextN MTP is fixed at blk.72)")

    mdir = pathlib.Path(a.model_dir)
    sdir = pathlib.Path(a.state_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    sched = json.loads(pathlib.Path(a.schedule).read_text(encoding="utf-8"))
    dense_shards: list[str] = sched["dense_shards"]
    layer_shards: dict[str, list[str]] = sched["layer_shards"]
    delete_after: dict[str, list[str]] = sched["delete_after_layer"]
    shard_meta: dict[str, dict] = sched["shards"]
    base_url = f"https://huggingface.co/{a.repo}/resolve/{a.rev}/"

    state_file = sdir / "pipeline_state.json"
    if state_file.exists():
        st = json.loads(state_file.read_text(encoding="utf-8"))
    else:
        st = {"init_done": False, "last_layer": -1, "head_done": False, "finalized": False, "rev": a.rev}

    def save_state() -> None:
        tmp = state_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
        tmp.rename(state_file)

    if st.get("finalized"):
        log("pipeline already finalized; nothing to do.")
        return 0

    def sweep_finished_shards(up_to_layer: int) -> None:
        """Delete any non-dense shard whose last consumer <= up_to_layer (recovers space after an interrupted delete)."""
        if a.keep_shards or up_to_layer < 0:
            return
        for k_il, shs in delete_after.items():
            if int(k_il) <= up_to_layer:
                for sh in shs:
                    p = mdir / sh
                    if p.exists():
                        sz = p.stat().st_size
                        p.unlink()
                        log(f"swept leftover finished shard {sh} ({sz/1e9:.2f} GB) -> {free_gib(mdir):.1f} GiB free")
                    sha_p = mdir / (sh + ".sha256")
                    if sha_p.exists():
                        sha_p.unlink()

    sweep_finished_shards(int(st["last_layer"]))

    def ensure_shard(name: str) -> None:
        dst = mdir / name
        meta = shard_meta.get(name)
        if meta is None:
            if dst.exists():
                return
            raise RuntimeError(
                f"shard metadata (size/sha256) missing for {name} in {a.schedule}: "
                "re-run prep_meta_and_calib.py with hf_tree.json present in --model-dir"
            )
        ok = mdir / (name + ".sha256")
        if dst.exists() and dst.stat().st_size == meta["size"] and ok.exists() and ok.read_text().split()[0] == meta["sha256"]:
            return
        fg = free_gib(mdir)
        if fg < a.min_free_gib:
            raise RuntimeError(f"low disk space ({fg:.1f} GiB free < {a.min_free_gib:.1f} GiB) before fetching {name}")
        fdict = {"name": name, "size": meta["size"], "sha256": meta["sha256"]}
        if not fetch_shard_fast(base_url, fdict, mdir, conns=a.conns):
            raise RuntimeError(f"failed downloading {name}")

    # 1. Ensure dense shards (1 & 2) are present
    for sh in dense_shards:
        ensure_shard(sh)

    # 2. Optionally preserve all vision tensors from dense shards right away
    if a.save_vision:
        extract_vision_safetensors([mdir / sh for sh in dense_shards], pathlib.Path(a.save_vision))

    # Build ordered list of layers to run
    layers_to_run = list(range(a.layers))
    if not a.no_mtp:
        layers_to_run.append(a.layers)  # blk.72

    # Background single-shard prefetcher (strictly bounded unreleased shards to cap scratch disk usage)
    prefetch_lock = threading.Lock()
    prefetch_futs: dict[str, concurrent.futures.Future] = {}
    fetched_or_queued: set[str] = set()
    unreleased: set[str] = set()
    prefetch_ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    needed_shards_order: list[str] = []
    next_prefetch_idx = 0

    def wait_shard(sh: str) -> None:
        if sh in dense_shards:
            ensure_shard(sh)
            return
        with prefetch_lock:
            fut = prefetch_futs.get(sh)
            if fut is None:
                fetched_or_queued.add(sh)
                unreleased.add(sh)
        if fut is None:
            ensure_shard(sh)
        else:
            fut.result()

    def maybe_prefetch_more() -> None:
        nonlocal next_prefetch_idx
        with prefetch_lock:
            while next_prefetch_idx < len(needed_shards_order):
                sh = needed_shards_order[next_prefetch_idx]
                if sh in fetched_or_queued:
                    next_prefetch_idx += 1
                    continue
                if len(unreleased) >= 3:
                    break
                next_prefetch_idx += 1
                fetched_or_queued.add(sh)
                unreleased.add(sh)
                prefetch_futs[sh] = prefetch_ex.submit(ensure_shard, sh)

    # Launch persistent C++/CUDA worker
    wcmd = [
        a.exe,
        "--model-dir", str(mdir),
        "--meta-kvs", a.meta_kvs,
        "--calib-tokens", a.calib_tokens,
        "--out", a.out,
        "--state-dir", str(sdir),
        "--layers", str(a.layers),
        "--split-gb", str(a.split_gb),
        "--threads", str(a.threads),
        "--gpu", str(a.gpu),
    ]
    if a.no_mtp:
        wcmd.append("--no-mtp")

    log("starting worker: " + " ".join(wcmd))
    worker = Worker(wcmd, sdir / "convert.log")
    t_start = time.time()

    try:
        if not st["init_done"]:
            worker.send("INIT", "OK INIT")
            st["init_done"] = True
            save_state()
        else:
            resp = worker.send(f"RESUME {st['last_layer']}", "OK RESUME")
            parts = resp.split()
            if len(parts) >= 3:
                actual_last = int(parts[2])
                if actual_last > int(st["last_layer"]):
                    log(f"worker checkpoint already committed layer {actual_last}; advancing pipeline state")
                    st["last_layer"] = actual_last
                    save_state()
                    sweep_finished_shards(actual_last)

        # Compute remaining layers & unique expert shards AFTER INIT/RESUME has settled st["last_layer"]
        remaining_layers = [il for il in layers_to_run if il > st["last_layer"]]
        seen_sh = set(dense_shards)
        for il in remaining_layers:
            for sh in layer_shards.get(str(il), []):
                if sh not in seen_sh:
                    seen_sh.add(sh)
                    needed_shards_order.append(sh)
        maybe_prefetch_more()

        for il in remaining_layers:
            # Run HEAD right after the last trunk layer and before MTP blk.72 (prints FP8 PPL!)
            if il == a.layers and not st["head_done"]:
                worker.send("HEAD", "OK HEAD")
                st["head_done"] = True
                save_state()

            req_shards = layer_shards.get(str(il), [])
            # Ensure all shards needed for layer il are downloaded & verified
            for sh in req_shards:
                wait_shard(sh)

            # Top up prefetch queue (bounded to at most 3 unreleased non-dense shards total)
            maybe_prefetch_more()

            worker.send(f"LAYER {il}", f"OK LAYER {il}")
            st["last_layer"] = il
            save_state()

            # Immediately close & delete any shard whose last consumer was layer il!
            if not a.keep_shards:
                for sh in delete_after.get(str(il), []):
                    worker.send(f"CLOSE_SHARD {sh}", "OK CLOSE_SHARD")
                    p = mdir / sh
                    if p.exists():
                        sz = p.stat().st_size
                        p.unlink()
                        sha_p = mdir / (sh + ".sha256")
                        if sha_p.exists():
                            sha_p.unlink()
                        log(f"deleted finished shard {sh} ({sz/1e9:.2f} GB) -> {free_gib(mdir):.1f} GiB free")
                    with prefetch_lock:
                        unreleased.discard(sh)
                maybe_prefetch_more()

        if not st["head_done"]:
            worker.send("HEAD", "OK HEAD")
            st["head_done"] = True
            save_state()

        worker.send("FINALIZE", "OK FINALIZE")
        st["finalized"] = True
        save_state()
        rc = worker.close()
        if rc != 0:
            raise RuntimeError(f"worker exited with rc={rc}")

        if a.cleanup_dense and not a.keep_shards:
            for sh in dense_shards:
                p = mdir / sh
                if p.exists():
                    p.unlink()
                sha_p = mdir / (sh + ".sha256")
                if sha_p.exists():
                    sha_p.unlink()
            log(f"cleaned up dense shards -> {free_gib(mdir):.1f} GiB free")

        elapsed = time.time() - t_start
        log(f"ALL DONE in {elapsed/60:.1f} min! Free disk: {free_gib(mdir):.1f} GiB")
        return 0
    finally:
        prefetch_ex.shutdown(wait=False)


if __name__ == "__main__":
    raise SystemExit(main())
