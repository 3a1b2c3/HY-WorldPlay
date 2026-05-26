"""Iterate assets/test_case.csv and run generate.py once per (image, caption) row.

Invoked by run.bat when no --image_path is given. Each row spawns a fresh
generate.py subprocess (model reloads per example). Outputs land at
outputs/<image_stem>.mp4. Skips rows whose output already exists.

Why a separate Python driver instead of looping in cmd:
  - CSV captions are multi-line + comma-laden + quoted strings; cmd's parser
    can't tokenize them safely.
  - generate.py argparse needs the full caption as one --prompt argument; we
    use subprocess.run(args_list) so the OS hands the string through verbatim.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import os
import subprocess
import sys
from collections import deque
from pathlib import Path


def _resolve_path(repo_root: Path, image_name: str) -> Path:
    """Resolve a CSV image_name (like ./assets/img/1.png) relative to repo root."""
    p = Path(image_name)
    if p.is_absolute():
        return p
    return (repo_root / image_name).resolve()


# Native-crash exit codes on Windows worth flagging explicitly so the user
# doesn't have to look up 0xCxxx hex. Anything else just shows the raw int.
_WIN_CRASH_NAMES = {
    3221225477: "0xC0000005 ACCESS_VIOLATION (segfault — likely C/CUDA extension)",
    3221225725: "0xC00000FD STACK_OVERFLOW",
    3221225781: "0xC0000135 DLL_NOT_FOUND",
    3221225794: "0xC0000142 DLL_INIT_FAILED",
    3221226356: "0xC0000374 HEAP_CORRUPTION",
}


def _stream_to_log(cmd, env, cwd, log_path: Path, tail_size: int = 60):
    """Run cmd, tee combined stdout+stderr to log_path AND terminal.

    Returns (returncode, tail_lines). tail_lines is the last `tail_size`
    lines of output — handy to re-print after a native crash that loses
    the in-buffer scrollback.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tail = deque(maxlen=tail_size)
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        lf.write(f"# {' '.join(repr(a) if ' ' in a else a for a in cmd)}\n")
        lf.write(f"# started {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        lf.flush()
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            tail.append(line.rstrip("\n"))
    rc = proc.wait()
    return rc, list(tail)


def main() -> int:
    p = argparse.ArgumentParser(description="Run HY-WorldPlay on every row of test_case.csv.")
    p.add_argument("--repo-root", default=os.path.dirname(os.path.abspath(__file__)))
    p.add_argument("--csv", default=None,
                   help="CSV path (default: <repo-root>/assets/test_case.csv).")
    p.add_argument("--output-root", default=None,
                   help="Output dir (default: <repo-root>/outputs).")
    p.add_argument("--model-path", required=True)
    p.add_argument("--action-ckpt", required=True)
    p.add_argument("--venv-py", default=sys.executable,
                   help="Python interpreter to use for generate.py (default: this one).")
    p.add_argument("--resolution", default="480p")
    p.add_argument("--aspect-ratio", default="16:9")
    p.add_argument("--video-length", default="125")
    p.add_argument("--seed", default="1")
    p.add_argument("--pose", default="w-31")
    p.add_argument("--num-inference-steps", default="4")
    p.add_argument("--model-type", default="ar")
    p.add_argument("--rewrite", default="false")
    p.add_argument("--sr", default="false")
    p.add_argument("--limit", type=int, default=0,
                   help="If >0, stop after this many rows (debug).")
    p.add_argument("--skip-existing", action="store_true", default=True,
                   help="Skip rows whose output mp4 already exists.")
    args = p.parse_args()

    repo_root = Path(args.repo_root).resolve()
    csv_path = Path(args.csv) if args.csv else (repo_root / "assets" / "test_case.csv")
    out_root = Path(args.output_root) if args.output_root else (repo_root / "outputs")
    out_root.mkdir(parents=True, exist_ok=True)

    if not csv_path.is_file():
        print(f"ERROR: CSV not found: {csv_path}", file=sys.stderr)
        return 2

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if args.limit > 0:
        rows = rows[: args.limit]

    print(f"[run_all] {len(rows)} examples from {csv_path.name}", flush=True)

    failed = 0
    for i, row in enumerate(rows, 1):
        image_name = row["image_name"].strip()
        caption = row["caption"].strip()
        image_path = _resolve_path(repo_root, image_name)
        stem = image_path.stem
        output_path = out_root / f"{stem}.mp4"

        if args.skip_existing and output_path.exists():
            print(f"[{i}/{len(rows)}] SKIP {stem} (output exists)", flush=True)
            continue
        if not image_path.is_file():
            print(f"[{i}/{len(rows)}] SKIP {stem} (image missing: {image_path})", flush=True)
            failed += 1
            continue

        print(f"[{i}/{len(rows)}] {stem}  ->  {output_path.name}", flush=True)
        print(f"    image  : {image_path}", flush=True)
        print(f"    prompt : {caption[:120]}{'...' if len(caption) > 120 else ''}", flush=True)

        # `-X utf8` forces Python's UTF-8 mode (PEP 540) so emoji prints in
        # worldplay_video_pipeline.py don't crash with cp1252 charmap errors
        # when the child's stdout is piped (which sometimes overrides
        # PYTHONIOENCODING=utf-8 on Windows).
        cmd = [
            args.venv_py, "-X", "utf8", str(repo_root / "hyvideo" / "generate.py"),
            "--model_path", args.model_path,
            "--action_ckpt", args.action_ckpt,
            "--model_type", args.model_type,
            "--prompt", caption,
            "--image_path", str(image_path),
            "--resolution", args.resolution,
            "--aspect_ratio", args.aspect_ratio,
            "--video_length", args.video_length,
            "--seed", args.seed,
            "--rewrite", args.rewrite,
            "--sr", args.sr,
            "--save_pre_sr_video", "true",
            "--pose", args.pose,
            "--output_path", str(output_path),
            "--few_step", "true",
            "--num_inference_steps", args.num_inference_steps,
            "--use_vae_parallel", "false",
            "--use_sageattn", "false",
            "--use_fp8_gemm", "false",
            "--transformer_resident_ar_rollout", "true",
        ]
        # Pre-set the env vars the gloo-bootstrap branch in generate.py needs.
        env = os.environ.copy()
        env.setdefault("WORLD_SIZE", "1")
        env.setdefault("RANK", "0")
        env.setdefault("LOCAL_RANK", "0")
        env.setdefault("MASTER_ADDR", "127.0.0.1")
        env.setdefault("MASTER_PORT", "29500")
        env.setdefault("PYTHONPATH", str(repo_root))
        # Better-logging knobs:
        # - PYTHONFAULTHANDLER=1: print a C-level traceback to stderr on
        #   segfault / FPE / abort. Without this, 0xC0000005 dies silently
        #   from the user's perspective.
        # - PYTHONUNBUFFERED=1: every print/log gets flushed immediately so
        #   the per-example .log file captures the LAST lines before a
        #   crash, not a half-empty buffer.
        env.setdefault("PYTHONFAULTHANDLER", "1")
        env.setdefault("PYTHONUNBUFFERED", "1")
        # HF_DEACTIVATE_ASYNC_LOAD: transformers' shard loader spawns a thread
        # pool that copies safetensors -> meta-init params concurrently. On
        # Windows + torch 2.8 + sm_120 this segfaults mid-load (0xC0000005)
        # roughly 20% into the second shard. Forcing the serial loader makes
        # the load slower but stops the crash. Same pattern that bit diffusers
        # before the torch 2.11 -> 2.8 swap.
        env.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
        # Disable hf_transfer's high-throughput downloader — its mmap'd buffers
        # compete with the diffusion checkpoint mmap for Windows virtual address
        # space.
        env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
        # Pin OpenMP/MKL to 1 thread during shard load — the default pool
        # races with safetensors mmap reads on Windows.
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        # Reduce CUDA address-space fragmentation when a large CPU-side mmap
        # is paged in alongside CUDA tensors.
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        # UTF-8 stdio so emojis in worldplay_video_pipeline.py print() calls
        # don't crash on Windows console's default cp1252 codec.
        env.setdefault("PYTHONIOENCODING", "utf-8")

        log_path = out_root / f"{stem}.log"
        rc, tail = _stream_to_log(cmd, env=env, cwd=str(repo_root), log_path=log_path)
        if rc != 0:
            crash_name = _WIN_CRASH_NAMES.get(rc, "")
            crash_suffix = f"  [{crash_name}]" if crash_name else ""
            print(f"[{i}/{len(rows)}] FAIL {stem} (exit {rc}){crash_suffix}", flush=True)
            print(f"    log    : {log_path}", flush=True)
            # Re-print the tail so the user sees the crash context even after
            # screens of warmup output.
            print(f"    --- last {len(tail)} lines of {log_path.name} ---", flush=True)
            for ln in tail:
                print(f"    | {ln}", flush=True)
            print(f"    --- end tail ---", flush=True)
            failed += 1
            # Fail-fast: if the very first example fails — especially with a
            # native crash like 3221225477 (0xC0000005 ACCESS_VIOLATION) — the
            # later examples will almost certainly hit the same wall, just
            # 5+ minutes apart per model-reload. Bail out so the user can fix
            # the underlying issue instead of waiting for 10 identical
            # crashes. Override via FAIL_FAST=0 to power through.
            fail_fast = os.environ.get("FAIL_FAST", "1") != "0"
            if fail_fast:
                print(
                    f"[run_all] STOP — first failure encountered (rc={rc}). "
                    f"Set FAIL_FAST=0 to continue past failures.",
                    flush=True,
                )
                print(
                    f"[run_all] done. {i - failed} ok, {failed} failed/skipped, "
                    f"{len(rows) - i} unattempted.",
                    flush=True,
                )
                return rc
        else:
            print(f"[{i}/{len(rows)}] OK   {stem}", flush=True)

    print(f"[run_all] done. {len(rows) - failed} ok, {failed} failed/skipped.", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
