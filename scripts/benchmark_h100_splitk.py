"""Run a sequential split-K sweep on a reserved H100 and save the raw logs."""

import argparse
import csv
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import tempfile
from pathlib import Path

TARGETS = {"portable": "train_lewm_native_fp16", "hopper": "train_lewm_hopper"}
CUBLAS = "train_lewm_fp16"
ROOT = Path(__file__).resolve().parents[1]
CONFIG_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "LEWM_NO_GRAPH",
    "LEWM_NO_FLASH",
    "LEWM_PROFILE",
    "LEWM_STREAM",
)


def parts_list(spec):
    values = spec.split(",")
    if not values or values[0] != "auto" or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Start with auto and list each candidate once")
    if any(not x.isascii() or not x.isdecimal() or not 1 <= int(x) <= 64 for x in values[1:]):
        raise argparse.ArgumentTypeError("Split counts must be between 1 and 64")
    if any(str(int(x)) != x for x in values[1:]):
        raise argparse.ArgumentTypeError("Use canonical decimal split counts")
    return values


def args_for(binary, data, batch, steps, warmup):
    return [
        str(ROOT / binary),
        "--data",
        str(data),
        "--model",
        "lewm",
        "--batch",
        str(batch),
        "--steps",
        str(steps),
        "--warmup",
        str(warmup),
        "--seed",
        "3072",
        "--val",
        "0",
        "--log",
        str(steps),
    ]


def run(command, log):
    print(shlex.join(command), flush=True)
    with log.open("x") as output:
        result = subprocess.run(
            command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=False
        )
    if result.returncode:
        raise SystemExit(f"Exit {result.returncode}. See {log}")
    return log.read_text()


def dispatch_range(text):
    match = re.search(r"^split_k_dispatches=(\d+) split_k_min=(\d+) split_k_max=(\d+)$", text, re.M)
    if match is None or int(match[1]) == 0:
        raise SystemExit("No eligible split-K dispatches. Check the branch, binary and batch size.")
    return int(match[2]), int(match[3])


def check_gradients(args, out, binary):
    import numpy as np

    def trace_parts(part):
        trace = out / f"trace-{part}.bin"
        command = args_for(binary, args.data, args.check_batch, 1, 0)
        text = run(command + ["--split-k", part, "--trace", str(trace)], out / f"check-{part}.log")
        dispatch_range(text)
        count = int(re.search(r"\bparameters=(\d+)", text)[1])
        size = count * 4
        if trace.stat().st_size < size:
            raise SystemExit(f"Short gradient trace {trace}")
        gradient = np.memmap(trace, dtype="<f4", mode="r", offset=trace.stat().st_size - size)
        gradient = np.array(gradient, dtype=np.float64)
        trace.unlink()
        if not np.isfinite(gradient).all():
            raise SystemExit(f"Non-finite gradients in split-K={part}")
        return gradient

    reference = trace_parts("auto")
    norm = np.linalg.norm(reference)
    if not norm:
        raise SystemExit("Reference gradient has zero norm")
    with (out / "gradient-check.csv").open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split_k", "relative_l2"))
        for part in args.parts[1:]:
            error = float(np.linalg.norm(trace_parts(part) - reference) / norm)
            writer.writerow((part, error))
            print(f"split-K={part} relative gradient L2={error:.6g}", flush=True)
            if not math.isfinite(error) or error > args.max_gradient_error:
                raise SystemExit(f"Gradient check failed for split-K={part}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=TARGETS, required=True)
    parser.add_argument("--data", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--parts", type=parts_list, default="auto,1,2,4,8,16")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-gradients", action="store_true", help="requires NumPy")
    parser.add_argument("--check-batch", type=int, default=7)
    parser.add_argument("--max-gradient-error", type=float, default=0.003)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        args.repeat < 1
        or args.batch < 1
        or args.check_batch < 1
        or not 0 <= args.warmup < args.steps
    ):
        parser.error("Require positive batch and repeats and 0 <= warmup < steps")
    if not math.isfinite(args.max_gradient_error) or args.max_gradient_error <= 0:
        parser.error("--max-gradient-error must be finite and positive")
    binary = TARGETS[args.mode]
    cases = {
        part: [*args_for(binary, args.data, args.batch, args.steps, args.warmup), "--split-k", part]
        for part in args.parts
    }
    cases["cublas"] = args_for(CUBLAS, args.data, args.batch, args.steps, args.warmup)
    if args.dry_run:
        print(*(shlex.join(command) for command in cases.values()), sep="\n")
        return
    if not args.data.is_file():
        parser.error(f"Input file does not exist: {args.data}")
    for exe in (binary, CUBLAS):
        if not os.access(ROOT / exe, os.X_OK):
            parser.error(f"Build {exe} before benchmarking")
    if args.out is None:
        (ROOT / "dist").mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f"h100-{args.mode}-", dir=ROOT / "dist"))
    else:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
    print(f"Logs: {out}", flush=True)
    metadata = {
        "mode": args.mode,
        "data": str(args.data),
        "input_bytes": args.data.stat().st_size,
        "environment": {key: os.getenv(key) for key in CONFIG_ENV},
    }
    metadata["commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    metadata["gpu"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total", "--format=csv"],
        text=True,
    ).strip()
    metadata["commands"] = cases
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.check_gradients:
        check_gradients(args, out, binary)
    samples = {key: [] for key in cases}
    order = list(cases)
    with (out / "runs.csv").open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "repeat", "ms_per_step", "split_k_min", "split_k_max"))
        for repeat in range(args.repeat):
            offset = repeat % len(order)
            for key in order[offset:] + order[:offset]:
                log = out / f"run-{repeat + 1}-{key}.log"
                text = run(cases[key], log)
                match = re.search(r"^timed_steps=(\d+) seconds=\S+ ms/step=(\S+)", text, re.M)
                if match is None or int(match[1]) != args.steps - args.warmup:
                    raise SystemExit(f"Unexpected timing output in {log}")
                ms = float(match[2])
                if not math.isfinite(ms) or ms <= 0:
                    raise SystemExit(f"Invalid timing in {log}")
                selected = ("", "") if key == "cublas" else dispatch_range(text)
                samples[key].append(ms)
                writer.writerow((key, repeat + 1, ms, *selected))
                stream.flush()
    with (out / "medians.csv").open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "median_ms_per_step", "min_ms_per_step", "max_ms_per_step"))
        for key in sorted(samples, key=lambda key: statistics.median(samples[key])):
            batch = samples[key]
            writer.writerow((key, statistics.median(batch), min(batch), max(batch)))
            print(f"{key:>6}: {statistics.median(batch):.3f} ms/step {batch}")


if __name__ == "__main__":
    main()
