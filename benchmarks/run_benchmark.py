#!/usr/bin/env python3
"""Reproducible CLI + --trace + --diag-dot streaming benchmark for lmflow-llama."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import tempfile
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--plugin-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--out-dir", default="", help="Optional output directory to preserve trace/diag/jsonl")
    args = ap.parse_args()

    env = os.environ.copy()
    env["LMFLOW_KERNEL_PATH"] = args.plugin_dir

    ctx = tempfile.TemporaryDirectory(prefix="lmflow-llama-bench-") if not args.out_dir else None
    try:
        if args.out_dir:
            tmp = pathlib.Path(args.out_dir)
            tmp.mkdir(parents=True, exist_ok=True)
        else:
            tmp = pathlib.Path(ctx.name)
        yaml_path = tmp / "bench.yaml"
        out_jsonl = tmp / "out.jsonl"
        trace_path = tmp / "trace.json"
        dot_path = tmp / "diag.dot"

        prompts = [f"hello lmflow edge prompt {i}" for i in range(args.prompts)]
        prompts_yaml = "\n".join(f'        - "{p}"' for p in prompts)
        yaml_path.write_text(
            f"""nodes:
  - name: src
    kernel: PromptSource
    output_ports: [prompt]
    options:
      prompts:
{prompts_yaml}
  - name: llm
    kernel: LlamaGenerate
    input_ports: [prompt]
    output_ports: [tokens]
    options:
      model_path: "{pathlib.Path(args.model).as_posix()}"
      stream_mode: token
      max_tokens: {args.max_tokens}
      n_ctx: 128
      n_batch: 64
      n_threads: 4
      n_gpu_layers: 0
      temperature: 0.0
  - name: sink
    kernel: TextStreamSink
    input_ports: [tokens]
    options:
      path: "{out_jsonl.as_posix()}"
      format: jsonl
""",
            encoding="utf-8",
        )

        t0 = time.perf_counter()
        res = subprocess.run(
            [
                args.cli,
                "run",
                "--json",
                "--trace",
                str(trace_path),
                "--diag-dot",
                str(dot_path),
                str(yaml_path),
            ],
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rows = [
            json.loads(line)
            for line in out_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tok_s = len(rows) / max(elapsed_ms / 1000.0, 1e-6)
        summary = json.loads(res.stdout)
        print(
            json.dumps(
                {
                    "ok": summary.get("ok", False),
                    "prompts": args.prompts,
                    "emitted_packets": len(rows),
                    "wall_ms": round(elapsed_ms, 2),
                    "packets_per_sec": round(tok_s, 1),
                    "trace_bytes": trace_path.stat().st_size,
                    "diag_dot_bytes": dot_path.stat().st_size,
                },
                indent=2,
            )
        )
    finally:
        if ctx is not None:
            ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
