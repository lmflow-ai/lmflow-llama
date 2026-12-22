#!/usr/bin/env python3
"""End-to-end CLI contract probing + streaming YAML pipeline test for lmflow-llama."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile


def run(cmd: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if res.returncode != 0:
        print(f"COMMAND FAILED ({res.returncode}): {' '.join(cmd)}", file=sys.stderr)
        print("STDOUT:", res.stdout, file=sys.stderr)
        print("STDERR:", res.stderr, file=sys.stderr)
        raise SystemExit(res.returncode)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--plugin-dir", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    env = os.environ.copy()
    env["LMFLOW_KERNEL_PATH"] = args.plugin_dir

    # 1) Verify dynamic plugin loads cleanly & exports all 4 kernel contracts.
    kr = run([args.cli, "kernels", "--json", "--contracts"], env)
    data = json.loads(kr.stdout)
    by_name = {k["name"]: k for k in data.get("kernels", [])}
    for expected in ("LlamaGenerate", "PromptTemplate", "PromptSource", "TextStreamSink"):
        assert expected in by_name, f"missing kernel {expected}; found {sorted(by_name)}"

    lg = by_name["LlamaGenerate"]["contract"]
    assert len(lg["inputs"]) == 2, f"expected 2 inputs on LlamaGenerate, got {lg}"
    assert lg["inputs"][1].get("optional") is True, f"input[1] must be optional: {lg}"
    assert len(lg["outputs"]) == 1, f"expected 1 output on LlamaGenerate, got {lg}"

    # 2) Run a full streaming YAML pipeline through lmflow CLI (--json --trace --diag-dot).
    with tempfile.TemporaryDirectory(prefix="lmflow-llama-cli-") as td:
        tmp = pathlib.Path(td)
        out_jsonl = tmp / "tokens.jsonl"
        trace_path = tmp / "trace.json"
        dot_path = tmp / "diag.dot"
        yaml_path = tmp / "streaming_test.yaml"

        model_posix = pathlib.Path(args.model).as_posix()
        jsonl_posix = out_jsonl.as_posix()
        yaml_path.write_text(
            f"""nodes:
  - name: prompts
    kernel: PromptSource
    output_ports: [prompt]
    options:
      prompts:
        - "hello world"
        - "lmflow edge stream"
      start_ts: 100
      step_ts: 1000
  - name: format
    kernel: PromptTemplate
    input_ports: [prompt]
    output_ports: [formatted]
    options:
      template: "User: {{0}}\\nAssistant:"
  - name: llm
    kernel: LlamaGenerate
    input_ports: [formatted]
    output_ports: [tokens]
    options:
      model_path: "{model_posix}"
      stream_mode: token
      max_tokens: 5
      n_ctx: 128
      n_batch: 64
      n_threads: 2
      n_gpu_layers: 0
      temperature: 0.0
  - name: sink
    kernel: TextStreamSink
    input_ports: [tokens]
    options:
      path: "{jsonl_posix}"
      format: jsonl
""",
            encoding="utf-8",
        )

        run([args.cli, "check-config", str(yaml_path)], env)
        rr = run(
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
            env,
        )
        summary = json.loads(rr.stdout)
        assert summary.get("ok") is True, f"run not ok: {summary}"

        lines = [
            json.loads(line)
            for line in out_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(lines) >= 2, f"expected streamed token lines, got {lines}"
        prev_ts = -1
        finals = 0
        for row in lines:
            assert row["ts"] > prev_ts, f"non-monotonic ts: {lines}"
            prev_ts = row["ts"]
            if row["is_final"]:
                finals += 1
        assert finals == 2, f"expected 2 completed responses, got {finals}: {lines}"
        assert trace_path.exists() and trace_path.stat().st_size > 10
        assert dot_path.exists() and "digraph" in dot_path.read_text(encoding="utf-8")

    print("CLI contract probing + streaming YAML pipeline test PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
