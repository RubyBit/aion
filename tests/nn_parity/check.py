# SPDX-License-Identifier: Apache-2.0
"""Require Python, Zig and Rust `nn` to export the same packages.

Builds the parity models (`models.py`, `models.zig`, the Rust `nn_parity`
example) in each language and compares the files byte for byte: the same
layers must bind the same weights under the same names and emit the same ops in
the same order. Run it with the Python that has `aion` installed, with `zig`
and `cargo` on PATH:

    python tests/nn_parity/check.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def build(out: Path) -> dict[str, list[str]]:
    return {
        "python": [sys.executable, str(HERE / "models.py"), str(out / "python")],
        "zig": ["zig", "build", "nn-parity", "--", str(out / "zig")],
        "rust": ["cargo", "run", "--quiet", "-p", "aion-engine", "--example", "nn_parity", "--", str(out / "rust")],
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="aion-nn-parity-") as tmp:
        out = Path(tmp)
        for lang, cmd in build(out).items():
            print(f"building the {lang} models", flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
        names = {lang: sorted(p.name for p in (out / lang).glob("*.aion")) for lang in ("python", "zig", "rust")}
        if len({tuple(n) for n in names.values()}) != 1:
            print(f"the languages exported different models: {names}")
            return 1
        failed = []
        for name in names["python"]:
            reference = (out / "python" / name).read_bytes()
            for lang in ("zig", "rust"):
                if (out / lang / name).read_bytes() != reference:
                    failed.append(f"{lang} {name}")
        if failed:
            print("not identical to Python's: " + ", ".join(failed))
            return 1
        print(f"{len(names['python'])} models identical in Python, Zig and Rust: {', '.join(names['python'])}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
