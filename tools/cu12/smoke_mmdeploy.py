#!/usr/bin/env python3
"""mmdeploy cu12 smoke: import + version only.

mmdeploy is intentionally deferred for full CUDA 12 conversion (see
worker_mmdeploy_mmdeploy_cuda12_20260527.md). This smoke only confirms the
package imports under torch+cu121. ``cuda_op_device`` is reported as 'cuda'
ONLY if torch has CUDA available AND mmdeploy imports cleanly; otherwise we
record the partial state and exit non-zero.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _smoke_common import run_smoke, standard_argv  # noqa: E402


def runner() -> dict[str, Any]:
    import torch
    import mmdeploy

    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    # No CUDA op invoked (defer). Use a trivial CUDA tensor allocation as a
    # proxy that the runtime is reachable. mmdeploy itself is import-only.
    t = torch.zeros(1, device="cuda")
    return {
        "op": "import mmdeploy + trivial CUDA tensor (defer policy)",
        "cuda_op_device": t.device.type,
        "mmdeploy_version": mmdeploy.__version__,
        "defer": True,
    }


def main() -> int:
    args = standard_argv("mmdeploy cu12 GPU smoke (import+version, defer)")
    return run_smoke(module_name="mmdeploy", runner=runner, output_json=args.output_json)


if __name__ == "__main__":
    sys.exit(main())
