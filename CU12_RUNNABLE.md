# Running this mmdeploy fork on cu12 (torch 2.1.0 + cu121) — DEFER policy

Part of the OpenMMLab cu12 migration. mmdeploy's full CUDA 12 enablement (ONNXRuntime
custom ops, TensorRT plugins) is **intentionally deferred**: ORT 1.17+ removed
`Ort::CustomOpApi` and TRT 10 changed the plugin API. This env makes the **Python**
package import-runnable under torch 2.1.0+cu121; it does **not** build the C++ backends.

Validated stack: **Python 3.10 / torch 2.1.0+cu121 / mmcv 2.2.0 / mmengine 0.10.7 /
mmdeploy 1.3.1**.

## Quick start (uv)

```bash
just sync          # uv sync (cu12 deps) + this source on path (.pth); no backend build
just smoke         # import mmdeploy + trivial CUDA tensor -> cuda_op_device: cuda, defer: true
just env-doctor    # GPU + versions
```

For actual cu12 deployment (ORT/TRT custom ops) see the Required Change Candidates in
the `mmopenlab_cu12_sandbox` reports (ort_utils.h ORT-API migration, cuda.cmake sm_89/90,
TRT 10 plugin rewrite) — out of scope here.
