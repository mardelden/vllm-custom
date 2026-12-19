"""Print the GLM-5.3 launcher's real launch command, after its launch-time preparation.

`python -m runtime.launcher --print-config` resolves the preset as written. The launcher's
execute() then runs three steps before it execs vLLM, and each rewrites the command:

- prepare_csf_checkpoint: for a vLLM that reads NVFP4-CSF through ModelOpt recipes (this
  build), it writes serving files under /tmp/lil-csf/ and changes --model to that
  directory, --quantization nvfp4_csf -> modelopt_mixed, --load-format nvfp4_csf ->
  instanttensor, and drops --revision;
- resolve_draft_subfolder / resolve_draft_moe_backend: resolve the MTP drafter shipped
  inside the checkpoint to a local path and pick its MoE backend.

This script runs the same resolve() and those three steps, then prints argv and environment
instead of exec'ing. It skips only the image contract and the image's bootstrap binary.
Side effect, the same as the launcher's: it (re)creates the serving directory, whose name is
fixed by the snapshot path, so a frozen --model stays valid as long as this runs before
each start (ExecStartPre).

Run on vllm-code inside the vllm-lil venv, with the checkpoint in the HF cache and the unit's
environment (PRESET-related variables as the docker profile set them):

    T=$(mktemp -d); ln -s <lil-runtime dir> "$T/runtime"
    PYTHONPATH="$T" <venv>/bin/python lil-launch-argv.py glm53-tp2 \\
        CACHE_MODE=vram MODEL=... MAX_NUM_SEQS=4 MAX_MODEL_LEN=1048576 TP=2 \\
        HOST=... PORT=... SERVED_MODEL_NAME=...
"""

import json
import sys

from runtime import launcher as lil


def main() -> int:
    preset, *pairs = sys.argv[1:]
    cli_env = dict(pair.split("=", 1) for pair in pairs)
    deployment = lil.deployment_preset(preset)
    contract = json.loads((lil.ROOT / "image-contract.json").read_text())
    plan = lil.resolve(
        deployment["profile"],
        deployment.get("hardware", "native"),
        argv=[],
        cli_env=cli_env,
        runtime_identity=contract["runtime_lock_sha256"],
        preset=preset,
        vllm_environment=lil.installed_vllm_environment(),
        csf_formats=lil.installed_csf_formats(),
        csf_families=lil.installed_csf_families(),
    )
    lil.prepare_csf_checkpoint(plan)
    lil.resolve_draft_subfolder(plan)
    lil.resolve_draft_moe_backend(plan)
    print(json.dumps(
        {
            "argv": plan.argv,
            "environment": plan.environment,
            "origins": {k: v for k, v in plan.origins.items() if v.startswith("resolved:")},
            "warnings": plan.warnings,
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
