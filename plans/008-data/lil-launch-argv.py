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

The launcher writes those files under /tmp/lil-csf (a module constant, no variable).
--serving-root DIR puts them on persistent disk instead, by overriding that constant before
the preparation runs; the files depend only on the snapshot, so generating them once per
checkpoint revision is enough. --check then rebuilds into a scratch root and compares with the
copy under --serving-root (every file's bytes, every symlink's target, no extra or missing
entries) and exits 1 on any difference without touching it: a fail-closed ExecStartPre.

Run on vllm-code inside the vllm-lil venv, with the checkpoint in the HF cache and the unit's
environment (PRESET-related variables as the docker profile set them):

    T=$(mktemp -d); ln -s <lil-runtime dir> "$T/runtime"
    PYTHONPATH="$T" <venv>/bin/python lil-launch-argv.py [--serving-root DIR] [--check] \\
        glm53-tp2 CACHE_MODE=vram MODEL=... MAX_NUM_SEQS=4 MAX_MODEL_LEN=1048576 TP=2 \\
        HOST=... PORT=... SERVED_MODEL_NAME=...
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from runtime import launcher as lil


def snapshot(root: Path) -> dict[str, tuple[str, str]]:
    entries = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            path = Path(dirpath) / name
            rel = str(path.relative_to(root))
            if path.is_symlink():
                entries[rel] = ("link", os.readlink(path))
            elif path.is_file():
                entries[rel] = ("file", path.read_bytes().hex())
            else:
                entries[rel] = ("dir", "")
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
    return entries


def prepared_plan(preset: str, cli_env: dict, serving_root: Path):
    lil.CSF_SERVING_ROOT = serving_root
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
    return plan


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serving-root", type=Path, default=Path("/tmp/lil-csf"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("preset")
    parser.add_argument("env", nargs="*", metavar="NAME=VALUE")
    args = parser.parse_args()
    cli_env = dict(pair.split("=", 1) for pair in args.env)

    if args.check:
        with tempfile.TemporaryDirectory() as scratch:
            plan = prepared_plan(args.preset, cli_env, Path(scratch))
            model = Path(plan.values["model"])
            if model.parent != Path(scratch):
                print(f"ok: no CSF serving files for this checkpoint ({model})")
                return 0
            name = model.name
            built = snapshot(Path(scratch) / name)
            kept_dir = args.serving_root / name
            kept = snapshot(kept_dir) if kept_dir.is_dir() else None
        if kept != built:
            print(f"CSF serving files at {kept_dir} are missing or differ "
                  "from what the launcher builds for this checkpoint", file=sys.stderr)
            return 1
        print(f"ok {kept_dir}")
        return 0

    plan = prepared_plan(args.preset, cli_env, args.serving_root)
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
