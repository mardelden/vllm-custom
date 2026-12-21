"""Check an Arcwright-built vllm wheel against its two sources of truth.

Python files must equal the code commit's vllm/ tree (compared as git blob ids),
and every non-Python file must equal the base release wheel byte for byte.

Usage: python -I verify_wheel.py <built.whl> <base.whl> <repo> <code_commit>
"""

import hashlib
import subprocess
import sys
import zipfile


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main() -> int:
    built_path, base_path, repo, commit = sys.argv[1:5]
    tree = {}
    out = subprocess.run(
        ["git", "-C", repo, "ls-tree", "-r", commit, "vllm"],
        check=True, capture_output=True, text=True,
    ).stdout
    for line in out.splitlines():
        meta, path = line.split("\t", 1)
        _mode, kind, oid = meta.split()
        if kind == "blob":
            tree[path] = oid

    built = zipfile.ZipFile(built_path)
    base = zipfile.ZipFile(base_path)
    base_names = set(base.namelist())

    py_ok = py_bad = bin_ok = 0
    bin_bad, py_missing, extra = [], [], []
    seen_tree = set()
    for name in built.namelist():
        if not name.startswith("vllm/") or name.endswith("/"):
            continue
        data = built.read(name)
        if name in tree:
            seen_tree.add(name)
            if blob_id(data) == tree[name]:
                py_ok += 1
            else:
                py_bad += 1
                print("DIFFERS FROM TREE:", name)
        elif name in base_names:
            if hashlib.sha256(data).digest() == hashlib.sha256(base.read(name)).digest():
                bin_ok += 1
            else:
                bin_bad.append(name)
        else:
            extra.append(name)

    for path in sorted(set(tree) - seen_tree):
        if path.endswith(".py"):
            py_missing.append(path)

    base_bins = {
        n for n in base_names
        if n.startswith("vllm/") and not n.endswith((".py", "/")) and n not in tree
    }
    built_names = set(built.namelist())
    bins_missing = sorted(b for b in base_bins if b not in built_names)

    print(f"tree files identical:        {py_ok}")
    print(f"tree files differing:        {py_bad}")
    print(f"tree .py files missing:      {len(py_missing)}")
    for p in py_missing[:10]:
        print("   ", p)
    print(f"base-wheel files identical:  {bin_ok}")
    print(f"base-wheel files differing:  {len(bin_bad)}")
    for p in bin_bad[:10]:
        print("   ", p)
    print(f"base-only files not carried: {len(bins_missing)}")
    for p in bins_missing[:15]:
        print("   ", p)
    print(f"in neither source:           {len(extra)}")
    for p in extra[:15]:
        print("   ", p)

    def requires(z):
        meta = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        lines = z.read(meta).decode().splitlines()
        version = next(l for l in lines if l.startswith("Version:"))
        return version, {l for l in lines if l.startswith("Requires-Dist:")}

    bv, br = requires(built)
    sv, sr = requires(base)
    print(f"built {bv} | base {sv}")
    print("Requires-Dist only in built:", sorted(br - sr))
    print("Requires-Dist only in base: ", sorted(sr - br))
    return 0 if not (py_bad or py_missing or bin_bad) else 1


if __name__ == "__main__":
    sys.exit(main())
