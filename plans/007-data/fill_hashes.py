"""Rewrite a hashed lock so every pin carries ALL of PyPI's file hashes for its version.

Usage: python -I fill_hashes.py <in.lock> <out.txt> [skip-name ...]
"""
import json, re, sys, urllib.request
src, dst, *skip = sys.argv[1:]
skip = {s.lower() for s in skip}
blocks, cur = [], None
for line in open(src):
    m = re.match(r"^([A-Za-z0-9_.-]+)(\[[^\]]*\])?==(\S+)", line)
    if m:
        cur = [m.group(1), m.group(2) or "", m.group(3), set()]
        blocks.append(cur)
    elif cur:
        cur[3].update(re.findall(r"--hash=sha256:([0-9a-f]{64})", line))
added, out = {}, []
for name, extras, ver, hashes in blocks:
    if name.lower() in skip:
        continue
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{ver}/json", timeout=60) as r:
        files = json.load(r)["urls"]
    pypi = {f["digests"]["sha256"] for f in files}
    extra = pypi - hashes
    if extra:
        added[f"{name}=={ver}"] = len(extra)
    allh = sorted(hashes | pypi)
    out.append(f"{name}{extras}=={ver} \\\n" + " \\\n".join(f"    --hash=sha256:{h}" for h in allh))
open(dst, "w").write("\n".join(out) + "\n")
print(f"pins written: {len(out)}; pins that needed PyPI hashes added: {len(added)}")
for k, v in added.items(): print(f"  {k}: +{v}")
