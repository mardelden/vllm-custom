"""Compare two wheels file by file (sha256), ignoring dist-info and the version file."""
import hashlib, sys, zipfile
a, b = (zipfile.ZipFile(p) for p in sys.argv[1:3])
def files(z):
    return {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()
            if not n.endswith("/") and ".dist-info/" not in n}
fa, fb = files(a), files(b)
same = [n for n in fa if n in fb and fa[n] == fb[n]]
diff = [n for n in fa if n in fb and fa[n] != fb[n]]
print(f"identical {len(same)}  differing {len(diff)}  only-ours {len(set(fa)-set(fb))}  only-theirs {len(set(fb)-set(fa))}")
for n in diff[:10]: print("  differs:", n)
for n in sorted(set(fa) ^ set(fb))[:10]: print("  one-sided:", n)
