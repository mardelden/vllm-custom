"""Print the git tree id of a directory, computed without git.

Usage: python3 git_tree_hash.py <dir> [<expected>]
Exits 1 if <expected> is given and does not match.
"""

import hashlib
import os
import stat
import sys


def obj_id(kind: bytes, data: bytes) -> bytes:
    return hashlib.sha1(kind + b" %d\0" % len(data) + data).digest()


def tree_id(path: str) -> bytes:
    entries = []
    for name in os.listdir(path):
        full = os.path.join(path, name)
        st = os.lstat(full)
        if stat.S_ISLNK(st.st_mode):
            mode, oid = b"120000", obj_id(b"blob", os.readlink(full).encode())
        elif stat.S_ISDIR(st.st_mode):
            mode, oid = b"40000", tree_id(full)
        else:
            with open(full, "rb") as f:
                oid = obj_id(b"blob", f.read())
            mode = b"100755" if st.st_mode & stat.S_IXUSR else b"100644"
        key = name.encode() + (b"/" if mode == b"40000" else b"")
        entries.append((key, mode + b" " + name.encode() + b"\0" + oid))
    return obj_id(b"tree", b"".join(e for _, e in sorted(entries)))


if __name__ == "__main__":
    got = tree_id(sys.argv[1]).hex()
    print(got, sys.argv[1])
    if len(sys.argv) > 2 and got != sys.argv[2]:
        print(f"tree mismatch: expected {sys.argv[2]}", file=sys.stderr)
        sys.exit(1)
