"""Export every blob of a git repo's HEAD to a folder, sanitising file names that
Windows cannot store (e.g. '?', ':'). Writes a mapping CSV original->sanitised.
Usage: python extract_repo.py <repo_dir> <out_dir>
"""
import csv
import os
import re
import subprocess
import sys

repo, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
tree = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "-z", "HEAD"],
                      capture_output=True, check=True).stdout.decode("utf-8").split("\0")
entries = []
for line in tree:
    if not line:
        continue
    meta, path = line.split("\t", 1)
    _, typ, sha = meta.split()
    if typ == "blob":
        entries.append((sha, path))

bad = re.compile(r'[<>:"|?*\\]')
proc = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
rows = []
for sha, path in entries:
    proc.stdin.write((sha + "\n").encode())
    proc.stdin.flush()
    header = proc.stdout.readline().decode().split()
    size = int(header[2])
    data = proc.stdout.read(size)
    proc.stdout.read(1)  # trailing newline
    parts = [bad.sub("_", p).rstrip(" .") for p in path.split("/")]
    safe = "/".join(parts)
    dst = os.path.join(out, *parts)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(data)
    rows.append((path, safe, sha, size))
proc.stdin.close()
proc.wait()
with open(os.path.join(out, "_file_map.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["original_path", "saved_path", "blob_sha", "bytes"])
    w.writerows(rows)
print(f"exported {len(rows)} files, renamed {sum(r[0] != r[1] for r in rows)}")
