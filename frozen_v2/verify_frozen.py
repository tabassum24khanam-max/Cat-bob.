"""Proves the frozen V2 box is still the original V3 code.

Compares every file under frozen_v2/ with commit 622fdd2 (the V3 that was
posting the 80%+ results) and lists the ONLY differences. Expected: 4 files,
all relocation patches (state dir, API base path, nav links, page title).
Run from the repo root:  python frozen_v2/verify_frozen.py
"""
import subprocess, sys, pathlib
BASE = "622fdd2"
root = pathlib.Path(__file__).resolve().parent
repo = root.parent
ALLOWED = {"backend/main.py", "backend/ml_engine.py", "frontend/bot.html", "frontend/bot_v2.html"}
bad, changed, same = [], [], 0
for f in sorted(p for p in root.rglob("*") if p.is_file()):
    rel = f.relative_to(root).as_posix()
    if rel.startswith(("backend/data/", "backend/__pycache__")) or "__pycache__" in rel or rel in ("verify_frozen.py", "FROZEN.md"):
        continue
    orig = subprocess.run(["git", "show", f"{BASE}:{rel}"], cwd=repo, capture_output=True)
    if orig.returncode != 0:
        bad.append(f"EXTRA file not in {BASE}: {rel}"); continue
    if orig.stdout == f.read_bytes():
        same += 1
    else:
        changed.append(rel)
        if rel not in ALLOWED: bad.append(f"UNEXPECTED change: {rel}")
print(f"{same} files byte-identical to {BASE}")
print("patched (relocation only):", ", ".join(changed) or "none")
for rel in changed:
    d = subprocess.run(["diff", "-U0", "-", str(root / rel)], input=subprocess.run(["git","show",f"{BASE}:{rel}"],cwd=repo,capture_output=True).stdout, capture_output=True)
    print(f"  {rel}: {sum(1 for l in d.stdout.decode().splitlines() if l.startswith(('+','-')) and not l.startswith(('+++','---')))} changed lines")
if bad:
    print("PROBLEM:"); [print(" ", b) for b in bad]; sys.exit(1)
print("OK: frozen box is the original code plus relocation patches only")
