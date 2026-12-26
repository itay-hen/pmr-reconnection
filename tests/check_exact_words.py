"""Compare the production sampler against its unmodified Git base."""
import os
from pathlib import Path
import re
import subprocess as sp
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = "b6c8b99e4c37f0dc12df6b31a4acd580e61495df"
CXX = os.environ.get("CXX", "c++")


def evaluate(folder, stock):
    folder.mkdir()
    source = ROOT / "direct/words"
    for path in source.iterdir():
        if path.suffix in (".cpp", ".h", ".hpp"):
            data = (sp.check_output(["git", "show", BASE + ":" + path.relative_to(ROOT).as_posix()],
                                    cwd=ROOT) if stock else path.read_bytes())
            (folder / path.name).write_bytes(data)
    sp.run(["python3", source / "examples.py", "models"], cwd=folder, check=True)
    sp.run([CXX, "-O3", "-std=c++20", "direct.cpp", "-o", "sampler"],
           cwd=folder, check=True)
    out = sp.check_output(["./sampler", "models/flux.txt", "500", "20",
                           "1000", "351"], cwd=folder)
    if not out:
        raise RuntimeError("missing sampler output")
    return out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        old = evaluate(Path(tmp) / "base", True)
        new = evaluate(Path(tmp) / "candidate", False)
        if old != new:
            raise RuntimeError("non-timing output differs from " + BASE)
        print("PASS", len(old), "matching bytes")
