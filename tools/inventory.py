"""Scan generated MAGMA source manifests. Run from the t4a-magma root."""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

if len(sys.argv) != 3:
    sys.exit("usage: python3 tools/inventory.py /path/to/generated/magma /path/to/hip.log")

root = Path(sys.argv[1])
hip_log = Path(sys.argv[2]).read_text(errors="replace")
warned = set(re.findall(r"warning: (\S+?):", hip_log))
manifest = (root / "CMake.src.cuda").read_text()
calls = defaultdict(set)
device = []
thread_sites = []
thread_markers = {
    "openmp": r"^\s*#\s*pragma\s+omp\b",
    "spawn": r"\b(?:pthread_create|std::thread)\b",
    "settings": r"\b\w*set_\w*threads?\s*\(",
}
# Preserve line boundaries so // comments cannot swallow the next statement.
literal = re.compile(r'''//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''', re.S | re.X)
cpu = re.compile(r'\b(blasf77|lapackf77|magma_cblas)_(\w+)\s*\(')


def precision_branch(code):
    """Discard opposite-precision branches, retaining unknown platform branches."""
    complex_type = bool(re.search(r"^\s*#define\s+COMPLEX\b", code, re.M))
    real_type = bool(re.search(r"^\s*#define\s+REAL\b", code, re.M))
    known = {"0": False, "1": True}
    if complex_type != real_type:
        known.update(COMPLEX=complex_type, REAL=real_type)
    stack = []
    for line in code.splitlines():
        directive = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        if directive:
            op, arg = directive.groups()
            if op.startswith("if"):
                key = arg.strip()
                flag = known.get(key) if op != "if" or key in ("0", "1") else None
                stack.append(not flag if op == "ifndef" and flag is not None else flag)
            elif op == "endif":
                stack.pop()
            elif op == "elif":
                stack[-1] = None
            elif stack[-1] is not None:
                stack[-1] = not stack[-1]
        if False not in stack:
            yield line


for lib in ("libmagma", "libsparse"):
    files = set(re.search(r"set\(\s*" + lib + r"_all\s+(.*?)\)", manifest, re.S)[1].split())
    # Kernels are also defined in templated headers outside the build manifest.
    for folder in {Path(f).parent for f in files if f.endswith(".cu")}:
        files.update(str(f.relative_to(root)) for f in (root / folder).rglob("*.cuh"))
        files.update(str(f.relative_to(root)) for f in (root / folder).rglob("*.h")
                         if re.search(r"\b__(?:device|global)__\b", literal.sub(" ", f.read_text(errors="replace"))))
    for file in sorted(files):
        source = (root / file).read_text(errors="replace")
        if file.endswith(".F90"):
            continue  # Fortran interface modules
        code = literal.sub(" ", source)
        hits = [name for name, pattern in thread_markers.items() if re.search(pattern, code, re.M)]
        if hits:
            thread_sites.append([file, " ".join(hits)])
        if not file.startswith("src/cblas_") and cpu.search(code):
            code_cpu = "\n".join(precision_branch(code))
            for prefix, name in cpu.findall(code_cpu):
                calls[prefix, name].add(file)
        if file.endswith((".cu", ".cuh", ".h")):
            flags = [r'\b__global__\b', r'\b__device__\b', r'\bmagma_queue_t\b|\bqueue\s*->',
                     r'<<<|\b(?:magma|magmablas)_\w+\s*\(', r'\b(?:cublas|cusparse|cuda)[A-Z]\w*\s*\(']
            hip = file.replace("magmablas/", "magmablas_hip/").replace("sparse/", "sparse_hip/")
            hip = hip.replace(".cuh", ".hip.hpp").replace(".cu", ".hip.cpp")
            if not (root / hip).stat().st_size:
                sys.exit(f"empty output: {hip}")
            device.append([file, *(int(bool(re.search(p, code))) for p in flags), int(file in warned)])


def save(name, header, rows):
    with open("docs/" + name + ".csv", "w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)

save("cpu-calls", ["interface", "symbol", "sources"],
     ((p, n, " ".join(sorted(fs))) for (p, n), fs in sorted(calls.items())))
save("gpu-sources", ["source", "global", "device", "queue", "launch_or_magma_call", "cuda_api", "hip_warning"], device)
save("cpu-threading", ["source", "markers"], thread_sites)
