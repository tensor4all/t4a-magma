#!/usr/bin/env python3
"""Cross-check separate MAGMA and Rust GPU runners, using only Python's stdlib."""
import argparse
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

Z = struct.Struct("<dd")
TOL = 2e-12
GUARD = complex(-1234567, 8765432)


def adjoint(a):
    return [[z.conjugate() for z in col] for col in zip(*a)]


def product(a, b):
    cols = list(zip(*b))
    return [[sum(x*y for x, y in zip(row, col)) for col in cols] for row in a]


def triangular_factor(v):
    """Compact WY for reflectors with eigenvalue i on the generating vector."""
    vectors = list(zip(*v))
    k = len(vectors)
    t = [[0j] * k for _ in range(k)]
    for j, x in enumerate(vectors):
        tau = (1-1j) / sum(abs(z)**2 for z in x)
        t[j][j] = tau
        cross = [sum(a.conjugate()*b for a, b in zip(y, x)) for y in vectors[:j]]
        for i in range(j):
            t[i][j] = -tau * sum(t[i][p]*cross[p] for p in range(j))
    return t


def make_case(side, op, m, n, k, batch, pad, offset):
    d = m if side == "L" else n
    shapes = {"V": (d, k), "T": (k, k), "C": (m, n),
              "W": (k, n) if side == "L" else (m, k),
              "W2": (m, k) if m <= n else (k, n)}
    rng = random.Random(4321)
    empty = min(m, n, k, batch) == 0
    data = bytearray()
    writable = {}
    expected = {}
    layout = {}
    for role, (rows, cols) in shapes.items():
        ld = rows + pad
        stride = offset + ld*cols + 8
        layout[role] = (len(data) // Z.size + offset, stride, ld)
        data.extend(Z.pack(GUARD.real, GUARD.imag) * (stride*batch))

    def sample():
        return complex(rng.uniform(-1, 1), rng.uniform(-1, 1))

    for b in range(batch):
        v = [[sample() if i > j else complex(i == j) for j in range(k)] for i in range(d)]
        t = [[sample() if i <= j else 0j for j in range(k)] for i in range(k)]
        c = [[sample() for j in range(n)] for i in range(m)]
        if not empty and b == 0:
            t = triangular_factor(v)
        if b == 1:
            for row in c:
                for j in range(n):
                    row[j] *= 10.0 ** (-12*j / max(n-1, 1))
        if not empty:
            # Form H explicitly, independent of all four scratch schedules.
            h = product(product(v, t), adjoint(v))
            h = [[(i == j) - z for j, z in enumerate(row)] for i, row in enumerate(h)]
            if op == "H":
                h = adjoint(h)
            out = product(h, c) if side == "L" else product(c, h)
            if b == 0:
                def norm2(a):
                    return sum(abs(x)**2 for row in a for x in row)
                if not math.isclose(norm2(out), norm2(c), rel_tol=TOL):
                    raise ValueError("invalid unitary fixture")
        matrices = {"V": v, "T": t, "C": c}
        for role, (rows, cols) in shapes.items():
            base, stride, ld = layout[role]
            for j in range(cols):
                for i in range(rows):
                    pos = (base + b*stride + i + ld*j)*Z.size
                    z = matrices[role][i][j] if role in matrices else complex(31, -17)
                    Z.pack_into(data, pos, z.real, z.imag)
                    if not empty and role in ("W", "W2", "C"):
                        writable[pos] = role
                        if role == "C":
                            expected[pos] = out[i][j]
    return data, writable, expected


def check(data, writable, expected, outputs):
    errors = dict(magma=0., rust=0., C=0., W=0., W2=0.)
    if any(len(buf) != len(data) for buf in outputs):
        raise ValueError("wrong output size")
    for pos in range(0, len(data), Z.size):
        if pos not in writable:
            if any(buf[pos:pos+Z.size] != data[pos:pos+Z.size] for buf in outputs):
                raise ValueError(f"changed input or guard at byte {pos}")
            continue
        a, b = [complex(*Z.unpack_from(buf, pos)) for buf in outputs]
        pairs = [(writable[pos], a, b)]
        if pos in expected:
            pairs.extend([("magma", a, expected[pos]), ("rust", b, expected[pos])])
        for name, x, y in pairs:
            err = abs(x-y) / max(1., abs(y))
            if not math.isfinite(err) or err > TOL:
                raise ValueError(f"{name} byte {pos}: {x} vs {y}, error {err}")
            errors[name] = max(errors[name], err)
    return errors


def compare(reference, adapter, folder):
    source = folder / "input"
    dest = folder / "output"
    maxima = {}
    shapes = [(3, 5, 2, 3, 2, 5), (7, 4, 3, 2, 3, 1),
              (4, 4, 4, 1, 0, 0), (33, 35, 8, 3, 5, 7), (1, 1, 1, 1, 0, 0)]
    cases = [(s, op, *shape) for s in "LR" for op in "NH" for shape in shapes]
    cases.extend([("L", "H", *shape, 1, 2) for shape in
                  [(0, 3, 0, 2), (4, 0, 2, 2), (3, 4, 0, 2), (3, 4, 2, 0)]])
    env = os.environ.copy()
    env.pop("T4A_FAIL_AT", None)
    for case in cases:
        data, writable, expected = make_case(*case)
        args = [*map(str, case), source, dest]
        outputs = []
        for runner in (reference, adapter):
            source.write_bytes(data)
            dest.unlink(missing_ok=True)
            subprocess.run([runner, *args], check=True, timeout=120, env=env)
            outputs.append(dest.read_bytes())
        try:
            errors = check(data, writable, expected, outputs)
        except ValueError as exc:
            raise ValueError(f"{case}: {exc}") from exc
        for key, value in errors.items():
            maxima[key] = max(maxima.get(key, 0.), value)
        print("PASS", *case, flush=True)

    case = cases[0]
    source.write_bytes(make_case(*case)[0])
    for index in "123":
        dest.unlink(missing_ok=True)
        result = subprocess.run([adapter, *map(str, case), source, dest],
                                env=dict(env, T4A_FAIL_AT=index), timeout=120,
                                capture_output=True, text=True)
        if (result.returncode <= 0 or dest.exists() or
                f"injected failure at submission {index}" not in result.stderr.lower()):
            raise RuntimeError(f"submission {index}: {result}")
    # Both cases use a tiny file. Overflow must be caught before checking its size.
    oversized = ("L", "H", 2**31, 4, 2, 1, 0, 0)
    source.write_bytes(b"truncated")
    for runner, size_error, range_error in (
        (reference, "missing or incorrectly sized input", "expected a non-negative 32-bit integer"),
        (adapter, "incorrect fixture size", "exceeds the cuBLAS integer range"),
    ):
        for bad, diagnostic in ((case, size_error), (oversized, range_error)):
            dest.unlink(missing_ok=True)
            result = subprocess.run([runner, *map(str, bad), source, dest], env=env,
                                    timeout=120, capture_output=True, text=True)
            if result.returncode <= 0 or dest.exists() or diagnostic not in result.stderr:
                raise RuntimeError(f"expected {diagnostic!r} with no output: {result}")
    print(f"{len(cases)} cases, 3 injected errors, 4 rejected inputs, max scaled errors", maxima)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("adapter", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        compare(args.reference.resolve(), args.adapter.resolve(), Path(tmp))
