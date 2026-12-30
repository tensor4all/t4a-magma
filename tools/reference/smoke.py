"""Exercise a built reference runner in its own process using only Python stdlib."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

runner = Path(sys.argv[1]).resolve(strict=True)


def check(args, data, expected=None):
    with tempfile.TemporaryDirectory() as directory:
        src = Path(directory) / "input.bin"
        dst = Path(directory) / "output.bin"
        src.write_bytes(data)
        result = subprocess.run([runner, *args.split(), src, dst], capture_output=True)
        if expected is None:
            if result.returncode == 0 or dst.exists():
                raise RuntimeError(f"accepted invalid fixture {args}")
        elif result.returncode or dst.read_bytes() != expected:
            raise RuntimeError(f"incorrect result for {args}: {result.stderr.decode()}")
        elif result.stderr:
            print(result.stderr.decode().strip())


def fixture(values):
    # 1x1, offset 2, one padding element, eight trailing guards
    guard = struct.pack("<dd", -32, 11)
    return b"".join(
        guard * 2 + struct.pack("<dd", x.real, x.imag) + guard * 9 for x in values
    )


args = "L H 1 1 1 1 1 2"
data = fixture([1, 1 + 1j, 2, 0, 0])
# H^H C = (1 - conj(1+i)) * 2
expected = fixture([1, 1 + 1j, 2j, 2, 1 - 1j])
for _ in range(2):
    check(args, data, expected)
check("R N 1 1 1 0 1 2", b"", b"")
check(args, data[:-1])
check(args, data + b"trailing")
check("X N 1 1 1 1 1 2", data)
check("L H -1 1 1 1 1 2", data)
check("L H 2147483647 1 1 1 1 2", data)
print("MAGMA reference smoke checks passed")
