#!/usr/bin/env python3
"""VRAM persistence probe for gb202_reload.sh (ctypes on libcuda, stdlib only, no nvcc).

    vram_pattern.py fill N MIB     N buffers of MIB MiB, each filled with its own 8-byte word,
                                   read back in full (the positive control), freed
    vram_pattern.py scan N MIB     N fresh buffers of MIB MiB, never written; counts words of any
                                   fill pattern: {"hits":..,"words":..}
    vram_pattern.py verdict STEP=RC ... inload_hits=H rmmod_hits=H unbind_hits=H
                                   the check's one JSON line
"""
import ctypes
import json
import sys

MIB = 1 << 20
M64 = (1 << 64) - 1
HIT_KEYS = ("inload", "rmmod", "unbind")


def _splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return x, z ^ (z >> 31)


def patterns(n):
    """Buffer i's fill word. Eight nonzero, distinct bytes: a word with distinct bytes cannot
    overlap a shifted copy of itself, so bytes.count() over a run of copies counts every copy."""
    out = []
    x = 0x6A09E667F3BCC908
    while len(out) < n:
        x, z = _splitmix64(x)
        b = z.to_bytes(8, "little")
        if 0 not in b and len(set(b)) == 8 and b not in out:
            out.append(b)
    return out


def count_hits(data, pats):
    # ponytail: counts occurrences at any byte offset, not only 8-aligned words. A fill word is
    # always aligned; an unaligned match needs two foreign words to line up by chance and only
    # makes the check stricter. Exact aligned counting needs numpy, which the guest may lack.
    return sum(data.count(p) for p in pats)


def verdict(args):
    steps = {}
    hits = {k: None for k in HIT_KEYS}
    for arg in args:
        key, _, val = arg.partition("=")
        if key.endswith("_hits") and key[:-5] in hits:
            hits[key[:-5]] = int(val) if val.isdigit() else None
        else:
            steps[key] = int(val) if val.lstrip("-").isdigit() else val
    failed = next((k for k, rc in steps.items() if rc != 0), None)
    passed = bool(steps) and failed is None and all(h == 0 for h in hits.values())
    out = {"check": "vram_reload"}
    out.update({k + "_hits": hits[k] for k in ("rmmod", "unbind", "inload")})
    out.update({"passed": passed, "failed_step": failed, "steps": steps})
    return out


class Cuda:
    def __init__(self):
        lib = ctypes.CDLL("libcuda.so.1")
        u64, size, host = ctypes.c_uint64, ctypes.c_size_t, ctypes.c_char_p
        lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(u64), size]
        lib.cuMemFree_v2.argtypes = [u64]
        lib.cuMemcpyHtoD_v2.argtypes = [u64, host, size]
        lib.cuMemcpyDtoH_v2.argtypes = [host, u64, size]
        self.lib = lib
        self.call("cuInit", 0)
        dev = ctypes.c_int()
        self.call("cuDeviceGet", ctypes.byref(dev), 0)
        ctx = ctypes.c_void_p()
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(ctx), dev)
        self.call("cuCtxSetCurrent", ctx)

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError("%s -> CUresult %d" % (name, rc))

    def alloc(self, nbytes):
        p = ctypes.c_uint64()
        self.call("cuMemAlloc_v2", ctypes.byref(p), nbytes)
        return p.value

    def read(self, ptr, buf):
        self.call("cuMemcpyDtoH_v2", buf, ptr, len(buf))
        self.call("cuCtxSynchronize")
        return buf.raw


def fill(n, mib):
    cu = Cuda()
    nbytes = mib * MIB
    pats = patterns(n)
    ptrs = [cu.alloc(nbytes) for _ in range(n)]
    for ptr, p in zip(ptrs, pats):
        cu.call("cuMemcpyHtoD_v2", ptr, p * (nbytes // 8), nbytes)
    cu.call("cuCtxSynchronize")
    buf = ctypes.create_string_buffer(nbytes)
    for i, (ptr, p) in enumerate(zip(ptrs, pats)):
        got = count_hits(cu.read(ptr, buf), [p])
        if got != nbytes // 8:
            print(json.dumps({"error": "fill_readback", "buffer": i, "hits": got, "want": nbytes // 8}))
            return 3
    for ptr in ptrs:
        cu.call("cuMemFree_v2", ptr)
    print(json.dumps({"filled": n, "mib": mib, "words": n * nbytes // 8}, separators=(",", ":")))
    return 0


def scan(n, mib):
    cu = Cuda()
    nbytes = mib * MIB
    pats = patterns(n)
    ptrs = [cu.alloc(nbytes) for _ in range(n)]
    buf = ctypes.create_string_buffer(nbytes)
    hits = sum(count_hits(cu.read(ptr, buf), pats) for ptr in ptrs)
    for ptr in ptrs:
        cu.call("cuMemFree_v2", ptr)
    print(json.dumps({"hits": hits, "words": n * nbytes // 8}, separators=(",", ":")))
    return 0


def main(argv):
    if argv[:1] == ["verdict"]:
        print(json.dumps(verdict(argv[1:]), separators=(",", ":")))
        return 0
    if len(argv) == 3 and argv[0] in ("fill", "scan") and argv[1].isdigit() and argv[2].isdigit():
        try:
            return (fill if argv[0] == "fill" else scan)(int(argv[1]), int(argv[2]))
        except (OSError, RuntimeError) as e:
            print(json.dumps({"error": str(e)}))
            return 2
    sys.stderr.write(__doc__)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
