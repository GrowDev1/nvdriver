#!/usr/bin/env python3
"""Read and diff ioctl_rec.so records (NVREC1 lines) of /dev/nvidia* ioctls.

  nvrec.py show FILE           one decoded line per call
  nvrec.py diff A B [--all]    align A and B by escape and cmd/class; exit 1 when they differ

FILE, A and B may be raw NVREC_OUT files or guest logs holding "NVREC <label> NVREC1 ..." lines.
Struct layouts are the 580.178.04 ones (src/common/sdk/nvidia/inc/nvos.h, nv_escape.h, nv-ioctl-numbers.h).
"""
import difflib
import struct
import sys

# Field kinds: h handle (never compared), p pointer or GPU VA (never compared), c cmd/class/function (part
# of the key), v value (compared), s status. Each field is (name, offset, struct format, kind).
NVOS54 = [("hClient", 0, "I", "h"), ("hObject", 4, "I", "h"), ("cmd", 8, "I", "c"), ("flags", 12, "I", "v"),
          ("params", 16, "Q", "p"), ("paramsSize", 24, "I", "v"), ("status", 28, "I", "s")]
NVOS21 = [("hRoot", 0, "I", "h"), ("hObjectParent", 4, "I", "h"), ("hObjectNew", 8, "I", "h"),
          ("hClass", 12, "I", "c"), ("pAllocParms", 16, "Q", "p"), ("paramsSize", 24, "I", "v"),
          ("status", 28, "I", "s")]
NVOS64 = NVOS21[:5] + [("pRightsRequested", 24, "Q", "p"), ("paramsSize", 32, "I", "v"), ("flags", 36, "I", "v"),
                       ("status", 40, "I", "s")]
NVOS00 = [("hRoot", 0, "I", "h"), ("hObjectParent", 4, "I", "h"), ("hObjectOld", 8, "I", "h"),
          ("status", 12, "I", "s")]
NVOS02 = NVOS21[:4] + [("flags", 16, "I", "v"), ("pMemory", 24, "Q", "p"), ("limit", 32, "Q", "v"),
                       ("status", 40, "I", "s")]
NVOS55 = [("hClient", 0, "I", "h"), ("hParent", 4, "I", "h"), ("hObject", 8, "I", "h"), ("hClientSrc", 12, "I", "h"),
          ("hObjectSrc", 16, "I", "h"), ("flags", 20, "I", "v"), ("status", 24, "I", "s")]
NVOS33 = [("hClient", 0, "I", "h"), ("hDevice", 4, "I", "h"), ("hMemory", 8, "I", "h"), ("offset", 16, "Q", "v"),
          ("length", 24, "Q", "v"), ("pLinearAddress", 32, "Q", "p"), ("status", 40, "I", "s"),
          ("flags", 44, "I", "v")]
NVOS34 = NVOS33[:3] + [("pLinearAddress", 16, "Q", "p"), ("status", 24, "I", "s"), ("flags", 28, "I", "v")]
NVOS46 = [("hClient", 0, "I", "h"), ("hDevice", 4, "I", "h"), ("hDma", 8, "I", "h"), ("hMemory", 12, "I", "h"),
          ("offset", 16, "Q", "v"), ("length", 24, "Q", "v"), ("flags", 32, "I", "v"), ("flags2", 36, "I", "v"),
          ("kindOverride", 40, "I", "v"), ("dmaOffset", 48, "Q", "p"), ("status", 56, "I", "s")]
NVOS47 = NVOS46[:4] + [("flags", 16, "I", "v"), ("dmaOffset", 24, "Q", "p"), ("size", 32, "Q", "v"),
                       ("status", 40, "I", "s")]
NVOS32 = [("hRoot", 0, "I", "h"), ("hObjectParent", 4, "I", "h"), ("function", 8, "I", "c"),
          ("hVASpace", 12, "I", "h"), ("status", 20, "I", "s")]

ESCAPES = {
    0x27: ("RM_ALLOC_MEMORY", NVOS02), 0x28: ("RM_ALLOC_OBJECT", None), 0x29: ("RM_FREE", NVOS00),
    0x2A: ("RM_CONTROL", NVOS54), 0x2B: ("RM_ALLOC", None), 0x32: ("RM_CONFIG_GET", None),
    0x33: ("RM_CONFIG_SET", None), 0x34: ("RM_DUP_OBJECT", NVOS55), 0x35: ("RM_SHARE", None),
    0x37: ("RM_CONFIG_GET_EX", None), 0x38: ("RM_CONFIG_SET_EX", None), 0x39: ("RM_I2C_ACCESS", None),
    0x41: ("RM_IDLE_CHANNELS", None), 0x4A: ("RM_VID_HEAP_CONTROL", NVOS32), 0x4D: ("RM_ACCESS_REGISTRY", None),
    0x4E: ("RM_MAP_MEMORY", NVOS33), 0x4F: ("RM_UNMAP_MEMORY", NVOS34), 0x52: ("RM_GET_EVENT_DATA", None),
    0x54: ("RM_ALLOC_CONTEXT_DMA2", None), 0x56: ("RM_ADD_VBLANK_CALLBACK", None),
    0x57: ("RM_MAP_MEMORY_DMA", NVOS46), 0x58: ("RM_UNMAP_MEMORY_DMA", NVOS47), 0x59: ("RM_BIND_CONTEXT_DMA", None),
    0x5C: ("RM_EXPORT_OBJECT_TO_FD", None), 0x5D: ("RM_IMPORT_OBJECT_FROM_FD", None),
    0x5E: ("RM_UPDATE_DEVICE_MAPPING_INFO", None), 0x5F: ("RM_LOCKLESS_DIAGNOSTIC", None),
    200: ("CARD_INFO", None), 201: ("REGISTER_FD", None), 206: ("ALLOC_OS_EVENT", None),
    207: ("FREE_OS_EVENT", None), 209: ("STATUS_CODE", None), 210: ("CHECK_VERSION_STR", None),
    211: ("IOCTL_XFER_CMD", None), 212: ("ATTACH_GPUS_TO_FD", None), 213: ("QUERY_DEVICE_INTR", None),
    214: ("SYS_PARAMS", None), 217: ("EXPORT_TO_DMABUF_FD", None), 218: ("WAIT_OPEN_COMPLETE", None),
}

INTS = ("pid", "tid", "seq", "fd", "xfer", "ret", "errno", "asz", "psz")


def _layout(esc, asz):
    name, layout = ESCAPES.get(esc, ("esc_%02x" % esc, None))
    if esc == 0x2B:
        layout = NVOS21 if asz == 32 else NVOS64
    return name, layout


def parse_line(text):
    """One NVREC1 line -> dict; raises ValueError when the line is not a whole record."""
    words = text.split()
    if not words or words[0] != "NVREC1":
        raise ValueError("not an NVREC1 line")
    rec = dict(w.split("=", 1) for w in words[1:])
    for k in ("req", "esc", "asz", "a0", "a1", "psz", "p0", "p1"):
        if k not in rec:
            raise ValueError("missing " + k)
    for k in INTS:
        if k in rec:
            rec[k] = int(rec[k])
    rec["req"] = int(rec["req"], 16)
    for k in ("a0", "a1", "p0", "p1"):
        rec[k] = b"" if rec[k] == "-" else bytes.fromhex(rec[k])
    if rec["esc"] == "none":
        rec.update(name="ioctl_%x" % rec["req"], fields={}, kinds={}, code=None, status=None)
        return rec
    rec["esc"] = int(rec["esc"], 16)
    name, layout = _layout(rec["esc"], rec["asz"])
    fields, kinds, code, status = {}, {}, None, None
    after = rec["a1"] or rec["a0"]
    for fname, off, fmt, kind in layout or []:
        src = rec["a0"] if kind != "s" and fname != "hObjectNew" else after
        if off + struct.calcsize(fmt) > len(src):
            continue
        val = struct.unpack_from("<" + fmt, src, off)[0]
        fields[fname], kinds[fname] = val, kind
        if kind == "c":
            code = val
        elif kind == "s":
            status = val
    rec.update(name=name, fields=fields, kinds=kinds, code=code, status=status)
    return rec


def load_text(text):
    """Records from a raw record file or a guest log; returns (records, count of broken NVREC1 lines)."""
    recs, bad = [], 0
    for raw in text.splitlines():
        at = raw.find("NVREC1 ")
        if at < 0:
            continue
        try:
            recs.append(parse_line(raw[at:]))
        except ValueError:
            bad += 1
    first = {}
    for r in recs:
        first.setdefault(r.get("pid"), len(first))
    recs.sort(key=lambda r: (first[r.get("pid")], r.get("seq", 0)))
    return recs, bad


def load(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return load_text(f.read())


def key(rec):
    return rec["name"] if rec["code"] is None else "%s %#x" % (rec["name"], rec["code"])


def _handles(recs):
    return {v for r in recs for k, v in r["fields"].items() if r["kinds"][k] == "h" and v}


def _masked(data, handles):
    """Param bytes as 4-byte words, with handle values and user-space pointers replaced."""
    words = [data[i:i + 4].hex() for i in range(0, len(data), 4)]
    for i in range(0, len(data) - 3, 4):
        if struct.unpack_from("<I", data, i)[0] in handles:
            words[i // 4] = "hhhhhhhh"
    # ponytail: an 8-byte word in 0x5500_0000_0000..0x8000_0000_0000 is taken for a user pointer (heap,
    # mmap, stack on x86_64); a real value in that range would be hidden. Decode the cmd's params struct if so.
    for i in range(0, len(data) - 7, 8):
        if 0x550000000000 <= struct.unpack_from("<Q", data, i)[0] < 0x800000000000:
            words[i // 4] = words[i // 4 + 1] = "pppppppp"
    return words


def _compare(ra, rb, ha, hb):
    out = []
    for k in ("node", "xfer", "ret", "errno", "status", "psz"):
        if ra.get(k) != rb.get(k):
            fmt = "%#x" if k == "status" and ra.get(k) is not None and rb.get(k) is not None else "%s"
            out.append("%s %s -> %s" % (k, fmt % ra.get(k), fmt % rb.get(k)))
    for k, kind in ra["kinds"].items():
        if kind == "v" and k in rb["fields"] and ra["fields"][k] != rb["fields"][k]:
            out.append("%s %#x -> %#x" % (k, ra["fields"][k], rb["fields"][k]))
    for k in ("p0", "p1"):
        wa, wb = _masked(ra[k], ha), _masked(rb[k], hb)
        # equal raw bytes are never a difference, even when only one side's handle set masks them
        diffs = ["+%#x: %s -> %s" % (i * 4, x, y) for i, (x, y) in enumerate(zip(wa, wb))
                 if x != y and ra[k][i * 4:i * 4 + 4] != rb[k][i * 4:i * 4 + 4]]
        if len(wa) != len(wb):
            diffs.append("length %d -> %d" % (len(ra[k]), len(rb[k])))
        if diffs:
            out.append("%s %s" % (k, ", ".join(diffs[:6]) + (" ..." if len(diffs) > 6 else "")))
    return out


def diff(a, b):
    """Rows (op, A index, B index, text); op is = same, ! same key with differences, - only A, + only B."""
    ka, kb = [key(r) for r in a], [key(r) for r in b]
    ha, hb = _handles(a), _handles(b)
    rows = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ka, kb, autojunk=False).get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                d = _compare(a[i], b[j], ha, hb)
                rows.append(("!" if d else "=", i + 1, j + 1, ka[i] + (": " + "; ".join(d) if d else "")))
            continue
        rows += [("-", i + 1, None, _brief(a[i])) for i in range(i1, i2)]
        rows += [("+", None, j + 1, _brief(b[j])) for j in range(j1, j2)]
    return rows


def _brief(rec):
    extra = [] if rec["status"] in (None, 0) else ["status %#x" % rec["status"]]
    if rec["ret"]:
        extra.append("ret %d errno %d" % (rec["ret"], rec["errno"]))
    return key(rec) + (" (%s)" % ", ".join(extra) if extra else "")


def render(rows, a, b, show_all=False):
    lines = ["# A %d calls, B %d calls, %d rows differ" % (len(a), len(b), sum(r[0] != "=" for r in rows))]
    first = next((r for r in rows if r[0] != "="), None)
    if first:
        lines.append("# first divergence: A#%s B#%s %s" % (first[1], first[2], first[3].split(":")[0]))
    for op, i, j, text in rows:
        if op == "=" and not show_all:
            continue
        where = {"-": "A#%s" % i, "+": "B#%s" % j}.get(op, "A#%s B#%s" % (i, j))
        lines.append("%s %s %s" % (op, where, text))
    return "\n".join(lines)


def show(recs):
    return "\n".join(
        "%4d pid %s seq %s %-12s %-40s status %s psz %s ret %s dt %s" % (
            n, r.get("pid"), r.get("seq"), r.get("node", "?"), key(r),
            "-" if r["status"] is None else "%#x" % r["status"], r["psz"], r["ret"], r.get("dt", "?"))
        for n, r in enumerate(recs, 1))


def main(argv):
    if len(argv) >= 2 and argv[0] == "show":
        recs, bad = load(argv[1])
        print(show(recs))
        print("# %d calls, %d broken lines" % (len(recs), bad))
        return 0
    if len(argv) >= 3 and argv[0] == "diff":
        (a, bad_a), (b, bad_b) = load(argv[1]), load(argv[2])
        rows = diff(a, b)
        print(render(rows, a, b, "--all" in argv[3:]))
        if bad_a or bad_b:
            print("# broken lines skipped: A %d, B %d" % (bad_a, bad_b))
        return 1 if any(r[0] != "=" for r in rows) else 0
    print(__doc__.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
