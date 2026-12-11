import ctypes
import importlib.util
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parents[2] / "gpu-trials/tools/gb202"
SPEC = importlib.util.spec_from_file_location("nvrec", TOOLS / "nvrec.py")
nvrec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(nvrec)


def iowr(nr, size):
    return (3 << 30) | (size << 16) | (ord("F") << 8) | nr


def nvos54(h_client, h_object, cmd, params_ptr, size, status=0, flags=0):
    return struct.pack("<IIIIQII", h_client, h_object, cmd, flags, params_ptr, size, status)


def nvos64(h_root, h_parent, h_new, h_class, params_ptr, size, status=0):
    return struct.pack("<IIIIQQIII4x", h_root, h_parent, h_new, h_class, params_ptr, 0, size, 0, status)


def line(seq, req, esc, a0, a1, p0=b"", p1=b"", node="nvidiactl", ret=0, err=0, xfer=0, psz=None, pid=7):
    hx = lambda b: b[:64].hex() or "-"
    return (
        f"NVREC1 pid={pid} tid={pid} seq={seq} t=1.000000 dt=0.000010 fd=3 node={node} req={req:x} "
        f"esc={esc} xfer={xfer} ret={ret} errno={err} asz={len(a0)} a0={hx(a0)} a1={hx(a1)} "
        f"psz={len(p0) if psz is None else psz} p0={hx(p0)} p1={hx(p1)}"
    )


def control(seq, h_client, h_object, cmd, params, after=None, status=0, **kw):
    ptr = 0x7FFD12345000 + seq * 0x100
    a0 = nvos54(h_client, h_object, cmd, ptr, len(params))
    a1 = nvos54(h_client, h_object, cmd, ptr, len(params), status)
    return line(seq, iowr(0x2A, 32), "2a", a0, a1, params, params if after is None else after, **kw)


def alloc(seq, h_root, h_parent, h_new, h_class, params, status=0):
    ptr = 0x7FFD12346000 + seq * 0x100
    return line(seq, iowr(0x2B, 48), "2b", nvos64(h_root, h_parent, h_new, h_class, ptr, len(params)),
                nvos64(h_root, h_parent, h_new, h_class, ptr, len(params), status), params, params)


def free(seq, h_root, h_parent, h_object, status=0):
    return line(seq, iowr(0x29, 16), "29", struct.pack("<IIII", h_root, h_parent, h_object, 0),
                struct.pack("<IIII", h_root, h_parent, h_object, status))


class ParseTests(unittest.TestCase):
    def test_control_fields_come_from_the_nvos54_blob(self):
        params = struct.pack("<IIII", 14, 0, 0, 0) + bytes(range(60))
        rec = nvrec.parse_line(control(5, 0xC1D00001, 0xCAFE0002, 0xC6370101, params, status=0x65))
        self.assertEqual(rec["name"], "RM_CONTROL")
        self.assertEqual(rec["code"], 0xC6370101)
        self.assertEqual(rec["status"], 0x65)
        self.assertEqual(rec["fields"]["hClient"], 0xC1D00001)
        self.assertEqual(rec["fields"]["hObject"], 0xCAFE0002)
        self.assertEqual(rec["fields"]["paramsSize"], len(params))
        self.assertEqual(rec["psz"], len(params))
        self.assertEqual(rec["p0"], params[:64])
        self.assertEqual(nvrec.key(rec), "RM_CONTROL 0xc6370101")

    def test_alloc_reads_nvos64_and_nvos21_by_size(self):
        rec = nvrec.parse_line(alloc(1, 0xC1D00001, 0xC1D00001, 0xCAFE0010, 0xC637, struct.pack("<I", 3), status=0x56))
        self.assertEqual((rec["name"], rec["code"], rec["status"]), ("RM_ALLOC", 0xC637, 0x56))
        self.assertEqual(rec["fields"]["hObjectNew"], 0xCAFE0010)
        a = struct.pack("<IIIIQII", 1, 2, 3, 0x2080, 0x7FFD00000000, 8, 0x1F)
        rec21 = nvrec.parse_line(line(2, iowr(0x2B, 32), "2b", a, a, b"\0" * 8))
        self.assertEqual((rec21["code"], rec21["status"], rec21["fields"]["paramsSize"]), (0x2080, 0x1F, 8))

    def test_free_map_and_dma_layouts(self):
        rec = nvrec.parse_line(free(1, 0xC1D00001, 0xCAFE0001, 0xCAFE0010, 0x65))
        self.assertEqual((rec["name"], rec["code"], rec["status"]), ("RM_FREE", None, 0x65))
        nvos33 = struct.pack("<IIIIQQQIIi4x", 1, 2, 3, 0, 0x1000, 0x2000, 0x7F0000000000, 0x56, 0x10, 9)
        rec = nvrec.parse_line(line(2, iowr(0x4E, 56), "4e", nvos33, nvos33))
        self.assertEqual((rec["name"], rec["status"], rec["fields"]["length"], rec["fields"]["flags"]),
                         ("RM_MAP_MEMORY", 0x56, 0x2000, 0x10))
        nvos46 = struct.pack("<IIIIQQIIIIQI4x", 1, 2, 3, 4, 0, 0x10000, 1, 2, 3, 0, 0x200000, 0x1F)
        rec = nvrec.parse_line(line(3, iowr(0x57, 64), "57", nvos46, nvos46))
        self.assertEqual((rec["name"], rec["status"], rec["fields"]["kindOverride"]), ("RM_MAP_MEMORY_DMA", 0x1F, 3))

    def test_non_rm_ioctls_and_xfer(self):
        rec = nvrec.parse_line(line(1, 0x30000001, "none", b"", b"", node="nvidia-uvm"))
        self.assertEqual((rec["name"], rec["status"]), ("ioctl_30000001", None))
        rec = nvrec.parse_line(line(2, iowr(200, 0), "c8", b"", b""))
        self.assertEqual(rec["name"], "CARD_INFO")
        big = nvos54(1, 2, 0x20801234, 0x7FFD00000000, 5000, 0)
        rec = nvrec.parse_line(line(3, iowr(211, 16), "2a", big, big, b"\1" * 64, b"\1" * 64, xfer=1, psz=5000))
        self.assertEqual((rec["name"], rec["code"], rec["xfer"], rec["psz"]), ("RM_CONTROL", 0x20801234, 1, 5000))

    def test_malformed_lines_are_counted_not_parsed(self):
        good = control(1, 1, 2, 0x20800174, b"\0" * 8)
        text = "\n".join([
            "SMI_OUT x hello",
            "NVREC_BEGIN gi-ci-create",
            "NVREC gi-ci-create " + good,
            "NVREC gi-ci-create " + good[:90] + "[   62.98] nvidia_rs: interleaved",
            "NVREC_END gi-ci-create lines=2",
        ])
        recs, bad = nvrec.load_text(text)
        self.assertEqual(len(recs), 1)
        self.assertEqual(bad, 1)

    def test_records_sort_by_seq_within_a_process(self):
        text = "\n".join([control(2, 1, 2, 0x2, b""), control(1, 1, 2, 0x1, b""), control(1, 1, 2, 0x9, b"", pid=8)])
        recs, _ = nvrec.load_text(text)
        self.assertEqual([r["code"] for r in recs], [1, 2, 9])


class DiffTests(unittest.TestCase):
    def test_handles_are_ignored_and_the_first_real_divergence_is_reported(self):
        stock = [
            alloc(1, 0xC1D00001, 0xC1D00001, 0xC1D00001, 0x0, b""),
            control(2, 0xC1D00001, 0xCAFE0001, 0x20800174, struct.pack("<II", 0xCAFE0001, 7)),
            control(3, 0xC1D00001, 0xCAFE0002, 0xC6370101, struct.pack("<III", 1, 0, 0), struct.pack("<III", 1, 0, 0)),
            free(4, 0xC1D00001, 0xC1D00001, 0xC1D00001),
        ]
        ours = [
            alloc(1, 0xC1D0BEEF, 0xC1D0BEEF, 0xC1D0BEEF, 0x0, b""),
            control(2, 0xC1D0BEEF, 0xDEAD0001, 0x20800174, struct.pack("<II", 0xDEAD0001, 7)),
            control(3, 0xC1D0BEEF, 0xDEAD0002, 0xC6370101, struct.pack("<III", 1, 0, 0), struct.pack("<III", 1, 0, 0), status=0x65),
            control(4, 0xC1D0BEEF, 0xDEAD0002, 0xC6370102, b""),
            free(5, 0xC1D0BEEF, 0xC1D0BEEF, 0xC1D0BEEF),
        ]
        a, _ = nvrec.load_text("\n".join(stock))
        b, _ = nvrec.load_text("\n".join(ours))
        rows = nvrec.diff(a, b)
        self.assertEqual([r[0] for r in rows], ["=", "=", "!", "+", "="])
        self.assertIn("status 0x0 -> 0x65", rows[2][3])
        self.assertEqual(rows[3][1:], (None, 4, "RM_CONTROL 0xc6370102"))
        text = nvrec.render(rows, a, b, show_all=False)
        self.assertIn("first divergence: A#3 B#3 RM_CONTROL 0xc6370101", text)
        self.assertNotIn("20800174", text)

    def test_param_bytes_that_differ_are_shown(self):
        a, _ = nvrec.load_text(control(1, 1, 2, 0xC6370101, struct.pack("<IIII", 14, 0, 0, 0)))
        b, _ = nvrec.load_text(control(1, 1, 2, 0xC6370101, struct.pack("<IIII", 14, 0, 5, 0)))
        (row,) = nvrec.diff(a, b)
        self.assertEqual(row[0], "!")
        self.assertIn("p0 +0x8: 00000000 -> 05000000", row[3])

    def test_equal_bytes_are_not_a_difference_when_one_side_masks_them(self):
        # HW-MIG18 #35: both sides return 4 in DESCRIBE_PARTITIONS; only stock's record has a handle 4
        out = struct.pack("<IIII", 0x16, 0, 0, 4)
        a, _ = nvrec.load_text("\n".join([control(1, 1, 4, 0x2, b""), control(2, 1, 2, 0x20800185, out)]))
        b, _ = nvrec.load_text("\n".join([control(1, 1, 9, 0x2, b""), control(2, 1, 2, 0x20800185, out)]))
        self.assertEqual([r[0] for r in nvrec.diff(a, b)], ["=", "="])
        b, _ = nvrec.load_text("\n".join([control(1, 1, 9, 0x2, b""),
                                          control(2, 1, 2, 0x20800185, struct.pack("<IIII", 0x16, 0, 0, 5))]))
        self.assertIn("p0 +0xc: hhhhhhhh -> 05000000", nvrec.diff(a, b)[1][3])

    def test_user_pointers_inside_params_are_masked(self):
        a, _ = nvrec.load_text(control(1, 1, 2, 0x20800a53, struct.pack("<QI4x", 0x7FFD11110000, 3)))
        b, _ = nvrec.load_text(control(1, 1, 2, 0x20800a53, struct.pack("<QI4x", 0x7FFC22220000, 3)))
        self.assertEqual([r[0] for r in nvrec.diff(a, b)], ["="])

    def test_cli_diff_reads_guest_logs(self):
        with tempfile.TemporaryDirectory() as work:
            pa, pb = Path(work, "stock.log"), Path(work, "ours.log")
            pa.write_text("NVREC cgi " + control(1, 1, 2, 0xC6370101, b"\0" * 4) + "\n", encoding="utf-8")
            pb.write_text("NVREC gi-ci-create " + control(1, 3, 4, 0xC6370101, b"\0" * 4, status=0x65) + "\n",
                          encoding="utf-8")
            out = subprocess.run([sys.executable, str(TOOLS / "nvrec.py"), "diff", str(pa), str(pb)],
                                 capture_output=True, text=True)
        self.assertEqual(out.returncode, 1, out.stderr)
        self.assertIn("! A#1 B#1 RM_CONTROL 0xc6370101: status 0x0 -> 0x65", out.stdout)


# The guest has no bash: run the script under a POSIX shell so bashisms fail here.
POSIX_SH = shutil.which("dash") or shutil.which("sh")


@unittest.skipUnless(platform.system() == "Linux" and POSIX_SH and shutil.which("timeout"),
                     "needs Linux sh and timeout")
class StockScriptTests(unittest.TestCase):
    def test_shebang_is_posix_sh(self):
        self.assertEqual((TOOLS / "gb202_mig_stock.sh").read_text(encoding="utf-8").splitlines()[0], "#!/bin/sh")

    def run_stock(self, args=(), env=None):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            smi = root / "target/u580/nvidia-smi"
            smi.parent.mkdir(parents=True)
            smi.write_text(
                "#!/bin/sh\n"
                'echo "$* PRELOAD=${LD_PRELOAD:-} OUT=${NVREC_OUT:-}" >> "$REPO/calls"\n'
                'case " $* " in *" --query-gpu=mig.mode."*) echo "Enabled, Enabled";; esac\n'
                '[ -n "${NVREC_OUT:-}" ] && echo "NVREC1 pid=1 seq=1" > "$NVREC_OUT"\n'
                "exit 0\n",
                encoding="utf-8",
            )
            smi.chmod(0o755)
            (root / "bin").mkdir()
            (root / "bin/dmesg").write_text('#!/bin/sh\necho "dmesg $*" >> "$REPO/calls"\n', encoding="utf-8")
            (root / "bin/dmesg").chmod(0o755)
            (root / "target/ioctl_rec.so").write_bytes(b"")
            full = dict(os.environ, REPO=work, NVREC_DIR=work, PATH=f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}")
            full.update(env or {})
            out = subprocess.run([POSIX_SH, str(TOOLS / "gb202_mig_stock.sh"), *args], env=full,
                                 capture_output=True, text=True)
            calls = (root / "calls").read_text(encoding="utf-8").splitlines()
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("STOCK_MIG_DONE", out.stdout.splitlines())
        return out.stdout.splitlines(), calls

    def check_recorded(self, lines, calls):
        preloaded = [c for c in calls if "PRELOAD=" in c and " PRELOAD= " not in c]
        self.assertEqual(len(preloaded), 1, calls)
        self.assertTrue(preloaded[0].startswith("mig -i 0 -cgi 14 -C PRELOAD="), preloaded[0])
        self.assertTrue(preloaded[0].endswith("/nvrec.cgi"), preloaded[0])
        end = lines.index("STOCK_MIG cgi rc=0")
        self.assertEqual(lines[end - 3:end], ["NVREC_BEGIN cgi", "NVREC cgi NVREC1 pid=1 seq=1", "NVREC_END cgi lines=1"])
        self.assertIn("dmesg -n 1", calls)

    def test_env_switch_records_the_ci_create(self):
        self.check_recorded(*self.run_stock(env={"NVREC": "1"}))

    def test_argument_switch_records_the_ci_create(self):
        self.check_recorded(*self.run_stock(args=["nvrec"]))

    def test_default_run_is_the_r45_sequence_unrecorded(self):
        lines, calls = self.run_stock()
        self.assertFalse([c for c in calls if ("PRELOAD=" in c and " PRELOAD= " not in c) or c.startswith("dmesg -n")])
        self.assertFalse([line for line in lines if line.startswith("NVREC")])
        self.assertEqual(
            [line.split()[1] for line in lines if line.startswith("STOCK_MIG ") and " rc=" in line],
            ["pre_dci", "pre_dgi", "pre_off", "en", "mode", "lgip", "gi_only", "gi_only_del", "cgi", "lci",
             "dci", "dgi", "off"],
        )


@unittest.skipUnless(platform.system() == "Linux" and platform.machine() == "x86_64" and shutil.which("gcc"),
                     "needs x86_64 Linux and gcc")
class ShimTests(unittest.TestCase):
    """Builds ioctl_rec.so with -Wall -Werror and drives it with fcntl.ioctl on a regular file."""

    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.so = os.path.join(cls.work.name, "ioctl_rec.so")
        subprocess.run(["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", "-o", cls.so,
                        str(TOOLS / "ioctl_rec.c")], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def run_probe(self, body, record=True, out=None):
        fake = os.path.join(self.work.name, "nvidiactl")
        other = os.path.join(self.work.name, "other")
        out = out or os.path.join(self.work.name, "rec.txt")
        for p in (fake, other):
            Path(p).write_bytes(b"")
        if os.path.isfile(out):
            os.unlink(out)
        env = dict(os.environ, LD_PRELOAD=self.so, NVREC_MATCH=fake)
        if record:
            env["NVREC_OUT"] = out
        prog = f"""
import ctypes, errno, fcntl, os, struct
fd = os.open({fake!r}, os.O_RDWR)
oth = os.open({other!r}, os.O_RDWR)
def call(f, req, buf):
    try:
        fcntl.ioctl(f, req, buf, True)
        return 0
    except OSError as e:
        return e.errno
{body}
"""
        res = subprocess.run([sys.executable, "-c", prog], env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        text = Path(out).read_text(encoding="utf-8") if os.path.isfile(out) else ""
        return res.stdout, text

    def test_control_is_recorded_with_params_and_errno_survives(self):
        params = bytes(range(80))
        body = f"""
p = ctypes.create_string_buffer({params!r}, {len(params)})
a = bytearray(struct.pack("<IIIIQII", 0xc1d00001, 0xcafe0002, 0xc6370101, 0, ctypes.addressof(p), {len(params)}, 0))
print(call(fd, {iowr(0x2A, 32)}, a))
print(call(oth, {iowr(0x2A, 32)}, a))
"""
        stdout, text = self.run_probe(body)
        self.assertEqual(stdout.split(), [str(25), str(25)])
        lines = text.splitlines()
        self.assertEqual(len(lines), 1, text)
        self.assertTrue(lines[0].startswith("NVREC1 "))
        rec = nvrec.parse_line(lines[0])
        self.assertEqual((rec["name"], rec["code"], rec["ret"], rec["errno"]), ("RM_CONTROL", 0xC6370101, -1, 25))
        self.assertEqual(rec["fields"]["hClient"], 0xC1D00001)
        self.assertEqual(rec["node"], Path(self.work.name, "nvidiactl").as_posix().lstrip("/"))
        self.assertEqual((rec["psz"], rec["p0"], rec["p1"]), (80, params[:64], params[:64]))

    def test_alloc_params_follow_nvos64(self):
        body = f"""
p = ctypes.create_string_buffer(bytes(range(100, 140)), 40)
a = bytearray(struct.pack("<IIIIQQIII4x", 1, 1, 0xcafe0010, 0xc637, ctypes.addressof(p), 0, 40, 0, 0))
print(call(fd, {iowr(0x2B, 48)}, a))
"""
        _, text = self.run_probe(body)
        rec = nvrec.parse_line(text.splitlines()[0])
        self.assertEqual((rec["name"], rec["code"], rec["psz"], rec["p0"]), ("RM_ALLOC", 0xC637, 40, bytes(range(100, 140))))

    def test_xfer_is_followed_to_the_inner_escape(self):
        body = f"""
p = ctypes.create_string_buffer(b"\\x07" * 70, 70)
inner = ctypes.create_string_buffer(struct.pack("<IIIIQII", 1, 2, 0x20801234, 0, ctypes.addressof(p), 70, 0), 32)
x = bytearray(struct.pack("<IIQ", 0x2a, 32, ctypes.addressof(inner)))
print(call(fd, {iowr(211, 16)}, x))
"""
        _, text = self.run_probe(body)
        rec = nvrec.parse_line(text.splitlines()[0])
        self.assertEqual((rec["name"], rec["code"], rec["xfer"], rec["psz"]), ("RM_CONTROL", 0x20801234, 1, 70))
        self.assertEqual(rec["p0"], b"\x07" * 64)

    def test_dlopened_library_calls_are_recorded(self):
        # nvidia-smi dlopens libnvidia-ml, which imports ioctl@GLIBC_2.2.5; this is the same path.
        src = os.path.join(self.work.name, "probe.c")
        lib = os.path.join(self.work.name, "libprobe.so")
        Path(src).write_text("#include <sys/ioctl.h>\nint probe(int fd, unsigned long r, void *a) "
                             "{ return ioctl(fd, r, a); }\n", encoding="utf-8")
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", lib, src], check=True)
        dyn = subprocess.run(["readelf", "--dyn-syms", "-W", lib], capture_output=True, text=True).stdout
        self.assertIn("ioctl@GLIBC_2.2.5", dyn)
        body = f"""
lib = ctypes.CDLL({lib!r})
lib.probe.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_void_p]
a = ctypes.create_string_buffer(struct.pack("<IIII", 1, 2, 3, 0), 16)
print(lib.probe(fd, {iowr(0x29, 16)}, a))
"""
        stdout, text = self.run_probe(body)
        self.assertEqual(stdout.split(), ["-1"])
        rec = nvrec.parse_line(text.splitlines()[0])
        self.assertEqual((rec["name"], rec["fields"]["hObjectOld"]), ("RM_FREE", 3))

    def test_bad_params_pointer_does_not_crash(self):
        body = f"""
a = bytearray(struct.pack("<IIIIQII", 1, 2, 3, 0, 0x10, 64, 0))
print(call(fd, {iowr(0x2A, 32)}, a))
"""
        stdout, text = self.run_probe(body)
        self.assertEqual(stdout.split(), ["25"])
        rec = nvrec.parse_line(text.splitlines()[0])
        self.assertEqual((rec["psz"], rec["p0"]), (64, b""))

    @unittest.skipUnless(os.path.exists("/dev/full"), "needs /dev/full")
    def test_failed_log_write_keeps_the_callers_errno(self):
        body = f"""
a = bytearray(32)
print(call(fd, {iowr(0x2A, 32)}, a))
print(call(fd, {iowr(0x2A, 32)}, a))
"""
        stdout, _ = self.run_probe(body, out="/dev/full")
        self.assertEqual(stdout.split(), ["25", "25"])

    def test_no_output_without_nvrec_out(self):
        body = f"""
a = bytearray(32)
print(call(fd, {iowr(0x2A, 32)}, a))
"""
        stdout, text = self.run_probe(body, record=False)
        self.assertEqual((stdout.split(), text), (["25"], ""))


if __name__ == "__main__":
    unittest.main()
