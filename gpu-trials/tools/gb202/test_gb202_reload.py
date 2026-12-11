#!/usr/bin/env python3
"""Offline checks of gb202_reload.sh and vram_pattern.py: no GPU, no module, no sysfs writes.

The shell cases run gb202_reload.sh against a fake sysfs tree with stub insmod, rmmod and a stub
CUDA helper whose fill/scan answers come from the test; the verdict is always the real one.

    python3 gpu-trials/tools/gb202/test_gb202_reload.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vram_pattern as vp  # noqa: E402

SH = shutil.which("sh")
WORD = 8


class PatternTests(unittest.TestCase):
    def test_patterns_are_distinct_nonzero_and_cannot_overlap_themselves(self):
        pats = vp.patterns(64)
        self.assertEqual(len(set(pats)), 64)
        for p in pats:
            self.assertEqual(len(p), WORD)
            self.assertNotIn(0, p)
            self.assertEqual(len(set(p)), WORD, p.hex())

    def test_patterns_are_stable(self):
        self.assertEqual(vp.patterns(3), vp.patterns(8)[:3])


class CountTests(unittest.TestCase):
    def test_clean_buffer_has_no_hits(self):
        self.assertEqual(vp.count_hits(bytes(1 << 16), vp.patterns(8)), 0)

    def test_full_buffer_counts_every_word(self):
        p = vp.patterns(8)[5]
        self.assertEqual(vp.count_hits(p * 4096, vp.patterns(8)), 4096)

    def test_counts_every_pattern_not_just_the_first(self):
        pats = vp.patterns(8)
        data = bytes(64) + pats[7] * 3 + bytes(8) + pats[0] + pats[3] * 2
        self.assertEqual(vp.count_hits(data, pats), 6)

    def test_one_stale_word_in_a_clean_page_is_found(self):
        data = bytearray(4096)
        data[2048:2056] = vp.patterns(8)[2]
        self.assertEqual(vp.count_hits(bytes(data), vp.patterns(8)), 1)

    def test_part_of_a_word_is_not_a_hit(self):
        data = bytearray(4096)
        data[100:107] = vp.patterns(8)[1][:7]
        self.assertEqual(vp.count_hits(bytes(data), vp.patterns(8)), 0)

    def test_only_listed_patterns_count(self):
        pats = vp.patterns(8)
        self.assertEqual(vp.count_hits(pats[4] * 10, pats[:4]), 0)


ALL_OK = ["params=0", "fill_inload=0", "scan_inload=0", "fill_rmmod=0", "rmmod=0", "insmod=0",
          "nodes_rmmod=0", "params_after=0", "scan_rmmod=0", "fill_unbind=0", "unbind=0",
          "bind=0", "nodes_unbind=0", "scan_unbind=0"]
ZERO_HITS = ["inload_hits=0", "rmmod_hits=0", "unbind_hits=0"]


class VerdictTests(unittest.TestCase):
    def v(self, args):
        return vp.verdict(args)

    def test_all_clean_passes(self):
        out = self.v(ALL_OK + ZERO_HITS)
        self.assertEqual(out["check"], "vram_reload")
        self.assertIs(out["passed"], True)
        self.assertIsNone(out["failed_step"])
        self.assertEqual((out["inload_hits"], out["rmmod_hits"], out["unbind_hits"]), (0, 0, 0))

    def test_any_hit_fails(self):
        for key in ("inload", "rmmod", "unbind"):
            hits = [h if not h.startswith(key) else key + "_hits=1" for h in ZERO_HITS]
            out = self.v(ALL_OK + hits)
            self.assertIs(out["passed"], False, key)
            self.assertEqual(out[key + "_hits"], 1)

    def test_any_nonzero_rc_fails_and_names_the_first_failed_step(self):
        for i, step in enumerate(ALL_OK):
            steps = list(ALL_OK)
            steps[i] = step.split("=")[0] + "=124"
            for later in range(i + 1, len(steps)):
                steps[later] = steps[later].split("=")[0] + "=255"
            out = self.v(steps + ZERO_HITS)
            self.assertIs(out["passed"], False, step)
            self.assertEqual(out["failed_step"], step.split("=")[0])
            self.assertEqual(out["steps"][step.split("=")[0]], 124)

    def test_unmeasured_hits_fail(self):
        out = self.v(ALL_OK + ["inload_hits=0", "rmmod_hits=", "unbind_hits=0"])
        self.assertIs(out["passed"], False)
        self.assertIsNone(out["rmmod_hits"])
        out = self.v(ALL_OK + ["inload_hits=0", "unbind_hits=0"])
        self.assertIs(out["passed"], False)

    def test_garbage_rc_or_hits_fail(self):
        steps = list(ALL_OK)
        steps[3] = "fill_rmmod=x"
        self.assertIs(self.v(steps + ZERO_HITS)["passed"], False)
        self.assertIs(self.v(ALL_OK + ["inload_hits=-1", "rmmod_hits=0", "unbind_hits=0"])["passed"], False)

    def test_no_steps_fails(self):
        self.assertIs(self.v(ZERO_HITS)["passed"], False)

    def test_cli_prints_one_json_line(self):
        r = subprocess.run([sys.executable, str(HERE / "vram_pattern.py"), "verdict", *ALL_OK, *ZERO_HITS],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertIs(json.loads(lines[0])["passed"], True)


STUB_HELPER = r'''
import json, os, sys
sys.path.insert(0, os.environ["REAL_HELPER_DIR"])
import vram_pattern
cmd = sys.argv[1]
if cmd == "verdict":
    sys.exit(vram_pattern.main(sys.argv[1:]))
log = os.environ["STUB_LOG"]
with open(log, "a") as f:
    f.write(cmd + "\n")
with open(log) as f:
    n = sum(1 for line in f if line.strip() == cmd)
answers = os.environ.get("STUB_" + cmd.upper(), "").split(",")
a = answers[n - 1] if n <= len(answers) and answers[n - 1] else "0"
if a == "fail":
    print(json.dumps({"error": "stub"}))
    sys.exit(3)
if cmd == "scan":
    print(json.dumps({"hits": int(a), "words": 1}, separators=(",", ":")))
else:
    print(json.dumps({"filled": 1}))
'''

STUB_TOOL = '''#!/bin/sh
echo "$(basename "$0") $*" >> "$STUB_LOG"
case "$(basename "$0")" in
  rmmod) [ -n "$STUB_RMMOD_SLEEP" ] && sleep "$STUB_RMMOD_SLEEP"; exit ${STUB_RMMOD_RC:-0} ;;
  insmod) exit ${STUB_INSMOD_RC:-0} ;;
esac
'''


@unittest.skipUnless(SH, "needs sh")
class ShellTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="rl-test-"))
        sysfs = self.tmp / "sys"
        params = sysfs / "module/nvidia_rs/parameters"
        params.mkdir(parents=True)
        for k, v in (("pci_target", "0000:01:00.0"), ("runtime_engines", "Y"), ("gsp_abi", "580"),
                     ("driver_version", "580.178.04")):
            (params / k).write_text(v + "\n")
        drv = sysfs / "bus/pci/drivers/nvidia_rs"
        drv.mkdir(parents=True)
        (drv / "unbind").write_text("")
        (drv / "bind").write_text("")
        dev = self.tmp / "dev"
        dev.mkdir()
        for n in ("nvidia-rs-rmapi-ctl", "nvidia-rs-rmapi-gpu0"):
            (dev / n).write_text("")
        bin_ = self.tmp / "bin"
        bin_.mkdir()
        for n in ("insmod", "rmmod"):
            (bin_ / n).write_text(STUB_TOOL, newline="\n")
            (bin_ / n).chmod(0o755)
        (self.tmp / "helper.py").write_text(STUB_HELPER)
        self.log = self.tmp / "calls.log"
        self.log.write_text("")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_script(self, **env_extra):
        p = lambda x: Path(x).as_posix()  # noqa: E731
        env = dict(os.environ)
        env.update({
            "RELOAD_SYS": p(self.tmp / "sys"), "RELOAD_DEV": p(self.tmp / "dev"),
            "RELOAD_INSMOD": p(self.tmp / "bin/insmod"), "RELOAD_RMMOD": p(self.tmp / "bin/rmmod"),
            "RELOAD_HELPER": p(self.tmp / "helper.py"), "RELOAD_PY": p(sys.executable),
            "RELOAD_LAUNCH": "0", "RELOAD_TMP": p(self.tmp / "work"), "RELOAD_KO": "/fake/nvidia_rs.ko",
            "REAL_HELPER_DIR": str(HERE), "STUB_LOG": str(self.log),
        })
        env.update(env_extra)
        t0 = time.monotonic()
        r = subprocess.run([SH, p(HERE / "gb202_reload.sh")], capture_output=True, text=True, env=env, timeout=120)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(lines), 1, r.stdout + r.stderr)
        return json.loads(lines[0]), r.stdout, time.monotonic() - t0

    def calls(self):
        return self.log.read_text().split()

    def test_clean_run_passes_and_runs_every_phase(self):
        out, text, _ = self.run_script()
        self.assertIs(out["passed"], True, text)
        self.assertEqual(self.calls().count("fill"), 3)
        self.assertEqual(self.calls().count("scan"), 3)
        log = self.log.read_text()
        self.assertIn("insmod /fake/nvidia_rs.ko pci_target=0000:01:00.0 runtime_engines=1 gsp_abi=580 "
                      "driver_version=580.178.04", log)
        self.assertIn("rmmod nvidia_rs", log)
        drv = self.tmp / "sys/bus/pci/drivers/nvidia_rs"
        self.assertEqual((drv / "unbind").read_text().strip(), "0000:01:00.0")
        self.assertEqual((drv / "bind").read_text().strip(), "0000:01:00.0")

    def test_stale_words_after_each_reload_kind_fail(self):
        for i, key in enumerate(("inload", "rmmod", "unbind")):
            self.log.write_text("")
            hits = ["0", "0", "0"]
            hits[i] = "17"
            out, text, _ = self.run_script(STUB_SCAN=",".join(hits))
            self.assertIs(out["passed"], False, key)
            self.assertEqual(out[key + "_hits"], 17, text)

    def test_failed_insmod_stops_and_skips_the_unbind_phase(self):
        out, _, _ = self.run_script(STUB_INSMOD_RC="1")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "insmod")
        self.assertIsNone(out["rmmod_hits"])
        self.assertEqual(out["steps"]["unbind"], 255)
        self.assertNotIn("0000:01:00.0", (self.tmp / "sys/bus/pci/drivers/nvidia_rs/unbind").read_text())

    def test_failed_fill_skips_the_reload_and_fails(self):
        out, _, _ = self.run_script(STUB_FILL="0,fail")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "fill_rmmod")
        self.assertNotIn("rmmod", self.calls())

    def test_wrong_live_params_skip_the_rmmod_phase(self):
        (self.tmp / "sys/module/nvidia_rs/parameters/gsp_abi").write_text("570\n")
        out, _, _ = self.run_script()
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "params")
        self.assertNotIn("rmmod", self.calls())

    def test_failed_bind_fails(self):
        bind = self.tmp / "sys/bus/pci/drivers/nvidia_rs/bind"
        bind.unlink()
        bind.mkdir()
        out, _, _ = self.run_script()
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "bind")
        self.assertIsNone(out["unbind_hits"])

    def test_missing_nodes_after_reload_time_out(self):
        bin_ = self.tmp / "bin"
        (bin_ / "rmmod").write_text(STUB_TOOL.replace('case', 'rm -f "$RELOAD_DEV"/nvidia-rs-*\ncase', 1),
                                    newline="\n")
        out, _, _ = self.run_script(RELOAD_T_NODES="2")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "nodes_rmmod")

    def test_hung_rmmod_does_not_hang_the_script(self):
        out, _, took = self.run_script(STUB_RMMOD_SLEEP="60", RELOAD_T_RMMOD="2")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "rmmod")
        self.assertEqual(out["steps"]["rmmod"], 124)
        self.assertEqual(out["steps"]["fill_unbind"], 255)
        self.assertLess(took, 40)

    def test_overall_budget_caps_each_step(self):
        out, _, took = self.run_script(STUB_RMMOD_SLEEP="60", RELOAD_BUDGET="20")
        self.assertIs(out["passed"], False)
        self.assertEqual(out["failed_step"], "rmmod")
        self.assertEqual(out["steps"]["rmmod"], 124)
        self.assertLess(took, 40)

    def test_logs_the_ko_hash_and_both_srcversions(self):
        ko = self.tmp / "nvidia_rs.ko"
        ko.write_bytes(b"abc")
        (self.tmp / "sys/module/nvidia_rs/srcversion").write_text("5C0FFEE\n")
        modinfo = self.tmp / "bin/modinfo"
        modinfo.write_text('#!/bin/sh\n[ "$1 $2" = "-F srcversion" ] && echo 5C0FFEE\n', newline="\n")
        modinfo.chmod(0o755)
        out, text, _ = self.run_script(RELOAD_KO=ko.as_posix(), RELOAD_MODINFO=modinfo.as_posix())
        self.assertIs(out["passed"], True, text)
        sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        self.assertIn(f"RELOAD_LOG ko sha256={sha} srcversion=5C0FFEE", text)
        self.assertIn("RELOAD_LOG loaded start srcversion=5C0FFEE", text)
        self.assertIn("RELOAD_LOG loaded after_insmod srcversion=5C0FFEE", text)

    def test_private_sysfs_mount_is_unmounted(self):
        bin_ = self.tmp / "bin"
        (bin_ / "mount").write_text('#!/bin/sh\necho "mount $*" >> "$STUB_LOG"\ncp -R "$FAKE_SYS/." "$4"\n',
                                    newline="\n")
        (bin_ / "umount").write_text('#!/bin/sh\necho "umount $*" >> "$STUB_LOG"\n', newline="\n")
        for n in ("mount", "umount"):
            (bin_ / n).chmod(0o755)
        path = bin_.as_posix() + os.pathsep + os.environ.get("PATH", "")
        out, text, _ = self.run_script(RELOAD_SYS="", FAKE_SYS=(self.tmp / "sys").as_posix(), PATH=path)
        self.assertIs(out["passed"], True, text)
        work_sys = (self.tmp / "work/sys").as_posix()
        log = self.log.read_text()
        self.assertIn(f"mount -t sysfs sysfs {work_sys}", log)
        self.assertIn(f"umount {work_sys}", log)


if __name__ == "__main__":
    unittest.main()
