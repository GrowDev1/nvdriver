import json
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "gpu-trials/tools/gb202/gb202_extra.sh"


class Gb202MigTraceTests(unittest.TestCase):
    def replay_create(self, trace, rc, gi_only_delete_rc=0, gi_only_delete_confirmed=True, env=""):
        stale = "[  100.000001] nvidia_rs: rt RM_CONTROL cmd=0x20800174 status=0x65 size=392"
        noise = "[  100.000004] nvidia_rs: rt RM_CONTROL cmd=0x20800175 status=0x1b size=1864"
        gi_create = "[  100.000002] nvidia_rs: ga10x: mig gi cap (gpu, swizz, minor, present) 0 3 1e 1"
        gi_delete = "[  100.000003] nvidia_rs: ga10x: mig gi cap (gpu, swizz, minor, present) 0 3 1e 0"
        delete_out = "Successfully destroyed GPU instance ID  3" if gi_only_delete_confirmed else "All done."
        definitions, _ = SCRIPT.read_text(encoding="utf-8").split("\ncheck_power_limit\n", 1)
        records = "\n".join([stale, *trace[:3], noise, *trace[3:]])
        # Isolate the existing output redirection and replace every guest operation.
        definitions = definitions.replace("/tmp/smi.o", "./smi.o")
        with tempfile.TemporaryDirectory() as work:
            out = subprocess.run(
                ["sh", "-s"],
                input=f"""
dmesg() {{ :; }}
{env}
{definitions}
SMI=$(command -v sh)
RUN() {{
    printf '%s\\n' "$*" >> calls
    for a in "$@"; do
        case $a in NVREC_OUT=*) printf '%s\\n' 'NVREC1 pid=1 seq=1' 'NVREC1 pid=1 seq=2' > "${{a#NVREC_OUT=}}";; esac
    done
    case " $* " in
        *" --query-gpu=mig.mode."*) printf '%s\\n' 'Enabled, Enabled';;
        *" -lgip "*) printf '%s\\n' '0 MIG 1g.24gb 14 4/4';;
        *" -cgi "*" -C "*)
            : > created
            if [ {rc} -ne 0 ]; then return {rc}; fi
            printf '%s\\n' 'Successfully created compute instance ID  0';;
        *" -cgi "*) : > gi_only; printf '%s\\n' 'Successfully created GPU instance ID  3';;
        *" -dgi "*)
            if [ -f gi_only ] && [ ! -f gi_only_deleted ]; then
                : > gi_only_deleted
                if [ {gi_only_delete_rc} -ne 0 ]; then return {gi_only_delete_rc}; fi
                printf '%s\\n' '{delete_out}'
            fi;;
    esac
}}
dmesg() {{
    printf '%s\\n' '{stale}'
    if [ -f gi_only ]; then printf '%s\\n' '{gi_create}'; fi
    if [ -f gi_only_deleted ]; then printf '%s\\n' '{gi_delete}'; fi
    if [ -f created ]; then
        cat <<'DMESG_FIXTURE'
{records}
DMESG_FIXTURE
    fi
}}
check_mig
""",
                cwd=work,
                text=True,
                capture_output=True,
            )
            self.calls = Path(work, "calls").read_text(encoding="utf-8").splitlines()
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        self.lines = lines
        self.assertEqual(
            [line for line in lines if line.startswith("MIG_TRACE [")],
            [f"MIG_TRACE {line}" for line in [gi_create, gi_delete, *trace]],
        )
        phases = [("gi-only-create", 0), ("gi-only-delete", gi_only_delete_rc)]
        if gi_only_delete_rc == 0 and gi_only_delete_confirmed:
            phases.extend([("gi-ci-create", rc), ("ci-delete", 0), ("gi-delete", 0), ("mode-off", 0)])
        self.assertEqual(
            [line for line in lines if line.startswith("MIG_TRACE phase ")],
            [f"MIG_TRACE phase {phase} {stamp}" for phase, code in phases for stamp in ("begin", f"rc={code}")],
        )
        result, = [line.removeprefix("EXTRA_JSON ") for line in lines if line.startswith("EXTRA_JSON ")]
        return json.loads(result)

    def test_boot_mig_lines_are_dumped_before_the_mig_phases(self):
        # HW-MIG13 printed none of the first-open lines: the phase filter skips them, the final tail cut them.
        boot = [
            "[   20.000001] nvidia_rs 0000:01:00.0: ga10x: mig FB regions (count, internal floor, client last, FB length) 1 17b0a00000 17b09fffff 17e5f00000",
            "[   20.000002] nvidia_rs 0000:01:00.0: ga10x: mig our ranges: kernel pool (base, bytes), display instmem (base, bytes) 17b0a00000 20000000 0 0",
            "[   20.000003] nvidia_rs 0000:01:00.0: ga10x: mig partitionable mem (start, end, status) 0 17b09fffff 0 0",
            "[   20.000004] nvidia_rs 0000:01:00.0: ga10x: mig partitionable mem OVERLAP (what: 1 pool 2 PD1 3 PD0 4 PT 5 display 6 BAR1 root, base, bytes, range end) 1 17b0a00000 20000000 17d0a5ffff",
        ]
        noise = [
            "[   20.000005] nvidia_rs 0000:01:00.0: ga10x: runlists COPY0, COPY1, COPY4; copy engines not exposed (mask) 9 a d 0",
            "[   20.000006] nvidia_rs: rt RM_CONTROL cmd=0x20800174 status=0x65 size=392",
        ]
        text = SCRIPT.read_text(encoding="utf-8")
        definitions, top = text.split("\ncheck_power_limit\n", 1)
        self.assertLess(top.index("\nmig_boot_lines\n"), top.index("\ncheck_mig\n"))
        fixture = "\n".join([noise[0], *boot[:2], noise[1], *boot[2:]])
        out = subprocess.run(
            ["sh", "-s"],
            input=f"{definitions}\ndmesg() {{\ncat <<'DMESG_FIXTURE'\n{fixture}\nDMESG_FIXTURE\n}}\nmig_boot_lines\n",
            text=True,
            capture_output=True,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.splitlines(), [f"MIG_BOOT {line}" for line in boot])

    def test_create_trace_keeps_gi_and_ci_rpc_order_after_watermark(self):
        # Includes the timeout and ioctl line forms from the round 7 failure.
        trace = [
            "[  100.000004] nvidia_rs: ga10x: mig set-partitions (admin, config, user st, kcmd) 1 1 1b 20800aa5",
            "[  100.000005] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c 20800aa5 0 1",
            "[  100.000006] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c 20800a53 0 1",
            "[  100.000007] nvidia_rs: ga10x: mig gi cap (gpu, swizz, minor, present) 0 3 1e 1",
            "[  100.000008] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 67 c637 0 1",
            "[  110.000006] nvidia_rs 0000:01:00.0: ga10x: rpc timeout (fn, seq, cmdq r|w, msgq r|w) 4c 57b 200000002 1c0000001c",
            "[  110.000007] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c c6370101 ffffff92 1",
            "[  110.000008] nvidia_rs: rt RM_CONTROL cmd=0xc6370101 status=0x65 size=460",
        ]
        result = self.replay_create(trace, 6)
        self.assertEqual(result["mig_cgi_rc"], 6)
        self.assertFalse(result["passed"])

    def test_failed_gi_only_delete_skips_ci_create(self):
        result = self.replay_create([], 0, gi_only_delete_rc=124)
        self.assertEqual(result["mig_gi_only_delete_rc"], 124)
        self.assertFalse(result["passed"])

    def test_zero_exit_without_gi_delete_confirmation_skips_ci_create(self):
        result = self.replay_create([], 0, gi_only_delete_confirmed=False)
        self.assertEqual(result["mig_gi_only_delete_rc"], 0)
        self.assertFalse(result["passed"])

    def test_nvrec_records_only_the_ci_create_between_markers(self):
        for env in ("NVREC=1", "set -- nvrec"):
            with self.subTest(env=env):
                result = self.replay_create([], 0, env=f"{env}\nNVREC_SO=./rec.so\nNVREC_DIR=.\n: > rec.so")
                self.assertTrue(result["passed"])
                preloaded = [c for c in self.calls if "LD_PRELOAD=" in c]
                self.assertEqual(len(preloaded), 1, self.calls)
                self.assertIn("env LD_PRELOAD=./rec.so NVREC_OUT=./nvrec.gi-ci-create ", preloaded[0])
                self.assertTrue(preloaded[0].endswith(" mig -i 0 -cgi 14 -C"), preloaded[0])
                begin = self.lines.index("MIG_TRACE phase gi-ci-create begin")
                end = self.lines.index("MIG_TRACE phase gi-ci-create rc=0")
                self.assertEqual(
                    [line for line in self.lines[begin:end] if line.startswith("NVREC")],
                    [
                        "NVREC_BEGIN gi-ci-create",
                        "NVREC gi-ci-create NVREC1 pid=1 seq=1",
                        "NVREC gi-ci-create NVREC1 pid=1 seq=2",
                        "NVREC_END gi-ci-create lines=2",
                    ],
                )

    def test_nvrec_without_the_shim_runs_unrecorded_and_says_so(self):
        result = self.replay_create([], 0, env="NVREC=1\nNVREC_SO=./absent.so\nNVREC_DIR=.")
        self.assertTrue(result["passed"])
        self.assertFalse([c for c in self.calls if "LD_PRELOAD=" in c])
        self.assertIn("NVREC_ERR gi-ci-create missing ./absent.so", self.lines)

    def test_default_run_has_no_recorder(self):
        self.replay_create([], 0)
        self.assertFalse([c for c in self.calls if "LD_PRELOAD=" in c or "NVREC" in c])
        self.assertFalse([line for line in self.lines if line.startswith("NVREC")])

    def test_successful_run_emits_mig9_acceptance_lines(self):
        trace = [
            "[  100.000004] nvidia_rs: ga10x: mig host gr size discovery",
            "[  100.000005] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c 20800aa5 0 1",
            "[  100.000006] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 67 c637 0 1",
            "[  100.000007] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c 20800a53 0 1",
            "[  100.000008] nvidia_rs: ga10x: mig gi cap (gpu, swizz, minor, present) 0 3 1e 1",
            "[  100.000009] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 67 c637 0 1",
            "[  100.000010] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c c6370101 0 1",
            "[  100.000011] nvidia_rs: ga10x: mig subscription (cmd, status) c6370101 0 0 0",
            "[  100.000012] nvidia_rs: ga10x: mig ci cap (swizz, ci, minor, present) 3 0 1f 1",
        ]
        self.assertEqual(
            self.replay_create(trace, 0),
            {
                "check": "mig",
                "passed": True,
                "profile_id": "14",
                "mig_en_rc": 0,
                "mig_lgip_rc": 0,
                "mig_gi_only_create_rc": 0,
                "mig_gi_only_delete_rc": 0,
                "mig_cgi_rc": 0,
                "mig_dci_rc": 0,
                "mig_dgi_rc": 0,
                "mig_off_rc": 0,
                "state": "Enabled, Enabled",
            },
        )


if __name__ == "__main__":
    unittest.main()
