import json
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "gpu-trials/tools/gb202/gb202_extra.sh"


class Gb202MigTraceTests(unittest.TestCase):
    def replay_create(self, trace, rc):
        stale = "[  100.000001] nvidia_rs: rt RM_CONTROL cmd=0x20800174 status=0x65 size=392"
        noise = "[  100.000004] nvidia_rs: rt RM_CONTROL cmd=0x20800175 status=0x1b size=1864"
        later = "[  111.000000] nvidia_rs: rt RM_ALLOC class=0xc638 status=0x1b"
        definitions, _ = SCRIPT.read_text(encoding="utf-8").split("\ncheck_power_limit\n", 1)
        records = "\n".join([stale, *trace[:3], noise, *trace[3:]])
        # Isolate the existing output redirection and replace every guest operation.
        definitions = definitions.replace("/tmp/smi.o", "./smi.o")
        with tempfile.TemporaryDirectory() as work:
            out = subprocess.run(
                ["sh", "-s"],
                input=f"""
dmesg() {{ :; }}
{definitions}
SMI=$(command -v sh)
RUN() {{
    case " $* " in
        *" --query-gpu=mig.mode."*) printf '%s\\n' 'Enabled, Enabled';;
        *" -lgip "*) printf '%s\\n' '0 MIG 1g.24gb 14 4/4';;
        *" -cgi "*) : > created; return {rc};;
        *" -lgi "*) : > listed; printf '%s\\n' 'MIG';;
        *" -lci "*) printf '%s\\n' 'MIG';;
    esac
}}
dmesg() {{
    if [ -f created ]; then
        cat <<'DMESG_FIXTURE'
{records}
DMESG_FIXTURE
    else
        printf '%s\\n' '{stale}'
    fi
    if [ -f listed ]; then printf '%s\\n' '{later}'; fi
}}
check_mig
""",
                cwd=work,
                text=True,
                capture_output=True,
            )
        self.assertEqual(out.returncode, 0, out.stderr)
        lines = out.stdout.splitlines()
        self.assertEqual(
            [line for line in lines if line.startswith("MIG_TRACE ")],
            [f"MIG_TRACE {line}" for line in trace],
        )
        result, = [line.removeprefix("EXTRA_JSON ") for line in lines if line.startswith("EXTRA_JSON ")]
        return json.loads(result)

    def test_create_trace_keeps_gi_and_ci_rpc_order_after_watermark(self):
        # Includes the timeout and ioctl line forms from the round 7 failure.
        trace = [
            "[  100.000002] nvidia_rs: ga10x: mig set-partitions (admin, config, user st, kcmd) 1 1 1b 20800aa5",
            "[  100.000003] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c 20800aa5 0 1",
            "[  100.000004] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c 20800a53 0 1",
            "[  100.000005] nvidia_rs: ga10x: mig gi cap (gpu, swizz, minor, present) 0 3 1e 1",
            "[  100.000006] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 67 c637 0 1",
            "[  110.000006] nvidia_rs 0000:01:00.0: ga10x: rpc timeout (fn, seq, cmdq r|w, msgq r|w) 4c 57b 200000002 1c0000001c",
            "[  110.000007] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c c6370101 ffffff92 1",
            "[  110.000008] nvidia_rs: rt RM_CONTROL cmd=0xc6370101 status=0x65 size=460",
        ]
        result = self.replay_create(trace, 6)
        self.assertEqual(result["mig_cgi_rc"], 6)
        self.assertFalse(result["passed"])

    def test_successful_run_emits_mig9_acceptance_lines(self):
        trace = [
            "[  100.000002] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c 20800aa5 0 1",
            "[  100.000003] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 67 c637 0 1",
            "[  100.000004] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c 20800a53 0 1",
            "[  100.000005] nvidia_rs: ga10x: mig gi cap (gpu, swizz, minor, present) 0 3 1e 1",
            "[  100.000006] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 67 c637 0 1",
            "[  100.000007] nvidia_rs 0000:01:00.0: ga10x: rt GSP_MIG_RPC (fn, id, result, published) 4c c6370101 0 1",
            "[  100.000008] nvidia_rs: ga10x: mig subscription (cmd, status) c6370101 0 0 0",
            "[  100.000009] nvidia_rs: ga10x: mig ci cap (swizz, ci, minor, present) 3 0 1f 1",
        ]
        self.assertEqual(
            self.replay_create(trace, 0),
            {
                "check": "mig",
                "passed": True,
                "profile_id": "14",
                "mig_en_rc": 0,
                "mig_lgip_rc": 0,
                "mig_cgi_rc": 0,
                "mig_dci_rc": 0,
                "mig_dgi_rc": 0,
                "mig_off_rc": 0,
                "state": "Enabled, Enabled",
            },
        )


if __name__ == "__main__":
    unittest.main()
