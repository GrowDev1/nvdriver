#!/bin/sh
# GB202 extra guest checks (nvidia_rs via rmapi namespace launcher). POSIX sh; continues on failure.
REPO=/repo
SMI=$REPO/target/u580/nvidia-smi
OUT=$REPO/target
U580=$REPO/target/u580
export LD_LIBRARY_PATH="$U580:$U580/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/target/sp312:${PYTHONPATH:-}"
G=/dev/nvidia-rs-rmapi-gpu0
L="python3 $REPO/tools/rmapi_namespace_launcher.py --gpu-node 0=$G --bdf 0=0000:01:00.0 --workdir /tmp/ns$$-"
# NVREC=1, or the argument "nvrec" (run_guest.sh can append arguments but not set env), runs the MIG
# gi-ci-create step under the ioctl recorder $NVREC_SO and prints its record between NVREC_BEGIN and NVREC_END.
if [ "${1:-}" = nvrec ]; then
    NVREC=1
fi
NVREC_SO=${NVREC_SO:-$OUT/ioctl_rec.so}
NVREC_DIR=${NVREC_DIR:-/tmp}

dmesg -n 1 2>/dev/null || true
DMESG0=$(dmesg | wc -l | tr -d ' \t')

# $1 and $2 are watt readings ("300.00"). True when the integer watts differ by at most 1.
watts_close() {
    g=${1%%.*}
    e=${2%%.*}
    case $g in
        ''|*[!0-9]*) return 1 ;;
    esac
    case $e in
        ''|*[!0-9]*) return 1 ;;
    esac
    d=$((g - e))
    if [ "$d" -lt 0 ]; then
        d=$((0 - d))
    fi
    [ "$d" -le 1 ]
}

extra_json() {
    printf 'EXTRA_JSON %s\n' "$1"
}

RUN() {
    tag=$1
    shift
    # shellcheck disable=SC2086
    RUNN=$(cat /proc/sys/kernel/random/uuid | cut -c1-8); timeout 120 ${L}${tag}$RUNN -- env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" PYTHONPATH="$PYTHONPATH" "$@"
}

# --- (a) power limit ---
check_power_limit() {
    passed=false
    if [ ! -x "$SMI" ]; then
        extra_json '{"check":"power_limit","passed":false,"error":"missing_nvidia_smi"}'
        return 0
    fi
    Q=$(RUN pwr "$SMI" -i 0 --query-gpu=power.limit,power.default_limit,power.min_limit,power.max_limit,enforced.power.limit --format=csv,noheader,nounits 2>/dev/null) || Q=""
    ORIG=$(printf "%s\n" "$Q" | awk -F, '{
        gsub(/[ \t\r\n]/,"",$1); gsub(/[ \t\r\n]/,"",$2);
        if ($1+0>0) print $1; else print $2
    }')
    DEF=$(printf "%s\n" "$Q" | awk -F, '{gsub(/[ \t\r\n]/,"",$2); print $2}')
    MIN=$(printf "%s\n" "$Q" | awk -F, '{gsub(/[ \t\r\n]/,"",$3); print $3}')
    MAX=$(printf "%s\n" "$Q" | awk -F, '{gsub(/[ \t\r\n]/,"",$4); print $4}')
    ENF0=$(printf "%s\n" "$Q" | awk -F, '{gsub(/[ \t\r\n]/,"",$5); print $5}')
    RESTORE="$ORIG"
    if [ -z "$RESTORE" ] || [ "$RESTORE" = "[N/A]" ]; then
        RESTORE="$DEF"
    fi
    bounds_ok=false
    if awk -v o="$RESTORE" -v m="$MIN" 'BEGIN{exit !(o+0>0 && m+0>0 && m+0<o+0)}' 2>/dev/null; then
        bounds_ok=true
    fi
    pl_min_rc=1
    pl_def_rc=1
    AFTER_MIN=""
    ENF_MIN=""
    AFTER_DEF=""
    if [ "$bounds_ok" = true ]; then
        pl_min_rc=0
        RUN pwr "$SMI" -i 0 -pl "$MIN" >/tmp/smi.o 2>&1 || pl_min_rc=$?; sed "s/^/SMI_OUT pl_min_rc /" /tmp/smi.o
        Q2=$(RUN pwr "$SMI" -i 0 --query-gpu=power.limit,enforced.power.limit --format=csv,noheader,nounits 2>/dev/null) || Q2=""
        AFTER_MIN=$(printf "%s\n" "$Q2" | awk -F, '{gsub(/[ \t\r\n]/,"",$1); print $1}')
        ENF_MIN=$(printf "%s\n" "$Q2" | awk -F, '{gsub(/[ \t\r\n]/,"",$2); print $2}')
        pl_def_rc=0
        RUN pwr "$SMI" -i 0 -pl "$RESTORE" >/tmp/smi.o 2>&1 || pl_def_rc=$?; sed "s/^/SMI_OUT pl_def_rc /" /tmp/smi.o
        Q3=$(RUN pwr "$SMI" -i 0 --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null) || Q3=""
        AFTER_DEF=$(printf "%s\n" "$Q3" | tr -d ' \t\r\n')
    else
        pl_min_rc=9
        pl_def_rc=9
    fi
    min_ok=false
    def_ok=false
    # Integer watts. gawk rejects `-v exp` because exp is a builtin, and the
    # old check hid that fatal with `2>/dev/null`, so min_ok and def_ok stayed
    # false while the driver had already moved 600 -> 300 -> 600.
    if watts_close "$AFTER_MIN" "$MIN"; then
        min_ok=true
    fi
    if watts_close "$AFTER_DEF" "$RESTORE"; then
        def_ok=true
    fi
    if [ "$bounds_ok" = true ] && [ "$pl_min_rc" -eq 0 ] && [ "$min_ok" = true ] && [ "$pl_def_rc" -eq 0 ] && [ "$def_ok" = true ]; then
        passed=true
    fi
    extra_json "$(printf '{"check":"power_limit","passed":%s,"bounds_ok":%s,"min_ok":%s,"def_ok":%s,"orig_w":"%s","default_w":"%s","min_w":"%s","max_w":"%s","enforced_before":"%s","after_min_w":"%s","enforced_after_min":"%s","after_default_w":"%s","pl_min_rc":%s,"pl_default_rc":%s,"raw":"%s"}' \
        "$passed" "$bounds_ok" "$min_ok" "$def_ok" "$ORIG" "$DEF" "$MIN" "$MAX" "$ENF0" "$AFTER_MIN" "$ENF_MIN" "$AFTER_DEF" "$pl_min_rc" "$pl_def_rc" "$(printf "%s" "$Q" | tr '"' "'")")"
    return 0
}

# --- (b) xid recovery ---
check_xid_recovery() {
    PROBE=$OUT/xid_probe.py
    if [ ! -f "$PROBE" ]; then
        extra_json '{"check":"xid_recovery","passed":false,"error":"missing_xid_probe"}'
        return 0
    fi
    BODY=$(RUN xid python3 "$PROBE" 2>>/tmp/probe.e) || BODY=""
    LINE=$(printf "%s\n" "$BODY" | tail -n 1)
    [ -n "$LINE" ] || LINE='{"check":"xid_recovery","passed":false,"error":"empty_output"}'
    extra_json "$LINE"
    return 0
}

# --- (c) NVENC / NVDEC ---
check_codec() {
    libs=""
    for name in libnvidia-encode.so.1 libnvcuvid.so.1 libcuda.so.1 libnvidia-ptxjitcompiler.so.1; do
        for p in "$U580/$name" "$U580/lib/$name"; do
            if [ -e "$p" ]; then
                libs="${libs}${p};"
            fi
        done
    done
    PROBE=""
    for c in "$REPO/gpu-trials/tools/gb202/codec_probe.py" "$OUT/codec_probe.py" "$REPO/.swarm/out/codec_probe.py"; do
        if [ -f "$c" ]; then
            PROBE=$c
            break
        fi
    done
    passed=false
    PROBE_JSON="{}"
    PROBE_RC=127
    PROBE_ERR=""
    : > /tmp/codec.e
    if [ -n "$PROBE" ]; then
        PROBE_RC=0
        BODY=$(RUN cod python3 "$PROBE" 2>>/tmp/codec.e) || PROBE_RC=$?
        PROBE_JSON=$(printf "%s\n" "$BODY" | tail -n 1)
        [ -n "$PROBE_JSON" ] || PROBE_JSON="{}"
        PROBE_ERR=$(tail -c 400 /tmp/codec.e 2>/dev/null | tr '\n\r"' '   ' | tr '\\' '/')
        if printf "%s\n" "$PROBE_JSON" | grep -q '"passed": true\|"passed":true'; then
            passed=true
        fi
        printf 'PROBE_JSON %s\n' "$PROBE_JSON"
        if [ -s /tmp/codec.e ]; then
            sed 's/^/PROBE_ERR /' /tmp/codec.e | head -40
        fi
    else
        PROBE_ERR="missing codec_probe.py (tried $REPO/gpu-trials/tools/gb202/codec_probe.py $OUT/codec_probe.py $REPO/.swarm/out/codec_probe.py)"
        PROBE_JSON='{"error":"missing_codec_probe"}'
        printf 'PROBE_ERR %s\n' "$PROBE_ERR"
        printf 'PROBE_JSON %s\n' "$PROBE_JSON"
    fi
    extra_json "$(printf '{"check":"nvenc_nvdec","passed":%s,"probe_rc":%s,"probe_path":"%s","userspace_libs":"%s","probe_err":"%s","probe":%s}' \
        "$passed" "$PROBE_RC" "$PROBE" "$libs" "$PROBE_ERR" "$PROBE_JSON")"
    return 0
}

# --- (d) MIG ---
# The partitionable-memory, FB-region and OVERLAP lines print once, at first open; the MIG phases never see them.
mig_boot_lines() {
    dmesg | grep -E 'ga10x: (mig|unload)' | sed 's/^/MIG_BOOT /'
}

mig_trace_since() {
    dmesg | LC_ALL=C awk -v since="$1" '
        /^\[[[:space:]]*[0-9]+\.[0-9]+\]/ &&
            substr($0, 2, index($0, "]") - 2) + 0 <= since { next }
        /nvidia_rs.*(rt GSP_MIG_RPC |mig (host |set-partitions|gi cap|ci cap|subscription)|smc alloc|rt RM_ALLOC class=0xc63[78] |rt RM_CONTROL cmd=0x(20800174|c637010[12]) |rpc timeout \(|gmc: rpc timeout \()/ {
            print "MIG_TRACE " $0
        }'
}

mig_step() {
    mig_phase=$1
    mig_label=$2
    shift 2
    mig_stamp=$(dmesg | LC_ALL=C awk '
        /^\[[[:space:]]*[0-9]+\.[0-9]+\]/ { stamp = substr($0, 2, index($0, "]") - 2) + 0 }
        END { printf "%.6f", stamp }')
    printf 'MIG_TRACE phase %s begin\n' "$mig_phase"
    mig_rec=""
    if [ "${NVREC:-0}" = 1 ] && [ "$mig_phase" = gi-ci-create ]; then
        if [ -f "$NVREC_SO" ]; then
            rm -f "$NVREC_DIR/nvrec.$mig_phase"
            mig_rec="env LD_PRELOAD=$NVREC_SO NVREC_OUT=$NVREC_DIR/nvrec.$mig_phase"
        else
            printf 'NVREC_ERR %s missing %s\n' "$mig_phase" "$NVREC_SO"
        fi
    fi
    # shellcheck disable=SC2086
    RUN mig $mig_rec "$SMI" "$@" >/tmp/smi.o 2>&1
    mig_rc=$?
    if [ -n "$mig_rec" ]; then
        printf 'NVREC_BEGIN %s\n' "$mig_phase"
        sed "s/^/NVREC $mig_phase /" "$NVREC_DIR/nvrec.$mig_phase" 2>/dev/null
        printf 'NVREC_END %s lines=%s\n' "$mig_phase" "$(cat "$NVREC_DIR/nvrec.$mig_phase" 2>/dev/null | wc -l | tr -d ' ')"
    fi
    mig_trace_since "$mig_stamp"
    sed "s/^/SMI_OUT $mig_label /" /tmp/smi.o
    printf 'MIG_TRACE phase %s rc=%s\n' "$mig_phase" "$mig_rc"
    return "$mig_rc"
}

check_mig() {
    passed=false
    mig_en_rc=1
    mig_lgip_rc=1
    mig_gi_only_create_rc=1
    mig_gi_only_delete_rc=1
    mig_cgi_rc=1
    mig_dci_rc=1
    mig_dgi_rc=1
    mig_off_rc=1
    prof_id=""
    state=""

    if [ ! -x "$SMI" ]; then
        extra_json '{"check":"mig","passed":false,"error":"missing_nvidia_smi"}'
        return 0
    fi

    cleanup_mig() {
        RUN mig "$SMI" mig -i 0 -dci >/dev/null 2>&1 || true
        RUN mig "$SMI" mig -i 0 -dgi >/dev/null 2>&1 || true
        RUN mig "$SMI" -i 0 -mig 0 >/dev/null 2>&1 || true
    }
    cleanup_mig

    RUN mig "$SMI" -i 0 -mig 1 >/tmp/smi.o 2>&1; mig_en_rc=$?; sed "s/^/SMI_OUT mig_en_rc /" /tmp/smi.o
    EN_M=$(RUN mig "$SMI" -i 0 --query-gpu=mig.mode.current,mig.mode.pending --format=csv,noheader 2>/dev/null) || EN_M=""
    CUR=$(printf "%s\n" "$EN_M" | awk -F, '{gsub(/[ \t\r\n]/,"",$1); print $1}')
    PEND=$(printf "%s\n" "$EN_M" | awk -F, '{gsub(/[ \t\r\n]/,"",$2); print $2}')
    if [ "$CUR" != "Enabled" ] && [ "$PEND" = "Enabled" ]; then
        RUN mig "$SMI" --gpu-reset -i 0 >/dev/null 2>&1 || true
        EN_M=$(RUN mig "$SMI" -i 0 --query-gpu=mig.mode.current,mig.mode.pending --format=csv,noheader 2>/dev/null) || EN_M=""
        CUR=$(printf "%s\n" "$EN_M" | awk -F, '{gsub(/[ \t\r\n]/,"",$1); print $1}')
    fi

    LGIP=$(RUN mig "$SMI" mig -i 0 -lgip 2>/dev/null); mig_lgip_rc=$?
    printf '%s\n' "$LGIP" | sed 's/^/SMI_OUT mig_lgip_rc /'
    prof_id=$(printf "%s\n" "$LGIP" | awk '{gsub(/\|/," "); if($1~/^[0-9]+$/ && $2=="MIG" && $4~/^[0-9]+$/ && $5~/^[1-9][0-9]*\/[0-9]+$/){print $4; exit}}')

    if [ "$CUR" = "Enabled" ] && [ -n "$prof_id" ]; then
        mig_step gi-only-create mig_gi_only_create_rc mig -i 0 -cgi "$prof_id"; mig_gi_only_create_rc=$?
        if [ "$mig_gi_only_create_rc" -eq 0 ] && grep -q '^Successfully created GPU instance ID ' /tmp/smi.o; then
            mig_step gi-only-delete mig_gi_only_delete_rc mig -i 0 -dgi; mig_gi_only_delete_rc=$?
        fi
        ci_ok=false
        if [ "$mig_gi_only_delete_rc" -eq 0 ] && grep -q '^Successfully destroyed GPU instance ID ' /tmp/smi.o; then
            mig_step gi-ci-create mig_cgi_rc mig -i 0 -cgi "$prof_id" -C; mig_cgi_rc=$?
            grep -q '^Successfully created compute instance ID ' /tmp/smi.o && ci_ok=true
            mig_step ci-delete mig_dci_rc mig -i 0 -dci; mig_dci_rc=$?
            mig_step gi-delete mig_dgi_rc mig -i 0 -dgi; mig_dgi_rc=$?
            mig_step mode-off mig_off_rc -i 0 -mig 0; mig_off_rc=$?
        fi
        if [ "$mig_en_rc" -eq 0 ] && [ "$mig_lgip_rc" -eq 0 ] && [ "$mig_cgi_rc" -eq 0 ] && [ "$ci_ok" = true ] && [ "$mig_dci_rc" -eq 0 ] && [ "$mig_dgi_rc" -eq 0 ] && [ "$mig_off_rc" -eq 0 ]; then
            passed=true
        fi
        state="$EN_M"
    else
        state="$EN_M"
    fi

    cleanup_mig
    extra_json "$(printf '{"check":"mig","passed":%s,"profile_id":"%s","mig_en_rc":%s,"mig_lgip_rc":%s,"mig_gi_only_create_rc":%s,"mig_gi_only_delete_rc":%s,"mig_cgi_rc":%s,"mig_dci_rc":%s,"mig_dgi_rc":%s,"mig_off_rc":%s,"state":"%s"}' \
        "$passed" "$prof_id" "$mig_en_rc" "$mig_lgip_rc" "$mig_gi_only_create_rc" "$mig_gi_only_delete_rc" "$mig_cgi_rc" "$mig_dci_rc" "$mig_dgi_rc" "$mig_off_rc" "$(printf "%s" "$state" | tr '"' "'")")"
    return 0
}

check_power_limit
check_xid_recovery
check_codec
mig_boot_lines
check_mig

NEW_DMESG=$(dmesg | tail -n +"$((DMESG0 + 1))" 2>/dev/null) || NEW_DMESG=""
XID_CNT=$(printf "%s\n" "$NEW_DMESG" | grep -c -E 'Xid|Oops' 2>/dev/null) || XID_CNT=0
extra_json "{\"check\":\"dmesg_tail\",\"xid_oops_new_lines\":$XID_CNT}"
[ -f /tmp/probe.e ] && sed "s/^/PROBE_ERR /" /tmp/probe.e | head -40
exit 0