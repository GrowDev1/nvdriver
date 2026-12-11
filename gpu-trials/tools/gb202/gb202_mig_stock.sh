#!/bin/sh
# Stock 580.178.04 MIG baseline in the VFIO guest: the same nvidia-smi steps as gb202_extra.sh check_mig, no launcher.
# NVREC=1, or the argument "nvrec" (run_guest.sh can append arguments but not set env), runs the cgi step
# under the ioctl recorder $NVREC_SO and prints its record between NVREC_BEGIN and NVREC_END.
REPO=${REPO:-/repo}
SMI=$REPO/target/u580/nvidia-smi
export LD_LIBRARY_PATH=$REPO/target/u580:${LD_LIBRARY_PATH:-}
[ "${1:-}" = nvrec ] && NVREC=1
NVREC_SO=${NVREC_SO:-$REPO/target/ioctl_rec.so}
NVREC_DIR=${NVREC_DIR:-/tmp}
# Console printk lines must not split the long record lines.
[ "${NVREC:-0}" = 1 ] && dmesg -n 1
step() {
  lbl=$1; shift
  rec=""
  if [ "${NVREC:-0}" = 1 ] && [ "$lbl" = cgi ]; then
    if [ -f "$NVREC_SO" ]; then
      rm -f "$NVREC_DIR/nvrec.$lbl"
      # word-split on purpose: no arrays in sh, and the paths have no spaces
      rec="env LD_PRELOAD=$NVREC_SO NVREC_OUT=$NVREC_DIR/nvrec.$lbl"
    else
      echo "NVREC_ERR $lbl missing $NVREC_SO"
    fi
  fi
  timeout 120 $rec "$SMI" "$@" > /tmp/s.o 2>&1; rc=$?; sed "s/^/SMI_OUT $lbl /" /tmp/s.o
  if [ -n "$rec" ]; then
    echo "NVREC_BEGIN $lbl"
    sed "s/^/NVREC $lbl /" "$NVREC_DIR/nvrec.$lbl" 2>/dev/null
    echo "NVREC_END $lbl lines=$(cat "$NVREC_DIR/nvrec.$lbl" 2>/dev/null | wc -l)"
  fi
  echo "STOCK_MIG $lbl rc=$rc"; return $rc
}
step pre_dci mig -i 0 -dci; step pre_dgi mig -i 0 -dgi; step pre_off -i 0 -mig 0
step en -i 0 -mig 1
step mode -i 0 --query-gpu=mig.mode.current,mig.mode.pending --format=csv,noheader
grep -q "Enabled, Enabled" /tmp/s.o || { step reset --gpu-reset -i 0; step mode2 -i 0 --query-gpu=mig.mode.current,mig.mode.pending --format=csv,noheader; }
step lgip mig -i 0 -lgip
step gi_only mig -i 0 -cgi 14 && step gi_only_del mig -i 0 -dgi
step cgi mig -i 0 -cgi 14 -C
step lci mig -i 0 -lci
step dci mig -i 0 -dci
step dgi mig -i 0 -dgi
step off -i 0 -mig 0
dmesg | grep -aE "NVRM: Xid|GSP|Oops|BUG:" | tail -20 | sed 's/^/STOCK_DMESG /'
echo STOCK_MIG_DONE
