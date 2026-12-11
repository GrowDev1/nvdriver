#!/usr/bin/env python3
"""Run a command in a private mount namespace that presents the Rust driver's
device nodes under the names the unmodified NVIDIA userspace libraries expect.

The original nvidia driver stays loaded and keeps its own nodes. Inside the
namespace the command sees:

  /dev                       a read-only, nodev tmpfs holding only generic nodes
                             (null, zero, ...), /dev/nvidiactl and /dev/nvidia<N>
                             bind-mounted from the Rust nodes, and the
                             /dev/char/195:<minor> symlinks; Rust capability
                             nodes may also use a read-only /dev/nvidia-caps
                             submount
  /proc/driver/nvidia        a staged directory: params (ModifyDeviceFiles: 0)
                             and gpus/<bdf>/
  /sys/module/<m>/initstate  left alone when the host has it, otherwise staged

Why this shape (libcuda.so.580.178.04, addresses are file virtual addresses):

  * With ModifyDeviceFiles != 1 the node helper 0x4457a0 only calls 0x4394b0,
    which accepts any character device under /dev/ whose /dev/char/<maj>:<min>
    symlink exists or can be created (fallback: equal st_ino). No st_rdev
    comparison, no mknod. The caller (0x4961b0..0x4961bf) then skips 0x488850,
    the only place that insists on major 195.
  * The UVM path (0x31cf1a..0x31cf27) calls the same helper WITHOUT a params
    file, so ModifyDeviceFiles defaults to 1 there: a missing /dev/nvidia-uvm is
    created with mknod(<major of nvidia-uvm in /proc/devices>, 0), which would
    be a node of the ORIGINAL driver. /dev is therefore read-only (mknod and
    remove fail) and nodev (a node created anyway cannot be opened), and the
    host /dev is not reachable by path inside the namespace.

Dry run (no mount, no open of a device node, no privileged call):

    rmapi_namespace_launcher.py --dry-run [--json] --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 \\
        --bdf 0=0000:b3:00.0 -- /bin/true

Real mode needs root. It never creates, removes or chmods anything under the
host's /dev, /proc or /sys: every file is staged below --workdir, and every
mount happens after the process has verified that it left the parent's mount
namespace.
"""

import argparse
import ctypes
import dataclasses
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

NVIDIA_MAJOR = 195  # hard-coded in libcuda: mov $0xc3,%edi at 0x4961a4
CTL_MINOR = 255
DEFAULT_CTL_NODE = "/dev/nvidia-rs-rmapi-ctl"
DEFAULT_UVM_NODE = "/dev/nvidia-rs-uvm"
MODPROBE = "/usr/bin/nvidia-modprobe"
PARAMS_PATH = "/proc/driver/nvidia/params"
MODULES = ("nvidia", "nvidia_uvm")
# The four keys libcuda's parser (0x4455e0) reads; used only when the host has
# no params file to copy the full key list from.
FALLBACK_PARAMS = "ModifyDeviceFiles: 1\nDeviceFileUID: 0\nDeviceFileGID: 0\nDeviceFileMode: 438\n"
# Character-device names of the original driver stack in /proc/devices.
ORIGINAL_CHRDEV_NAMES = frozenset({
    "nvidia", "nvidiactl", "nvidia-modeset", "nvidia-uvm", "nvidia-nvlink",
    "nvidia-caps", "nvidia-caps-imex-channels", "nvidia-nvswitch",
})
# Generic nodes a normal process expects; bind-mounted from the host /dev.
GENERIC_NODES = ("null", "zero", "full", "random", "urandom", "tty")
DEV_SYMLINKS = (("fd", "/proc/self/fd"), ("stdin", "/proc/self/fd/0"),
                ("stdout", "/proc/self/fd/1"), ("stderr", "/proc/self/fd/2"),
                ("ptmx", "pts/ptmx"))
STRACE_FILTER = ("trace=stat,newfstatat,mknod,mknodat,symlink,symlinkat,unlink,unlinkat,"
                 "execve,openat,access,faccessat,ioctl")
REPORTED_ENV = ("LD_PRELOAD", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
HOST_PSEUDO_ROOTS = ("/dev", "/proc", "/sys")
# The only mount targets outside the staging directory.
FINAL_MOUNT_TARGETS = frozenset({"/dev", "/proc/driver", "/proc/driver/nvidia",
                                 "/proc/driver/nvidia/capabilities", "/sys/module", MODPROBE})

MOUNT_FLAGS = {"rdonly": 1, "nosuid": 2, "nodev": 4, "noexec": 8, "remount": 32,
               "bind": 4096, "move": 8192, "rec": 16384, "private": 1 << 18}
CLONE_NEWNS = 0x00020000

PLANNED = "planned"
SOURCE_MISSING = "source missing"
SKIPPED = "skipped"

BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


class LauncherError(Exception):
    """A condition under which the launcher refuses to continue."""


@dataclasses.dataclass(frozen=True)
class NodeInfo:
    """Result of stat() on a path; the node is never opened."""
    exists: bool
    is_chr: bool = False
    major: int = 0
    minor: int = 0
    mode: int = 0
    uid: int = 0
    gid: int = 0

    def describe(self) -> str:
        if not self.exists:
            return "missing"
        if not self.is_chr:
            return "not a character device"
        return "char %d:%d mode %04o owner %d:%d" % (self.major, self.minor, self.mode,
                                                      self.uid, self.gid)


@dataclasses.dataclass(frozen=True)
class Config:
    ctl_node: str
    gpu_nodes: Dict[int, str]
    uvm_node: str
    bdfs: Dict[int, str]
    workdir: str
    user: Optional[Tuple[int, int]]
    strace_out: Optional[str]
    command: List[str]


@dataclasses.dataclass(frozen=True)
class HostFacts:
    """Everything the plan depends on, gathered with stat() and text reads only."""
    nodes: Dict[str, NodeInfo]
    params_text: Optional[str]
    proc_driver_nvidia_exists: bool
    proc_driver_entries: List[str]
    module_initstate: Dict[str, Optional[str]]
    sys_module_entries: List[str]
    chrdev_majors: Dict[str, int]
    modprobe_exists: bool
    strace_path: Optional[str]
    env: Dict[str, str]
    # /proc/driver/nvidia/version. nvidia_rs contains "nvdriver" or "clean-room".
    version_text: Optional[str] = None
    # Relative paths under /proc/driver/nvidia, copied only for an nvidia_rs host.
    cap_proc_files: Dict[str, str] = dataclasses.field(default_factory=dict)
    cap_proc_dirs: List[str] = dataclasses.field(default_factory=list)
    # Basenames under /dev/nvidia-caps/.
    cap_nodes: Dict[str, NodeInfo] = dataclasses.field(default_factory=dict)
    cap_mig_minors: str = ""


@dataclasses.dataclass
class Step:
    kind: str
    summary: str
    status: str = PLANNED
    detail: Dict[str, object] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Plan:
    workdir: str
    steps: List[Step]
    problems: List[str]
    warnings: List[str]

    def to_json(self) -> Dict[str, object]:
        return {"workdir": self.workdir, "problems": self.problems, "warnings": self.warnings,
                "steps": [dataclasses.asdict(step) for step in self.steps]}


# ---------------------------------------------------------------------------
# Host inspection (stat and text reads only)
# ---------------------------------------------------------------------------

def stat_node(path: str) -> NodeInfo:
    try:
        st = os.stat(path)
    except OSError:
        return NodeInfo(exists=False)
    return NodeInfo(exists=True, is_chr=stat.S_ISCHR(st.st_mode), major=os.major(st.st_rdev),
                    minor=os.minor(st.st_rdev), mode=stat.S_IMODE(st.st_mode),
                    uid=st.st_uid, gid=st.st_gid)


def read_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="ascii", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def list_dir(path: str) -> List[str]:
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def parse_chrdev_majors(proc_devices: str) -> Dict[str, int]:
    """Return {name: major} for the 'Character devices:' section of /proc/devices."""
    majors: Dict[str, int] = {}
    in_chr = False
    for line in proc_devices.splitlines():
        if line.startswith("Character devices:"):
            in_chr = True
        elif line.startswith("Block devices:"):
            in_chr = False
        elif in_chr and line.strip():
            number, _, name = line.strip().partition(" ")
            if number.isdigit() and name:
                majors[name.strip()] = int(number)
    return majors


def gather_host_facts(config: Config) -> HostFacts:
    paths = [config.ctl_node, config.uvm_node, *config.gpu_nodes.values()]
    paths += ["/dev/" + name for name in GENERIC_NODES]
    initstate = {}
    for module in MODULES:
        text = read_text("/sys/module/%s/initstate" % module)
        initstate[module] = text.strip() if text is not None else None
    version_text = read_text("/proc/driver/nvidia/version")
    cap_proc_files: Dict[str, str] = {}
    cap_proc_dirs: List[str] = []
    cap_nodes: Dict[str, NodeInfo] = {}
    cap_mig_minors = ""
    if rust_driver_version(version_text):
        cap_root = "/proc/driver/nvidia/capabilities"
        if os.path.isdir(cap_root):
            for dirpath, _dirnames, filenames in os.walk(cap_root):
                rel_dir = os.path.relpath(dirpath, "/proc/driver/nvidia").replace("\\", "/")
                cap_proc_dirs.append(rel_dir)
                for filename in filenames:
                    rel = rel_dir + "/" + filename
                    text = read_text(os.path.join(dirpath, filename))
                    if text is not None:
                        cap_proc_files[rel] = text
            cap_mig_minors = read_text("/proc/driver/nvidia-caps/mig-minors") or ""
            for name in list_dir("/dev/nvidia-caps"):
                if name.startswith("nvidia-cap"):
                    cap_nodes[name] = stat_node("/dev/nvidia-caps/" + name)
    return HostFacts(
        nodes={path: stat_node(path) for path in paths},
        params_text=read_text(PARAMS_PATH),
        proc_driver_nvidia_exists=os.path.isdir("/proc/driver/nvidia"),
        proc_driver_entries=list_dir("/proc/driver"),
        module_initstate=initstate,
        sys_module_entries=list_dir("/sys/module"),
        chrdev_majors=parse_chrdev_majors(read_text("/proc/devices") or ""),
        modprobe_exists=os.path.lexists(MODPROBE),
        strace_path=shutil.which("strace"),
        env={name: os.environ[name] for name in REPORTED_ENV if name in os.environ},
        version_text=version_text,
        cap_proc_files=cap_proc_files,
        cap_proc_dirs=cap_proc_dirs,
        cap_nodes=cap_nodes,
        cap_mig_minors=cap_mig_minors,
    )


# ---------------------------------------------------------------------------
# Plan construction (pure: depends only on Config and HostFacts)
# ---------------------------------------------------------------------------

def render_params(host_text: Optional[str]) -> str:
    """Copy the host's key list and values, with ModifyDeviceFiles forced to 0."""
    lines = (host_text if host_text is not None else FALLBACK_PARAMS).splitlines()
    out, seen = [], False
    for line in lines:
        if line.split(":", 1)[0] == "ModifyDeviceFiles":
            line, seen = "ModifyDeviceFiles: 0", True
        out.append(line)
    if not seen:
        out.insert(0, "ModifyDeviceFiles: 0")
    return "\n".join(out) + "\n"


def rust_driver_version(text: Optional[str]) -> bool:
    """True when the host /proc/driver/nvidia/version is nvidia_rs, not stock."""
    if not text:
        return False
    folded = text.lower()
    return "nvdriver" in folded or "clean-room" in folded


def nvidia_rs_owns_caps(facts: HostFacts) -> bool:
    """True only when nvidia_rs published /proc/driver/nvidia/capabilities.

    A rust version string is not enough: on a mixed host nvidia_rs skips the
    nvidia-caps chrdev because stock already owns /proc/driver/nvidia-caps.
    """
    if not rust_driver_version(facts.version_text):
        return False

    def under_capabilities(rel: str) -> bool:
        rel = rel.replace("\\", "/")
        return rel == "capabilities" or rel.startswith("capabilities/")

    return any(under_capabilities(rel) for rel in facts.cap_proc_dirs) or any(
        under_capabilities(rel) for rel in facts.cap_proc_files)


def forbidden_majors(facts: HostFacts) -> List[int]:
    """Majors owned by the original driver stack; no such node may be presented.

    nvidia-caps is exempt only when nvidia_rs published capabilities/. A stock
    nvidia-caps major, including one still present on a mixed host, stays forbidden.
    """
    majors = {NVIDIA_MAJOR}
    own_caps = nvidia_rs_owns_caps(facts)
    majors.update(major for name, major in facts.chrdev_majors.items()
                  if name in ORIGINAL_CHRDEV_NAMES and not (own_caps and name == "nvidia-caps"))
    return sorted(majors)


def user_can_open(node: NodeInfo, user: Tuple[int, int]) -> bool:
    """Whether uid:gid (no supplementary groups) may open the node read-write."""
    uid, gid = user
    if uid == 0:
        return True
    shift = 6 if uid == node.uid else 3 if gid == node.gid else 0
    return (node.mode >> shift) & 6 == 6


def build_command(config: Config) -> List[str]:
    if config.strace_out is None:
        return list(config.command)
    return ["strace", "-f", "-o", config.strace_out, "-e", STRACE_FILTER, "--", *config.command]


def _mount(summary: str, source: Optional[str], target: str, fstype: Optional[str],
           flags: Sequence[str], data: Optional[str] = None) -> Step:
    return Step("mount", summary, detail={"source": source, "target": target, "fstype": fstype,
                                          "flags": list(flags), "data": data})


def _file(path: str, content: str, mode: int, summary: str) -> Step:
    return Step("write_file", summary, detail={"path": path, "mode": mode, "content": content})


def _mkdir(path: str, mode: int = 0o755) -> Step:
    return Step("mkdir", "create directory " + path, detail={"path": path, "mode": mode})


def _symlink(path: str, target: str) -> Step:
    return Step("symlink", "%s -> %s" % (path, target), detail={"path": path, "target": target})


def _cap_node_modes(facts: HostFacts) -> Dict[int, int]:
    # GI/CI files are published after create, but mig-minors already names their
    # future device minors. Only reserve rows for GPUs with a live proc directory.
    modes = {}
    dirs = set(facts.cap_proc_dirs)
    for line in facts.cap_mig_minors.splitlines():
        path, sep, minor = line.partition(" ")
        gpu, _, access = path.partition("/")
        if (sep and access and "capabilities/%s/mig" % gpu in dirs
                and re.fullmatch(r"gi[0-9]+/(?:ci[0-9]+/)?access", access)
                and minor.isdecimal() and int(minor) < 1 << 20):
            modes[int(minor)] = 0o400  # DeviceFileMode of future GI/CI access files.

    for text in facts.cap_proc_files.values():
        fields = {}
        for line in text.splitlines():
            key, _, value = line.partition(":")
            fields[key] = value.strip()
        minor = fields.get("DeviceFileMinor", "")
        mode = fields.get("DeviceFileMode", "")
        if minor.isdecimal() and mode.isdecimal() and int(minor) < 1 << 20 and int(mode) <= 0o777:
            modes[int(minor)] = int(mode)
    return modes


def _cap_dev_steps(stage_dev: str, facts: HostFacts, blocked: Sequence[int]) -> List[Step]:
    """Keep delegated Rust caps nodes and stage any missing ones privately."""
    caps_dir = os.path.join(stage_dev, "nvidia-caps")
    steps = [_mkdir(caps_dir)]
    major = facts.chrdev_majors.get("nvidia-caps")
    existing = {}
    missing = {}
    if major is not None and major not in blocked:
        existing = {name: node for name, node in facts.cap_nodes.items()
                    if node.exists and node.is_chr and node.major == major
                    and name == "nvidia-cap%d" % node.minor}
        missing = {minor: mode for minor, mode in _cap_node_modes(facts).items()
                   if "nvidia-cap%d" % minor not in existing}
    if missing:
        # Unlike /dev, this mount must allow device opens. Seal it before exec
        # so the application cannot create a node with any other major/minor.
        steps.append(_mount("private tmpfs for nvidia_rs capability nodes", "tmpfs",
                            caps_dir, "tmpfs", ["nosuid", "noexec"], "mode=0755"))
        for minor, mode in sorted(missing.items()):
            name = "nvidia-cap%d" % minor
            steps.append(Step(
                "mknod", "stage /dev/nvidia-caps/%s (char %d:%d mode %04o owner 0:0)"
                % (name, major, minor, mode), detail={"path": os.path.join(caps_dir, name),
                                                     "major": major, "minor": minor, "mode": mode}))
    for name, node in sorted(existing.items()):
        rel = os.path.join("nvidia-caps", name)
        steps.extend(_bind_node(stage_dev, rel, "/dev/nvidia-caps/" + name, node,
                                "nvidia_rs capability node"))
    if missing:
        steps.append(_mount("make the private nvidia-caps mount read-only", None, caps_dir, None,
                            ["remount", "bind", "rdonly", "nosuid", "noexec"]))
    if not (existing or missing):
        steps.append(Step(
            "note",
            "no nvidia_rs /dev/nvidia-caps node to present; MIG config stays unavailable "
            "in this namespace (CUDA is unaffected)",
            status=SKIPPED))
    return steps


def _cap_proc_steps(proc_nvidia: str, facts: HostFacts) -> List[Step]:
    """Copy the host capability proc files into the staged /proc/driver/nvidia tree."""
    dirs = set(facts.cap_proc_dirs)
    for rel in facts.cap_proc_files:
        parent = os.path.dirname(rel.replace("\\", "/"))
        while parent and parent != ".":
            dirs.add(parent)
            parent = os.path.dirname(parent)
    steps: List[Step] = []
    for rel in sorted(dirs, key=lambda path: (path.count("/"), path)):
        parts = [part for part in rel.split("/") if part and part != "."]
        if parts:
            steps.append(_mkdir(os.path.join(proc_nvidia, *parts), 0o555))
    for rel, content in sorted(facts.cap_proc_files.items()):
        parts = [part for part in rel.replace("\\", "/").split("/") if part and part != "."]
        steps.append(_file(os.path.join(proc_nvidia, *parts), content, 0o444,
                           "capability file " + rel))
    return steps


def _bind_node(stage_dev: str, name: str, source: str, node: NodeInfo, what: str) -> List[Step]:
    """An empty file in the staged /dev and a bind mount of a host node over it."""
    target = os.path.join(stage_dev, name)
    placeholder = _file(target, "", 0o644, "empty mount point for /dev/" + name)
    mount = _mount("bind %s (%s; %s) as /dev/%s" % (source, what, node.describe(), name),
                   source, target, None, ["bind"])
    if not (node.exists and node.is_chr):
        placeholder.status = mount.status = SOURCE_MISSING
    return [placeholder, mount]


def _cover_steps(parent: str, cover: str, host_entries: Sequence[str],
                 staged_names: Sequence[str]) -> Tuple[List[Step], Step]:
    """Steps that let `cover` replace `parent` while keeping the host's entries.

    Neither procfs nor sysfs allows creating files, so a missing directory can
    only be presented by mounting a prepared directory over its parent. The
    host's parent is bind-mounted at <cover>/.host first, and every host entry
    that is not staged becomes a relative symlink into it. Returns the staging
    steps and the final recursive bind mount (to be executed last).
    """
    host_dir = os.path.join(cover, ".host")
    names = [name for name in host_entries if name not in staged_names]
    staging = [
        _mkdir(cover),
        _mkdir(host_dir),
        _mount("keep the host's %s reachable below the cover" % parent, parent, host_dir, None,
               ["bind"]),
        Step("symlink_farm", "%d symlinks %s/<entry> -> .host/<entry>" % (len(names), cover),
             detail={"directory": cover, "target_prefix": ".host/", "names": names}),
    ]
    final = _mount("cover %s with the staged directory (host entries appear as symlinks into "
                   "%s/.host; entries created later on the host do not appear)" % (parent, parent),
                   cover, parent, None, ["bind", "rec"])
    return staging, final


def build_plan(config: Config, facts: HostFacts) -> Plan:
    steps: List[Step] = []
    final_mounts: List[Step] = []
    problems: List[str] = []
    warnings: List[str] = []
    workdir = config.workdir
    stage_dev = os.path.join(workdir, "dev")
    blocked = forbidden_majors(facts)

    def check_source(path: str, what: str, required: bool) -> NodeInfo:
        node = facts.nodes[path]
        if not node.exists:
            if required:
                problems.append("%s %s does not exist" % (what, path))
        elif not node.is_chr:
            problems.append("%s %s is not a character device" % (what, path))
        elif node.major in blocked:
            problems.append("%s %s has major %d, which belongs to the original driver; "
                            "refusing to present it" % (what, path, node.major))
        elif config.user is not None and not user_can_open(node, config.user):
            problems.append("%s %s (%s) cannot be opened read-write by %d:%d; the Rust driver "
                            "must create it with a matching owner, group or mode (the launcher "
                            "never changes host nodes)" % ((what, path, node.describe())
                                                           + config.user))
        return node

    steps.append(Step("namespace", "unshare(CLONE_NEWNS); abort unless /proc/self/ns/mnt differs "
                      "from its value before the call and from the parent process's"))
    steps.append(_mount("make every mount private so nothing propagates to the host", None, "/",
                        None, ["rec", "private"]))

    # --- /dev -------------------------------------------------------------
    steps.append(_mkdir(stage_dev))
    steps.append(_mount("fresh tmpfs for the namespace's /dev; nodev: a device node created "
                        "in it cannot be opened", "tmpfs", stage_dev, "tmpfs",
                        ["nosuid", "nodev", "noexec"], "mode=0755,size=1024k"))
    for name in GENERIC_NODES:
        source = "/dev/" + name
        steps.extend(_bind_node(stage_dev, name, source, facts.nodes[source], "generic node"))
    for name, target in DEV_SYMLINKS:
        steps.append(_symlink(os.path.join(stage_dev, name), target))
    steps.append(_mkdir(os.path.join(stage_dev, "pts")))
    steps.append(_mount("host pseudo-terminals", "/dev/pts", os.path.join(stage_dev, "pts"),
                        None, ["bind"]))
    steps.append(_mkdir(os.path.join(stage_dev, "shm")))
    steps.append(_mount("private, writable /dev/shm", "tmpfs", os.path.join(stage_dev, "shm"),
                        "tmpfs", ["nosuid", "nodev"], "mode=1777"))

    ctl = check_source(config.ctl_node, "control node", required=True)
    steps.extend(_bind_node(stage_dev, "nvidiactl", config.ctl_node, ctl, "Rust control node"))
    presented = {"nvidiactl": CTL_MINOR}
    for minor, path in sorted(config.gpu_nodes.items()):
        node = check_source(path, "GPU node %d" % minor, required=True)
        steps.extend(_bind_node(stage_dev, "nvidia%d" % minor, path, node, "Rust GPU node"))
        presented["nvidia%d" % minor] = minor

    uvm = check_source(config.uvm_node, "UVM node", required=False)
    if uvm.exists:
        steps.extend(_bind_node(stage_dev, "nvidia-uvm", config.uvm_node, uvm, "Rust UVM node"))
    else:
        steps.append(Step(
            "note", "/dev/nvidia-uvm is not presented: %s does not exist. libcuda's UVM setup "
            "(0x31cf1a..0x31cf27) then tries mknod(/dev/nvidia-uvm, <major of nvidia-uvm in "
            "/proc/devices>:0), which fails on the read-only /dev; its open fails with ENOENT "
            "and CUDA initialisation is expected to fail (error code not established)."
            % config.uvm_node, status=SKIPPED))

    if nvidia_rs_owns_caps(facts):
        steps.extend(_cap_dev_steps(stage_dev, facts, blocked))

    steps.append(_mkdir(os.path.join(stage_dev, "char")))
    for name, minor in presented.items():
        steps.append(_symlink(os.path.join(stage_dev, "char", "%d:%d" % (NVIDIA_MAJOR, minor)),
                              "../" + name))
    steps.append(_mount("make the staged /dev read-only: mknod, remove and chmod fail in it",
                        None, stage_dev, None,
                        ["remount", "bind", "rdonly", "nosuid", "nodev", "noexec"]))

    # --- /proc/driver/nvidia ------------------------------------------------
    if facts.proc_driver_nvidia_exists:
        proc_nvidia = os.path.join(workdir, "proc-driver-nvidia")
        if rust_driver_version(facts.version_text):
            cover_summary = ("cover /proc/driver/nvidia (params, gpus/, and the host "
                             "capability files)")
        else:
            cover_summary = ("cover /proc/driver/nvidia (hides the original's files, "
                             "including capabilities/)")
        final_mounts.append(_mount(cover_summary, proc_nvidia, "/proc/driver/nvidia",
                                   None, ["bind"]))
    else:
        cover = os.path.join(workdir, "proc-driver")
        proc_nvidia = os.path.join(cover, "nvidia")
        staging, final = _cover_steps("/proc/driver", cover, facts.proc_driver_entries,
                                      ["nvidia"])
        steps.extend(staging)
        final_mounts.append(final)
    steps.append(_mkdir(proc_nvidia))
    host_note = "copied from the host" if facts.params_text is not None else \
        "host file missing: only the four keys libcuda reads"
    steps.append(_file(os.path.join(proc_nvidia, "params"), render_params(facts.params_text),
                       0o444, "params with ModifyDeviceFiles: 0 (key list %s)" % host_note))
    steps.append(_mkdir(os.path.join(proc_nvidia, "gpus")))
    for minor, bdf in sorted(config.bdfs.items()):
        path = os.path.join(proc_nvidia, "gpus", bdf)
        steps.append(Step("mkdir", "create empty directory %s for GPU %d: numa_status stays "
                          "absent (ENOENT, as under the original); no information file"
                          % (path, minor), detail={"path": path, "mode": 0o555}))
    if rust_driver_version(facts.version_text):
        steps.extend(_cap_proc_steps(proc_nvidia, facts))
    # The staged capabilities/ tree is a snapshot. GI and CI access files are
    # created while nvidia-smi is running, so the namespace must see the live
    # directory. Save it before the cover mount, then bind it back on top.
    if nvidia_rs_owns_caps(facts) and facts.proc_driver_nvidia_exists:
        live_caps = os.path.join(workdir, "live-capabilities")
        steps.append(_mkdir(live_caps))
        steps.append(_mount(
            "preserve the live MIG capability tree (gi/ci files appear after this plan is built)",
            "/proc/driver/nvidia/capabilities", live_caps, None, ["bind"]))
        final_mounts.append(_mount(
            "bind the live MIG capability tree over the staged copy",
            live_caps, "/proc/driver/nvidia/capabilities", None, ["bind"]))

    # --- /sys/module/<m>/initstate -------------------------------------------
    missing_modules = [m for m in MODULES if facts.module_initstate.get(m) is None]
    for module in MODULES:
        state = facts.module_initstate.get(module)
        if state is not None:
            steps.append(Step("note", "/sys/module/%s/initstate exists on the host (%r); left "
                              "alone" % (module, state), status=SKIPPED))
            if state != "live":
                warnings.append("/sys/module/%s/initstate reads %r, not 'live'" % (module, state))
    if missing_modules:
        cover = os.path.join(workdir, "sys-module")
        staging, final = _cover_steps("/sys/module", cover, facts.sys_module_entries,
                                      missing_modules)
        steps.extend(staging)
        for module in missing_modules:
            steps.append(_mkdir(os.path.join(cover, module)))
            steps.append(_file(os.path.join(cover, module, "initstate"), "live\n", 0o444,
                               "initstate for the absent module " + module))
        final_mounts.append(final)

    # --- nvidia-modprobe ------------------------------------------------------
    if facts.modprobe_exists:
        mask = os.path.join(workdir, "nvidia-modprobe-mask")
        steps.append(_file(mask, "", 0o644, "non-executable file to mask nvidia-modprobe"))
        final_mounts.append(_mount("mask %s so the libraries cannot run it (it would load "
                                   "modules and create nodes of the original driver)" % MODPROBE,
                                   mask, MODPROBE, None, ["bind"]))
    else:
        steps.append(Step("note", "%s does not exist; nothing to mask" % MODPROBE,
                          status=SKIPPED))

    steps.extend(final_mounts)
    steps.append(_mount("replace /dev; the host's /dev is no longer reachable by path",
                        stage_dev, "/dev", None, ["move"]))
    steps.append(Step("verify_dev", "stat every entry of /dev and /dev/char (no open): abort if "
                      "any has a major of the original driver, or if /dev/nvidiactl is not the "
                      "Rust control node",
                      detail={"forbidden_majors": blocked,
                              "ctl_rdev": [ctl.major, ctl.minor] if ctl.exists else None}))

    # --- environment, privileges, exec -----------------------------------------
    steps.append(Step("environment", "environment is inherited unchanged; the launcher sets no "
                      "variable", detail={"reported": dict(facts.env)}))
    if "LD_PRELOAD" in facts.env:
        warnings.append("LD_PRELOAD is set in the inherited environment; the run then does not "
                        "show unmodified library behaviour")
    if config.user is not None:
        uid, gid = config.user
        steps.append(Step("drop_privileges", "setgroups([%d]), setgid(%d), setuid(%d)"
                          % (gid, gid, uid), detail={"uid": uid, "gid": gid}))
    if config.strace_out is not None and facts.strace_path is None:
        problems.append("--strace-out given but strace is not in PATH")
    if not facts.params_text:
        warnings.append("host %s is not readable; using the four-key fallback" % PARAMS_PATH)
    command = build_command(config)
    steps.append(Step("exec", "execvp " + " ".join(command), detail={"argv": command}))
    return Plan(workdir=workdir, steps=steps, problems=problems, warnings=warnings)


def render_text(plan: Plan, dry_run: bool) -> str:
    lines = ["Mode: %s" % ("dry run (nothing is mounted, no device node is opened)" if dry_run
                           else "real"),
             "Staging directory: %s" % plan.workdir, ""]
    for index, step in enumerate(plan.steps, 1):
        lines.append("%2d. [%s] %s: %s" % (index, step.status, step.kind, step.summary))
        detail = step.detail
        if step.kind == "mount":
            lines.append("      mount(source=%s, target=%s, fstype=%s, flags=%s, data=%s)" % (
                detail["source"], detail["target"], detail["fstype"],
                "|".join(detail["flags"]), detail["data"]))
        elif step.kind == "write_file":
            content = str(detail["content"])
            shown = repr(content) if len(content) <= 40 else "%d lines" % content.count("\n")
            lines.append("      %s mode %04o content %s" % (detail["path"], detail["mode"], shown))
        elif step.kind == "environment":
            for name, value in sorted(dict(detail["reported"]).items()):
                lines.append("      inherited %s=%s" % (name, value))
    for title, items in (("Warnings", plan.warnings), ("Problems (real mode refuses)",
                                                       plan.problems)):
        if items:
            lines += ["", title + ":"] + ["  - " + item for item in items]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Real mode
# ---------------------------------------------------------------------------

def is_under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def check_stage_path(path: str, workdir: str) -> None:
    """Refuse any file operation that is not strictly below the staging directory."""
    if os.path.normpath(path) != path or not is_under(path, workdir) or path == workdir:
        raise LauncherError("refusing file operation outside the staging directory: " + path)


def check_mount_target(target: str, workdir: str) -> None:
    if os.path.normpath(target) != target:
        raise LauncherError("refusing mount on a non-normalised path: " + target)
    if target != "/" and target not in FINAL_MOUNT_TARGETS and not is_under(target, workdir):
        raise LauncherError("refusing mount on an unplanned target: " + target)


class Executor:
    """Applies a plan. Mounts are possible only after the namespace check passed."""

    def __init__(self, plan: Plan):
        self.plan = plan
        self.workdir = plan.workdir
        self.in_private_namespace = False
        self.libc = ctypes.CDLL(None, use_errno=True)

    def run(self) -> None:
        for step in self.plan.steps:
            if step.status == PLANNED:
                getattr(self, "do_" + step.kind)(step.detail)

    def do_namespace(self, _detail: Dict[str, object]) -> None:
        before = os.readlink("/proc/self/ns/mnt")
        try:
            parent = os.readlink("/proc/%d/ns/mnt" % os.getppid())
        except OSError:
            # The spawning process can already be gone or invisible when the
            # launcher is started through a container-runtime or supervisor
            # chain (e.g. `incus exec`/`docker exec`, systemd wrappers):
            # getppid() may report pid 0 or a pid without a /proc entry.
            # This comparison only proves that unshare() below created a new
            # namespace, so the namespace's init is a safe stand-in for the
            # original mount namespace.
            try:
                parent = os.readlink("/proc/1/ns/mnt")
            except OSError:
                # Another user's namespace links can also be unreadable
                # (hidepid / ptrace checks): degrade to the self-comparison,
                # which alone still proves that unshare() took effect.
                parent = before
        if self.libc.unshare(CLONE_NEWNS) != 0:
            raise LauncherError("unshare(CLONE_NEWNS): " + os.strerror(ctypes.get_errno()))
        now = os.readlink("/proc/self/ns/mnt")
        if now in (before, parent):
            raise LauncherError("still in the original mount namespace (%s); aborting before "
                                "any mount" % now)
        self.in_private_namespace = True

    def do_mount(self, detail: Dict[str, object]) -> None:
        if not self.in_private_namespace:
            raise LauncherError("mount requested before the namespace check; aborting")
        target = str(detail["target"])
        check_mount_target(target, self.workdir)
        flags = 0
        for name in detail["flags"]:
            flags |= MOUNT_FLAGS[name]
        source, fstype, data = (None if detail[key] is None else str(detail[key]).encode()
                                for key in ("source", "fstype", "data"))
        if self.libc.mount(source, target.encode(), fstype, ctypes.c_ulong(flags), data) != 0:
            raise LauncherError("mount on %s failed: %s" % (target,
                                                            os.strerror(ctypes.get_errno())))

    def do_mkdir(self, detail: Dict[str, object]) -> None:
        path = str(detail["path"])
        check_stage_path(path, self.workdir)
        os.mkdir(path)
        os.chmod(path, int(detail["mode"]))

    def do_write_file(self, detail: Dict[str, object]) -> None:
        path = str(detail["path"])
        check_stage_path(path, self.workdir)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as handle:
            handle.write(str(detail["content"]))
            os.fchmod(handle.fileno(), int(detail["mode"]))

    def do_symlink(self, detail: Dict[str, object]) -> None:
        path = str(detail["path"])
        check_stage_path(path, self.workdir)
        os.symlink(str(detail["target"]), path)

    def do_mknod(self, detail: Dict[str, object]) -> None:
        if not self.in_private_namespace:
            raise LauncherError("mknod requested before the namespace check; aborting")
        path = str(detail["path"])
        check_stage_path(path, self.workdir)
        mode = int(detail["mode"])
        os.mknod(path, stat.S_IFCHR | mode, os.makedev(int(detail["major"]), int(detail["minor"])))
        os.chown(path, 0, 0)
        os.chmod(path, mode)

    def do_symlink_farm(self, detail: Dict[str, object]) -> None:
        for name in detail["names"]:
            self.do_symlink({"path": os.path.join(str(detail["directory"]), name),
                             "target": str(detail["target_prefix"]) + name})

    def do_verify_dev(self, detail: Dict[str, object]) -> None:
        forbidden = set(detail["forbidden_majors"])
        entries = ["/dev/" + name for name in os.listdir("/dev")]
        entries += ["/dev/char/" + name for name in os.listdir("/dev/char")]
        if os.path.isdir("/dev/nvidia-caps"):
            entries += ["/dev/nvidia-caps/" + name for name in os.listdir("/dev/nvidia-caps")]
        for path in entries:
            node = stat_node(path)
            if node.exists and node.is_chr and node.major in forbidden:
                raise LauncherError("%s is a node of the original driver (%d:%d); aborting"
                                    % (path, node.major, node.minor))
        ctl = stat_node("/dev/nvidiactl")
        if [ctl.major, ctl.minor] != detail["ctl_rdev"] or not ctl.is_chr:
            raise LauncherError("/dev/nvidiactl is not the Rust control node (%s); aborting"
                                % ctl.describe())

    def do_environment(self, _detail: Dict[str, object]) -> None:
        pass

    def do_drop_privileges(self, detail: Dict[str, object]) -> None:
        uid, gid = int(detail["uid"]), int(detail["gid"])
        os.setgroups([gid])
        os.setgid(gid)
        os.setuid(uid)

    def do_exec(self, detail: Dict[str, object]) -> None:
        argv = [str(arg) for arg in detail["argv"]]
        sys.stdout.flush()
        os.execvp(argv[0], argv)


def run_real(config: Config) -> None:
    if os.path.exists(config.workdir):
        if os.listdir(config.workdir):
            raise LauncherError("--workdir %s is not empty" % config.workdir)
    else:
        os.mkdir(config.workdir, 0o700)
    plan = build_plan(config, gather_host_facts(config))
    sys.stderr.write(render_text(plan, dry_run=False))
    if plan.problems:
        raise LauncherError("refusing to run: " + "; ".join(plan.problems))
    Executor(plan).run()


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_indexed(values: Sequence[str], option: str) -> Dict[int, str]:
    """Parse repeated N=VALUE options; N is a GPU minor number (0..254)."""
    result: Dict[int, str] = {}
    for value in values:
        index, sep, rest = value.partition("=")
        if not sep or not index.isdigit() or not rest or int(index) >= CTL_MINOR:
            raise LauncherError("%s expects N=VALUE with N in 0..254, got %r" % (option, value))
        if int(index) in result:
            raise LauncherError("%s given twice for minor %s" % (option, index))
        result[int(index)] = rest
    return result


def parse_user(value: Optional[str]) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    uid, sep, gid = value.partition(":")
    if not sep or not uid.isdigit() or not gid.isdigit():
        raise LauncherError("--user expects numeric UID:GID, got %r" % value)
    return int(uid), int(gid)


def make_config(args: argparse.Namespace) -> Config:
    gpu_nodes = parse_indexed(args.gpu_node, "--gpu-node")
    if not gpu_nodes and not getattr(args, "allow_no_gpu", False):
        raise LauncherError(
            "at least one --gpu-node N=PATH is required (e.g. "
            "--gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 --bdf 0=0000:01:00.0); "
            "pass --allow-no-gpu to run with only /dev/nvidiactl"
        )
    bdfs = parse_indexed(args.bdf, "--bdf")
    for minor, bdf in bdfs.items():
        if not BDF_RE.match(bdf):
            raise LauncherError("--bdf %d=%s is not a PCI address like 0000:b3:00.0" % (minor, bdf))
        if minor not in gpu_nodes:
            raise LauncherError("--bdf given for minor %d, which has no --gpu-node" % minor)
    if len(set(bdfs.values())) != len(bdfs):
        raise LauncherError("--bdf: the same PCI address is given for two minors")
    for path in [args.ctl_node, args.uvm_node, *gpu_nodes.values()]:
        if not os.path.isabs(path) or os.path.normpath(path) != path:
            raise LauncherError("node path must be absolute and normalised: %r" % path)
    if not args.command:
        raise LauncherError("no command given; put it after --")
    if args.json and not args.dry_run:
        raise LauncherError("--json is only meaningful with --dry-run")
    if args.workdir is not None:
        workdir = os.path.realpath(args.workdir)
    elif args.dry_run:
        workdir = os.path.join(tempfile.gettempdir(), "rmapi-ns-XXXXXXXX")  # not created
    else:
        workdir = os.path.realpath(tempfile.mkdtemp(prefix="rmapi-ns-"))
    if any(is_under(workdir, root) for root in HOST_PSEUDO_ROOTS):
        raise LauncherError("--workdir must not be under /dev, /proc or /sys: " + workdir)
    return Config(ctl_node=args.ctl_node, gpu_nodes=gpu_nodes, uvm_node=args.uvm_node, bdfs=bdfs,
                  workdir=workdir, user=parse_user(args.user), strace_out=args.strace_out,
                  command=list(args.command))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a command in a private mount namespace that presents the Rust driver's "
                    "nodes as /dev/nvidiactl, /dev/nvidia<N> and /dev/nvidia-uvm.")
    parser.add_argument("--ctl-node", default=DEFAULT_CTL_NODE,
                        help="Rust control node (default %(default)s)")
    parser.add_argument("--gpu-node", action="append", default=[], metavar="N=PATH",
                        help="Rust per-GPU node presented as /dev/nvidia<N>; repeatable")
    parser.add_argument("--allow-no-gpu", action="store_true",
                        help="allow running with no --gpu-node (control-node-only testing)")
    parser.add_argument("--uvm-node", default=DEFAULT_UVM_NODE,
                        help="Rust UVM node; optional, skipped when absent (default %(default)s)")
    parser.add_argument("--bdf", action="append", default=[], metavar="N=BDF",
                        help="PCI address of GPU N, for /proc/driver/nvidia/gpus/<bdf>; repeatable")
    parser.add_argument("--workdir", help="empty or new directory for the staged files "
                                          "(default: a fresh temporary directory)")
    parser.add_argument("--user", metavar="UID:GID",
                        help="drop to this numeric uid:gid before exec; the Rust nodes must then "
                             "be openable by it")
    parser.add_argument("--strace-out", metavar="FILE",
                        help="wrap the command in strace -f (node-related syscalls) writing FILE")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and change nothing")
    parser.add_argument("--json", action="store_true", help="with --dry-run: print JSON")
    parser.add_argument("--self-check", action="store_true",
                        help="run the built-in checks of plan construction and exit")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command to run, after --")
    return parser


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(argv)
    if args.self_check:
        self_check()
        print("self-check passed")
        return 0
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    try:
        if not args.dry_run and os.geteuid() != 0:
            raise LauncherError("real mode needs root (mount namespace and mounts); use "
                                "--dry-run to see the plan")
        config = make_config(args)
        if not args.dry_run:
            run_real(config)
            return 1  # not reached: the plan ends in exec
        plan = build_plan(config, gather_host_facts(config))
    except LauncherError as error:
        sys.stderr.write("rmapi_namespace_launcher: %s\n" % error)
        return 2
    if args.json:
        json.dump(dict(plan.to_json(), mode="dry-run"), sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(render_text(plan, dry_run=True))
    return 0


# ---------------------------------------------------------------------------
# Self-check: pure functions only; no mount, no device node is opened
# ---------------------------------------------------------------------------

def self_check() -> None:
    work = "/tmp/rmapi-ns-selfcheck"
    rust = NodeInfo(True, True, 10, 120, 0o600, 0, 0)
    generic = {"/dev/" + name: NodeInfo(True, True, 1, 3, 0o666, 0, 0) for name in GENERIC_NODES}

    def facts(**changes) -> HostFacts:
        base = HostFacts(
            nodes={DEFAULT_CTL_NODE: rust, "/dev/rs-gpu0": rust,
                   DEFAULT_UVM_NODE: NodeInfo(False), **generic},
            params_text="RmLogonRC: 1\nModifyDeviceFiles: 1\nDeviceFileMode: 438\n",
            proc_driver_nvidia_exists=True, proc_driver_entries=["nvidia", "rtc"],
            module_initstate={"nvidia": "live", "nvidia_uvm": "live"},
            sys_module_entries=["kernel", "nvidia", "nvidia_uvm"],
            chrdev_majors={"misc": 10, "nvidia": 195, "nvidia-uvm": 510},
            modprobe_exists=False, strace_path="/usr/bin/strace", env={})
        return dataclasses.replace(base, **changes)

    def config(**changes) -> Config:
        base = Config(ctl_node=DEFAULT_CTL_NODE, gpu_nodes={0: "/dev/rs-gpu0"},
                      uvm_node=DEFAULT_UVM_NODE, bdfs={0: "0000:b3:00.0"}, workdir=work,
                      user=None, strace_out=None, command=["/bin/true"])
        return dataclasses.replace(base, **changes)

    def mounts(plan: Plan) -> List[Dict[str, object]]:
        return [s.detail for s in plan.steps if s.kind == "mount" and s.status == PLANNED]

    # Host like the development machine, Rust nodes present, no UVM node.
    plan = build_plan(config(), facts())
    assert plan.problems == [], plan.problems
    assert plan.steps[0].kind == "namespace" and plan.steps[-1].kind == "exec"
    targets = [m["target"] for m in mounts(plan)]
    assert targets[0] == "/" and targets[-1] == "/dev", targets
    assert "/proc/driver/nvidia" in targets and "/sys/module" not in targets
    for target in targets:
        check_mount_target(str(target), work)
    dev_tmpfs = next(m for m in mounts(plan) if m["target"] == work + "/dev")
    assert "nodev" in dev_tmpfs["flags"] and dev_tmpfs["fstype"] == "tmpfs"
    kinds = [(s.kind, s.detail.get("flags")) for s in plan.steps]
    assert kinds.index(("mount", ["remount", "bind", "rdonly", "nosuid", "nodev", "noexec"])) \
        < kinds.index(("mount", ["move"]))
    links = {s.detail["path"]: s.detail["target"] for s in plan.steps if s.kind == "symlink"}
    assert links[work + "/dev/char/195:255"] == "../nvidiactl"
    assert links[work + "/dev/char/195:0"] == "../nvidia0"
    files = {s.detail["path"]: s.detail["content"] for s in plan.steps if s.kind == "write_file"}
    assert files[work + "/proc-driver-nvidia/params"] == \
        "RmLogonRC: 1\nModifyDeviceFiles: 0\nDeviceFileMode: 438\n"
    for step in plan.steps:
        if step.kind in ("mkdir", "write_file", "symlink"):
            check_stage_path(str(step.detail["path"]), work)
    assert any(s.kind == "note" and "nvidia-uvm is not presented" in s.summary for s in plan.steps)
    assert not any("numa_status" in str(s.detail.get("path", "")) for s in plan.steps)
    json.dumps(plan.to_json())
    render_text(plan, dry_run=True)

    # Rust nodes absent: steps are marked and real mode would refuse.
    missing = dict(facts().nodes, **{DEFAULT_CTL_NODE: NodeInfo(False),
                                     "/dev/rs-gpu0": NodeInfo(False)})
    plan = build_plan(config(), facts(nodes=missing))
    assert len(plan.problems) == 2, plan.problems
    assert sum(s.status == SOURCE_MISSING for s in plan.steps) == 4

    # A node of the original driver is never presented.
    original = dict(facts().nodes, **{DEFAULT_CTL_NODE: NodeInfo(True, True, 195, 255, 0o666)})
    assert "original driver" in build_plan(config(), facts(nodes=original)).problems[0]
    uvm_original = dict(facts().nodes, **{DEFAULT_UVM_NODE: NodeInfo(True, True, 510, 0, 0o666)})
    assert "original driver" in build_plan(config(), facts(nodes=uvm_original)).problems[0]

    # Original driver not loaded: procfs and sysfs parents are covered.
    plan = build_plan(config(), facts(params_text=None, proc_driver_nvidia_exists=False,
                                      module_initstate={"nvidia": None, "nvidia_uvm": None},
                                      sys_module_entries=["kernel"], chrdev_majors={"misc": 10}))
    targets = [m["target"] for m in mounts(plan)]
    assert "/proc/driver" in targets and "/sys/module" in targets
    assert "/proc/driver/nvidia" not in targets
    files = {s.detail["path"]: s.detail["content"] for s in plan.steps if s.kind == "write_file"}
    assert files[work + "/sys-module/nvidia_uvm/initstate"] == "live\n"
    assert files[work + "/proc-driver/nvidia/params"].startswith("ModifyDeviceFiles: 0\n")
    farms = {s.detail["directory"]: s.detail["names"] for s in plan.steps
             if s.kind == "symlink_farm"}
    assert farms == {work + "/proc-driver": ["rtc"], work + "/sys-module": ["kernel"]}

    # Privilege drop, strace wrapper, nvidia-modprobe mask, UVM node present.
    plan = build_plan(config(user=(1000, 1000), strace_out="/tmp/x.strace"),
                      facts(modprobe_exists=True))
    assert len(plan.problems) == 2 and "cannot be opened" in plan.problems[0]
    assert plan.steps[-2].kind == "drop_privileges"
    assert plan.steps[-1].detail["argv"][:4] == ["strace", "-f", "-o", "/tmp/x.strace"]
    assert MODPROBE in [m["target"] for m in mounts(plan)]
    assert user_can_open(NodeInfo(True, True, 10, 1, 0o660, 0, 1000), (1000, 1000))
    assert not user_can_open(NodeInfo(True, True, 10, 1, 0o640, 0, 1000), (1000, 1000))
    with_uvm = dict(facts().nodes, **{DEFAULT_UVM_NODE: rust})
    plan = build_plan(config(), facts(nodes=with_uvm))
    assert work + "/dev/nvidia-uvm" in [m["target"] for m in mounts(plan)]

    # Guards and parsers.
    for bad in ("/dev/null", "/proc/driver/x", work, work + "/../etc", "/tmp/other/file"):
        try:
            check_stage_path(bad, work)
        except LauncherError:
            continue
        raise AssertionError("check_stage_path accepted " + bad)
    for bad in ("/etc", "/dev/shm", "/sys/module/nvidia"):
        try:
            check_mount_target(bad, work)
        except LauncherError:
            continue
        raise AssertionError("check_mount_target accepted " + bad)
    assert parse_indexed(["0=/a", "3=/b"], "--gpu-node") == {0: "/a", 3: "/b"}
    for bad in (["x=/a"], ["255=/a"], ["0"], ["0=/a", "0=/b"]):
        try:
            parse_indexed(bad, "--gpu-node")
        except LauncherError:
            continue
        raise AssertionError("parse_indexed accepted %r" % bad)
    assert parse_user("1000:1000") == (1000, 1000) and parse_user(None) is None
    assert parse_chrdev_majors("Character devices:\n 10 misc\n195 nvidia\n\nBlock devices:\n"
                               "  8 sd\n") == {"misc": 10, "nvidia": 195}
    assert render_params("A: 1\n") == "ModifyDeviceFiles: 0\nA: 1\n"
    assert forbidden_majors(facts()) == [195, 510]

    # nvidia_rs presents its own MIG capability nodes. Mode 0400 stays unopenable
    # by a non-root user, and that is not a plan failure. Stock caps stay hidden.
    rust_version = ("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  "
                    "580.178.04  Release Build  (nvdriver clean-room Rust)\n")
    stock_version = ("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  "
                     "580.178.04  Release Build\n")
    caps_majors = {"misc": 10, "nvidia": 195, "nvidia-uvm": 510, "nvidia-caps": 234}
    config_cap = NodeInfo(True, True, 234, 1, 0o400, 0, 0)
    monitor_cap = NodeInfo(True, True, 234, 2, 0o444, 0, 0)
    cap_files = {"capabilities/mig/config":
                 "DeviceFileMinor: 1\nDeviceFileMode: 256\nDeviceFileModify: 0\n"}
    owned_caps = facts(
        version_text=rust_version, chrdev_majors=caps_majors,
        cap_nodes={"nvidia-cap1": config_cap, "nvidia-cap2": monitor_cap},
        cap_proc_files=cap_files, cap_proc_dirs=["capabilities", "capabilities/mig"])
    plan = build_plan(config(), owned_caps)
    assert plan.problems == [], plan.problems
    assert 234 not in forbidden_majors(owned_caps)
    assert 234 in forbidden_majors(facts(version_text=rust_version, chrdev_majors=caps_majors))
    cap_target = os.path.join(work, "dev", "nvidia-caps", "nvidia-cap1")
    assert any(m["target"] == cap_target for m in mounts(plan)), \
        [m["target"] for m in mounts(plan)]
    assert not user_can_open(config_cap, (1000, 1000))
    cap_file = os.path.join(work, "proc-driver-nvidia", "capabilities", "mig", "config")
    written = {s.detail["path"]: s.detail["content"] for s in plan.steps if s.kind == "write_file"}
    assert written[cap_file].startswith("DeviceFileMinor: 1\n")
    rdonly_at = next(i for i, s in enumerate(plan.steps)
                     if s.kind == "mount" and s.detail.get("flags") ==
                     ["remount", "bind", "rdonly", "nosuid", "nodev", "noexec"])
    cap_at = next(i for i, s in enumerate(plan.steps)
                  if s.kind == "mount" and s.detail.get("target") == cap_target)
    assert cap_at < rdonly_at
    # Live capabilities/: save the real tree before the cover, bind it back after.
    live_save = next(i for i, s in enumerate(plan.steps)
                     if s.kind == "mount"
                     and s.detail.get("source") == "/proc/driver/nvidia/capabilities"
                     and str(s.detail.get("target", "")).endswith("/live-capabilities"))
    cover_at = next(i for i, s in enumerate(plan.steps)
                    if s.kind == "mount" and s.detail.get("target") == "/proc/driver/nvidia"
                    and s.detail.get("source") == work + "/proc-driver-nvidia")
    live_back = next(i for i, s in enumerate(plan.steps)
                     if s.kind == "mount"
                     and s.detail.get("target") == "/proc/driver/nvidia/capabilities"
                     and str(s.detail.get("source", "")).endswith("/live-capabilities"))
    assert live_save < cover_at < live_back

    # GPU 0 exists at plan time, but gi3/access and ci0/access do not yet.
    # An existing node with the right name but wrong rdev cannot stand in for gi3.
    late_caps = dataclasses.replace(
        owned_caps, cap_proc_dirs=[*owned_caps.cap_proc_dirs, "capabilities/gpu0/mig"],
        cap_proc_files={**cap_files, "capabilities/nvlink/fabric-mgmt":
                        "DeviceFileMinor: 0\nDeviceFileMode: 288\nDeviceFileModify: 0\n"},
        cap_mig_minors="config 1\nmonitor 2\ngpu0/gi3/access 30\n"
                       "gpu0/gi3/ci0/access 31\ngpu1/gi3/access 165\n",
        cap_nodes={**owned_caps.cap_nodes, "nvidia-cap30": monitor_cap})
    plan = build_plan(config(), late_caps)
    caps_dir = os.path.join(work, "dev", "nvidia-caps")
    staged = {os.path.basename(s.detail["path"]):
              (s.detail["major"], s.detail["minor"], s.detail["mode"])
              for s in plan.steps if s.kind == "mknod"}
    assert staged == {"nvidia-cap0": (234, 0, 0o440),
                      "nvidia-cap30": (234, 30, 0o400),
                      "nvidia-cap31": (234, 31, 0o400)}, staged
    caps_mounts = [s.detail["flags"] for s in plan.steps
                   if s.kind == "mount" and s.detail["target"] == caps_dir]
    assert caps_mounts == [["nosuid", "noexec"],
                           ["remount", "bind", "rdonly", "nosuid", "noexec"]], caps_mounts
    assert not any(m["source"] == "/dev/nvidia-caps/nvidia-cap30" for m in mounts(plan))

    plan = build_plan(config(), facts(
        version_text=stock_version, chrdev_majors=caps_majors,
        cap_nodes={"nvidia-cap1": config_cap}, cap_proc_files=cap_files))
    assert not any(str(m.get("target", "")).endswith("nvidia-cap1") for m in mounts(plan))
    assert 234 in forbidden_majors(facts(version_text=stock_version, chrdev_majors=caps_majors))
    assert not any("capabilities" in str(s.detail.get("path", "")) for s in plan.steps)
    assert not any("live-capabilities" in str(s.detail.get("source", ""))
                   or "live-capabilities" in str(s.detail.get("target", ""))
                   for s in plan.steps)

    # P1-4: rust version plus stock nvidia-caps nodes, but no capabilities/ proc.
    mixed = facts(
        version_text=rust_version, chrdev_majors=caps_majors,
        cap_nodes={"nvidia-cap1": config_cap})
    assert 234 in forbidden_majors(mixed)
    plan = build_plan(config(), mixed)
    assert not any(str(m.get("target", "")).endswith("nvidia-cap1") for m in mounts(plan))

    plan = build_plan(config(), facts(
        version_text=rust_version, chrdev_majors=caps_majors,
        cap_proc_dirs=["capabilities"]))
    assert plan.problems == [], plan.problems
    assert any(s.kind == "note" and "nvidia-caps" in s.summary for s in plan.steps)

    openable = NodeInfo(True, True, 10, 120, 0o666, 0, 0)
    owned = dict(facts().nodes)
    owned[DEFAULT_CTL_NODE] = openable
    owned["/dev/rs-gpu0"] = openable
    plan = build_plan(config(user=(1000, 1000)), facts(
        nodes=owned, version_text=rust_version, chrdev_majors=caps_majors,
        cap_nodes={"nvidia-cap1": config_cap}))
    assert plan.problems == [], plan.problems

    # Omitting --gpu-node fails with a clear usage error unless --allow-no-gpu is passed (#57).
    parser = build_parser()
    no_gpu_args = parser.parse_args(["--dry-run", "--", "/bin/true"])
    no_gpu_args.command = no_gpu_args.command[1:]
    try:
        make_config(no_gpu_args)
    except LauncherError as exc:
        assert "--gpu-node" in str(exc), str(exc)
    else:
        raise AssertionError("make_config accepted empty --gpu-node without --allow-no-gpu")
    allowed_args = parser.parse_args(["--dry-run", "--allow-no-gpu", "--", "/bin/true"])
    allowed_args.command = allowed_args.command[1:]
    assert make_config(allowed_args).gpu_nodes == {}


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
