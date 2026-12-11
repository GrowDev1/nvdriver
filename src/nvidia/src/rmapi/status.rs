//! NV_STATUS values the RM API paths of this module return (nvstatuscodes.h names).
use nv_rs_abi::NvStatus;

pub const OK: NvStatus = NvStatus(0);
pub const BUFFER_TOO_SMALL: NvStatus = NvStatus(0x02);
pub const BUSY_RETRY: NvStatus = NvStatus(0x03);
pub const INSERT_DUPLICATE_NAME: NvStatus = NvStatus(0x19);
pub const INSUFFICIENT_RESOURCES: NvStatus = NvStatus(0x1a);
pub const INSUFFICIENT_PERMISSIONS: NvStatus = NvStatus(0x1b);
pub const ILLEGAL_ACTION: NvStatus = NvStatus(0x16);
/// What `NV_ESC_REGISTER_FD` answers when the calling file already has another role.
pub const IN_USE: NvStatus = NvStatus(0x17);
pub const INVALID_ADDRESS: NvStatus = NvStatus(0x1e);
pub const INVALID_ARGUMENT: NvStatus = NvStatus(0x1f);
pub const INVALID_CHANNEL: NvStatus = NvStatus(0x21);
pub const INVALID_CLASS: NvStatus = NvStatus(0x22);
pub const INVALID_CLIENT: NvStatus = NvStatus(0x23);
pub const INVALID_DATA: NvStatus = NvStatus(0x25);
pub const INVALID_DEVICE: NvStatus = NvStatus(0x26);
pub const INVALID_OBJECT_HANDLE: NvStatus = NvStatus(0x33);
pub const INVALID_OBJECT_PARENT: NvStatus = NvStatus(0x36);
pub const INVALID_PARAM_STRUCT: NvStatus = NvStatus(0x3a);
pub const INVALID_PARAMETER: NvStatus = NvStatus(0x3b);
pub const INVALID_POINTER: NvStatus = NvStatus(0x3d);
pub const INVALID_REQUEST: NvStatus = NvStatus(0x3f);
pub const INVALID_STATE: NvStatus = NvStatus(0x40);
pub const NO_MEMORY: NvStatus = NvStatus(0x51);
pub const NOT_READY: NvStatus = NvStatus(0x55);
pub const NOT_SUPPORTED: NvStatus = NvStatus(0x56);
pub const OBJECT_NOT_FOUND: NvStatus = NvStatus(0x57);
pub const OUT_OF_RANGE: NvStatus = NvStatus(0x5b);
pub const STATE_IN_USE: NvStatus = NvStatus(0x63);
pub const TIMEOUT: NvStatus = NvStatus(0x65);
/// A control on a resource that was invalidated because a resource it depends on went away.
pub const RESOURCE_LOST: NvStatus = NvStatus(0x6e);
/// What the FINN deserializer returns for a serialized request on these interfaces.
pub const LIB_RM_VERSION_MISMATCH: NvStatus = NvStatus(0x6a);
/// Return value of `_nv000800rm` for an escape number it does not know.
pub const UNKNOWN_ESCAPE: NvStatus = NvStatus(0xffff);
pub const INVALID_BASE: NvStatus = NvStatus(0x20);
pub const INVALID_FLAGS: NvStatus = NvStatus(0x29);
pub const INVALID_LIMIT: NvStatus = NvStatus(0x2e);
pub const INVALID_OBJECT: NvStatus = NvStatus(0x31);
pub const INVALID_OWNER: NvStatus = NvStatus(0x39);
/// `NV_ESC_FREE_OS_EVENT` for a (client, descriptor) pair without a record.
pub const INVALID_EVENT: NvStatus = NvStatus(0x28);
/// No channel group id is left (`kfifoChidMgrAllocChannelGroupHwID`).
pub const NO_FREE_FIFOS: NvStatus = NvStatus(0x4f);

/// `NV2080_CTRL_CMD_GPU_SET_PARTITIONS`.
pub const CMD_GPU_SET_PARTITIONS: u32 = 0x2080_0174;

/// `NV2080_CTRL_CMD_INTERNAL_MIGMGR_SET_GPU_INSTANCES`. Same parameter bytes as
/// [`CMD_GPU_SET_PARTITIONS`]. Stock CPU-RM sends this on the kernel client after
/// the admin / MIG-config check. The public command stays on the userspace client,
/// and GSP-RM answers that client with [`INSUFFICIENT_PERMISSIONS`].
pub const CMD_INTERNAL_MIGMGR_SET_GPU_INSTANCES: u32 = 0x2080_0aa5;

/// Stock `_rmclientIsCapable(NV_RM_CAP_SYS_SMC_CONFIG)` at the control, not a
/// flag stored on the device file.
///
/// `has_session` is an explicit `0xc639` config session for this client.
/// `dup_open_in_caller` is that session's `O_CLOEXEC` cap fd, checked in the
/// calling process at this call. Closing it, `exec`, or receiving only the
/// device fd makes it false. An unrelated open cap fd is not a session.
pub fn mig_config_fd_live_at_use(has_session: bool, dup_open_in_caller: bool) -> bool {
    has_session && dup_open_in_caller
}

/// nvidia-caps minor a client session class acquires: `0xc639` takes
/// `NV_RM_CAP_SYS_SMC_CONFIG` (mig/config, 1), `0xc640` takes
/// `NV_RM_CAP_SYS_SMC_MONITOR` (mig/monitor, 2). Only the config session
/// counts for [`mig_config_fd_live_at_use`].
pub fn mig_session_cap_minor(class: u32) -> Option<u32> {
    match class {
        0xc639 => Some(1),
        0xc640 => Some(2),
        _ => None,
    }
}

/// Stock CPU-RM sends SET_PARTITIONS on the kernel client only after the caller
/// is admin or holds a live MIG config session (`nvidia-caps` minor 1, checked
/// at this call). GSP-RM answers the userspace client with
/// [`INSUFFICIENT_PERMISSIONS`]. A caller with neither does not get that retry.
/// Other commands, including GI/CI subscription controls, stay on the userspace
/// client.
pub fn mig_set_partitions_kernel_retry(
    cmd: u32,
    status: u32,
    admin: bool,
    mig_config: bool,
) -> bool {
    cmd == CMD_GPU_SET_PARTITIONS && status == INSUFFICIENT_PERMISSIONS.0 && (admin || mig_config)
}

/// Command the kernel client must send when [`mig_set_partitions_kernel_retry`] is
/// true. This is the internal MIG command, not [`CMD_GPU_SET_PARTITIONS`].
pub fn mig_set_partitions_kernel_cmd(
    cmd: u32,
    status: u32,
    admin: bool,
    mig_config: bool,
) -> Option<u32> {
    if mig_set_partitions_kernel_retry(cmd, status, admin, mig_config) {
        Some(CMD_INTERNAL_MIGMGR_SET_GPU_INSTANCES)
    } else {
        None
    }
}

/// GI subscription controls stock refuses unless the caller is admin or holds
/// the MIG config capability: create, delete, export, import.
pub fn mig_subscription_privileged(cmd: u32) -> bool {
    matches!(cmd, 0xc637_0101 | 0xc637_0102 | 0xc637_0105 | 0xc637_0106)
}

/// `true` when that control must keep [`INSUFFICIENT_PERMISSIONS`] and must not
/// be sent to GSP-RM.
pub fn mig_subscription_refused(cmd: u32, admin: bool, mig_config: bool) -> bool {
    mig_subscription_privileged(cmd) && !admin && !mig_config
}

/// `NV2080_CTRL_CMD_GPU_SET_PARTITIONING_MODE`. CPU-RM only: flags `0x4`
/// (privileged), no `ROUTE_TO_PHYSICAL`. Stock sends [`CMD_INTERNAL_MIGMGR_SET_PARTITIONING_MODE`]
/// on the kernel client and does not forward this command to GSP-RM.
pub const CMD_GPU_SET_PARTITIONING_MODE: u32 = 0x2080_0183;

/// `NV2080_CTRL_CMD_INTERNAL_MIGMGR_SET_PARTITIONING_MODE`. Same 4-byte
/// `partitioningMode` as the public command. Flags `0xc0` (internal, route to physical).
pub const CMD_INTERNAL_MIGMGR_SET_PARTITIONING_MODE: u32 = 0x2080_0aa3;

/// `NV2080_CTRL_CMD_INTERNAL_GPU_GET_SMC_MODE`. One `smcMode` word.
/// `kmigmgrSetPartitioningMode` reads it after the internal mode command.
pub const CMD_INTERNAL_GPU_GET_SMC_MODE: u32 = 0x2080_0a4c;

/// Public partitioning-mode command stock replaces with the internal one.
/// Any other command is `None` (it is not this translation).
pub fn mig_partitioning_mode_kernel_cmd(cmd: u32) -> Option<u32> {
    if cmd == CMD_GPU_SET_PARTITIONING_MODE {
        Some(CMD_INTERNAL_MIGMGR_SET_PARTITIONING_MODE)
    } else {
        None
    }
}

/// `NV2080_CTRL_CMD_GPU_GET_PARTITIONS`. Same bytes as the internal get below.
pub const CMD_GPU_GET_PARTITIONS: u32 = 0x2080_0175;

/// `NV2080_CTRL_CMD_INTERNAL_MIGMGR_GET_GPU_INSTANCES`.
pub const CMD_INTERNAL_MIGMGR_GET_GPU_INSTANCES: u32 = 0x2080_0aa6;

/// `NV2080_CTRL_CMD_GPU_CONFIGURE_PARTITION`.
pub const CMD_GPU_CONFIGURE_PARTITION: u32 = 0x2080_0176;

/// `NV2080_CTRL_CMD_INTERNAL_MIGMGR_CONFIGURE_GPU_INSTANCE`. Same bytes as
/// [`CMD_GPU_CONFIGURE_PARTITION`].
pub const CMD_INTERNAL_MIGMGR_CONFIGURE_GPU_INSTANCE: u32 = 0x2080_0aa4;

pub(super) const MIG_GI_SLOTS: usize = 8;
pub(super) const MIG_SET_BYTES: usize = 392;
pub(super) const MIG_SET_INFO: usize = 8;
pub(super) const MIG_SET_ENTRY: usize = 48;
pub(super) const MIG_SET_FLAG: usize = 20;
pub(super) const MIG_SET_VALID: usize = 24;
const MIG_GET_BYTES: usize = 1864;
const MIG_GET_ENTRY: usize = 232;
const MIG_GET_FLAG: usize = 4;
const MIG_GET_MEM: usize = 184;
const MIG_GET_SPAN_LO: usize = 192;
const MIG_GET_SPAN_HI: usize = 200;
const MIG_GET_VALID: usize = 208;
const MIG_GET_COUNT: usize = 1856;
const MIG_GET_ALL: usize = 1860;

/// `NV2080_CTRL_CMD_GPU_DESCRIBE_PARTITIONS`. Profile names (`MIG 1g.10gb`)
/// come from each entry's `memorySize`, which stock sets to `rangeLength` of
/// the CPU range for that flag's memory class.
pub const CMD_GPU_DESCRIBE_PARTITIONS: u32 = 0x2080_0185;

const MIG_DESC_BYTES: usize = 5768;
const MIG_DESC_INFO: usize = 8;
const MIG_DESC_ENTRY: usize = 64;
const MIG_DESC_MEM: usize = 56;
const MIG_DESC_MAX: usize = 90;

/// nvidia-caps minor of `gpuN/mig/giM/access`. Stock assigns minor 0 to nvlink
/// fabric-mgmt, 1 to mig/config, 2 to mig/monitor, then these: gpu 0..31, gi
/// 0..14, the gi access file, then ci 0..7.
pub const MIG_CAP_MINOR_BASE: u32 = 3;
pub const MIG_CAP_GPUS: u32 = 32;
pub const MIG_CAP_GIS: u32 = 15;
pub const MIG_CAP_CIS: u32 = 8;

/// `NVC637_DEVICE_PROFILING_SWIZZID`. No GI access file.
pub const MIG_DEVICE_PROFILING_SWIZZ: u32 = 0xffff_fffe;

/// `nv_rs_mig_cap_fd_minor` when the nvidia-caps chrdev is not registered.
/// Stock's acquire returns `NV_ERR_NOT_SUPPORTED` and the subscription is allowed.
pub const MIG_CAP_FD_ABSENT: u32 = 0xffff_ffff;
/// The fd is missing or is not an nvidia-caps node.
pub const MIG_CAP_FD_FOREIGN: u32 = 0xffff_fffe;

pub const MIG_SUB_BYTES: usize = 16;
const MIG_SUB_SWIZZ: usize = 8;

const MIG_CI_CREATE_BYTES: usize = 460;
const MIG_CI_CREATE_N: usize = 8;
const MIG_CI_CREATE_ID: usize = 428;
const MIG_CI_DELETE_BYTES: usize = 36;
const MIG_CI_DELETE_ID: usize = 4;
pub const MIG_CI_ID_INVALID: u32 = 0xffff_ffff;

/// One GPU instance recorded from a successful internal set.
///
/// `mem_bytes` is the span length stock writes into GET `memSize`
/// (`rangeLength` of the swizzId range: total/8 is one slice; swizzId 0 is 8
/// slices, 1..=2 is 4, 3..=6 is 2, 7..=14 is 1).
#[derive(Clone, Copy)]
pub struct MigGi {
    pub used: bool,
    pub swizz: u32,
    pub flag: u32,
    pub mem_bytes: u64,
    pub span_lo: u64,
    pub span_hi: u64,
}

pub const MIG_GI_EMPTY: MigGi = MigGi {
    used: false,
    swizz: 0,
    flag: 0,
    mem_bytes: 0,
    span_lo: 0,
    span_hi: 0,
};

/// One SET_PARTITIONS entry after it has been applied to the GI table.
#[derive(Clone, Copy)]
pub struct MigGiNote {
    pub present: bool,
    pub swizz: u32,
    pub flag: u32,
    pub valid: u32,
    pub mem_mib: u32,
}

const MIG_GI_NOTE_NONE: MigGiNote = MigGiNote {
    present: false,
    swizz: 0,
    flag: 0,
    valid: 0,
    mem_mib: 0,
};

/// What userspace should see after the internal GET reply is filtered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MigGetView {
    pub status: u32,
    pub count: u32,
    pub swizz: u32,
    pub mem: u64,
}

/// Public MIG command to reissue on the kernel client after GSP answers the
/// userspace client with [`INSUFFICIENT_PERMISSIONS`].
///
/// SET and CONFIGURE stay behind admin or a live MIG config session, same as
/// [`mig_set_partitions_kernel_cmd`]. GET is not privileged before the RPC;
/// the global-list check happens on the reply.
pub fn mig_kernel_reissue_cmd(cmd: u32, status: u32, admin: bool, mig_config: bool) -> Option<u32> {
    if let Some(kcmd) = mig_set_partitions_kernel_cmd(cmd, status, admin, mig_config) {
        return Some(kcmd);
    }
    if cmd == CMD_GPU_GET_PARTITIONS && status == INSUFFICIENT_PERMISSIONS.0 {
        return Some(CMD_INTERNAL_MIGMGR_GET_GPU_INSTANCES);
    }
    if cmd == CMD_GPU_CONFIGURE_PARTITION
        && status == INSUFFICIENT_PERMISSIONS.0
        && (admin || mig_config)
    {
        return Some(CMD_INTERNAL_MIGMGR_CONFIGURE_GPU_INSTANCE);
    }
    None
}

/// Byte length of one swizzId, and its `[lo, hi]` span inside `total_lo`..`total_lo+total_bytes`.
///
/// SwizzId 0 is the whole range. 1..=2 are halves, 3..=6 quarters, 7..=14 eighths.
/// A swizzId above 14 is `None`. A range shorter than one slice yields a zero
/// length; the caller leaves `memSize` unset rather than inventing a size.
pub fn mig_swizz_mem(swizz: u32, total_lo: u64, total_bytes: u64) -> Option<(u64, u64, u64)> {
    let (slices, min_swizz) = match swizz {
        0 => (8u64, 0u32),
        1 | 2 => (4, 1),
        3..=6 => (2, 3),
        7..=14 => (1, 7),
        _ => return None,
    };
    let bytes = total_bytes / 8 * slices;
    if bytes == 0 {
        return Some((0, 0, 0));
    }
    let start = total_lo + bytes * u64::from(swizz - min_swizz);
    Some((bytes, start, start + bytes - 1))
}

fn flag_memory_class(flag: u32) -> u32 {
    flag & 3
}

fn swizz_matches_flag(swizz: u32, flag: u32) -> bool {
    match flag_memory_class(flag) {
        0 => swizz == 0,
        1 => swizz == 1 || swizz == 2,
        2 => (3..=6).contains(&swizz),
        _ => (7..=14).contains(&swizz),
    }
}

fn canonical_swizz(flag: u32) -> u32 {
    match flag_memory_class(flag) {
        0 => 0,
        1 => 1,
        2 => 3,
        _ => 7,
    }
}

/// Minor of `capabilities/gpu<gpu>/mig/gi<gi>/access`.
pub fn mig_gi_access_minor(gpu: u32, gi: u32) -> Option<u32> {
    if gpu >= MIG_CAP_GPUS || gi >= MIG_CAP_GIS {
        return None;
    }
    Some(MIG_CAP_MINOR_BASE + (gpu * MIG_CAP_GIS + gi) * (1 + MIG_CAP_CIS))
}

/// Minor of `capabilities/gpu<gpu>/mig/gi<gi>/ci<ci>/access`.
pub fn mig_ci_access_minor(gpu: u32, gi: u32, ci: u32) -> Option<u32> {
    if ci >= MIG_CAP_CIS {
        return None;
    }
    mig_gi_access_minor(gpu, gi).map(|minor| minor + 1 + ci)
}

/// User subscription fd check. `probed` is the fd's nvidia-caps minor.
///
/// [`MIG_CAP_FD_ABSENT`] is stock's not-supported caps device: the alloc is
/// allowed. Any other minor than `expected_minor`, including a foreign fd,
/// is [`INSUFFICIENT_PERMISSIONS`]. Admin does not skip this check.
pub fn mig_subscription_fd_status(expected_minor: u32, probed: u32) -> u32 {
    if probed == MIG_CAP_FD_ABSENT {
        return NOT_SUPPORTED.0;
    }
    if probed == expected_minor {
        OK.0
    } else {
        INSUFFICIENT_PERMISSIONS.0
    }
}

/// `true` when stock's `osRmCapAcquire` result must fail the alloc.
/// Not-supported (no caps device) is allowed. OK is allowed.
pub fn mig_subscription_cap_refused(st: u32) -> bool {
    st != OK.0 && st != NOT_SUPPORTED.0
}

/// `0xc637` alloc. Device-profiling swizz has no GI file: admin, or
/// unprivileged profiling, is enough. Any other swizz must be a live GI and
/// the fd must be that GI's access minor.
pub fn mig_gi_subscription_status(
    gpu: u32,
    swizz: u32,
    in_use: bool,
    probed: u32,
    admin: bool,
    unpriv_profiling: bool,
) -> u32 {
    if swizz == MIG_DEVICE_PROFILING_SWIZZ {
        if !unpriv_profiling && !admin {
            return INSUFFICIENT_PERMISSIONS.0;
        }
        return OK.0;
    }
    let Some(minor) = mig_gi_access_minor(gpu, swizz) else {
        return INVALID_ARGUMENT.0;
    };
    if !in_use {
        return INVALID_ARGUMENT.0;
    }
    mig_subscription_fd_status(minor, probed)
}

/// `0xc638` alloc. The exec partition must already exist, and the fd must be
/// that CI's access minor.
pub fn mig_ci_subscription_status(gpu: u32, gi: u32, ci: u32, ci_live: bool, probed: u32) -> u32 {
    if !ci_live {
        return INVALID_ARGUMENT.0;
    }
    let Some(minor) = mig_ci_access_minor(gpu, gi, ci) else {
        return INVALID_ARGUMENT.0;
    };
    mig_subscription_fd_status(minor, probed)
}

/// SwizzId in a 16-byte `0xc637` alloc, or `None` when the buffer is short.
pub fn mig_sub_swizz(params: &[u8]) -> Option<u32> {
    if params.len() < MIG_SUB_BYTES {
        return None;
    }
    Some(crate::le::idx::u32(params, MIG_SUB_SWIZZ))
}

/// Capability fd in a 16-byte `0xc637` or `0xc638` alloc.
pub fn mig_sub_cap(params: &[u8]) -> Option<u64> {
    if params.len() < MIG_SUB_BYTES {
        return None;
    }
    Some(crate::le::idx::u64(params, 0))
}

/// Ids written back by `0xc6370101`. A query (`bQuery`) creates nothing.
/// `0xffffffff` and ids above 7 are dropped.
pub fn mig_ci_create_ids(params: &[u8]) -> (bool, u32, [u32; 8]) {
    let mut ids = [MIG_CI_ID_INVALID; 8];
    if params.len() < MIG_CI_CREATE_BYTES {
        return (false, 0, ids);
    }
    if params[0] != 0 {
        return (true, 0, ids);
    }
    let n = (crate::le::idx::u32(params, MIG_CI_CREATE_N) as usize).min(8);
    let mut count = 0u32;
    let mut i = 0;
    while i < n {
        let id = crate::le::idx::u32(params, MIG_CI_CREATE_ID + i * 4);
        if id < MIG_CAP_CIS {
            ids[count as usize] = id;
            count += 1;
        }
        i += 1;
    }
    (false, count, ids)
}

/// Ids named by `0xc6370102`.
pub fn mig_ci_delete_ids(params: &[u8]) -> (u32, [u32; 8]) {
    let mut ids = [MIG_CI_ID_INVALID; 8];
    if params.len() < MIG_CI_DELETE_BYTES {
        return (0, ids);
    }
    let n = (crate::le::idx::u32(params, 0) as usize).min(8);
    let mut count = 0u32;
    let mut i = 0;
    while i < n {
        let id = crate::le::idx::u32(params, MIG_CI_DELETE_ID + i * 4);
        if id < MIG_CAP_CIS {
            ids[count as usize] = id;
            count += 1;
        }
        i += 1;
    }
    (count, ids)
}

/// Write each profile's `memorySize` from the CPU range. Stock does this after
/// the RPC, including when the length is 0. Returns how many entries were written.
pub fn mig_describe_fill_memory(params: &mut [u8], total_lo: u64, total_bytes: u64) -> u32 {
    if params.len() < MIG_DESC_BYTES {
        return 0;
    }
    let count = (crate::le::idx::u32(params, 0) as usize).min(MIG_DESC_MAX);
    if MIG_DESC_INFO + count * MIG_DESC_ENTRY > params.len() {
        return 0;
    }
    let mut i = 0;
    while i < count {
        let base = MIG_DESC_INFO + i * MIG_DESC_ENTRY;
        let flag = crate::le::idx::u32(params, base);
        let swizz = canonical_swizz(flag);
        let bytes = mig_swizz_mem(swizz, total_lo, total_bytes)
            .map(|(len, _, _)| len)
            .unwrap_or(0);
        crate::le::idx::put_u64(params, base + MIG_DESC_MEM, bytes);
        i += 1;
    }
    count as u32
}

fn find_swizz(slots: &[MigGi], swizz: u32) -> Option<usize> {
    let mut i = 0;
    while i < slots.len() {
        if slots[i].used && slots[i].swizz == swizz {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn free_slot(slots: &[MigGi]) -> Option<usize> {
    let mut i = 0;
    while i < slots.len() {
        if !slots[i].used {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn any_gi(slots: &[MigGi]) -> bool {
    let mut i = 0;
    while i < slots.len() {
        if slots[i].used {
            return true;
        }
        i += 1;
    }
    false
}

fn only_gi(slots: &[MigGi]) -> Option<usize> {
    let mut found = None;
    let mut i = 0;
    while i < slots.len() {
        if slots[i].used {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
        i += 1;
    }
    found
}

/// Apply one internal SET_GPU_INSTANCES reply to `slots`.
///
/// `bValid` records the swizzId GSP wrote back (or the first id of that
/// memory class when the reply id is outside 0..=14). `bValid == 0` drops
/// that swizzId. The returned note is the last request entry, for the kernel
/// log. One note, not an array: a stack array of these is lowered to `memset`.
pub fn mig_record_set_partitions(
    params: &[u8],
    slots: &mut [MigGi],
    total_lo: u64,
    total_bytes: u64,
) -> MigGiNote {
    if params.len() < MIG_SET_BYTES || slots.len() < MIG_GI_SLOTS {
        return MIG_GI_NOTE_NONE;
    }
    let count = (crate::le::idx::u32(params, 0) as usize).min(MIG_GI_SLOTS);
    if params.len() < MIG_SET_INFO + count * MIG_SET_ENTRY {
        return MIG_GI_NOTE_NONE;
    }
    let mut last = MIG_GI_NOTE_NONE;
    let mut i = 0;
    while i < count {
        let base = MIG_SET_INFO + i * MIG_SET_ENTRY;
        let swizz = crate::le::idx::u32(params, base);
        let flag = crate::le::idx::u32(params, base + MIG_SET_FLAG);
        let valid = params[base + MIG_SET_VALID] != 0;
        if valid {
            let swizz_out = if swizz <= 14 {
                swizz
            } else {
                canonical_swizz(flag)
            };
            let size_swizz = if swizz_matches_flag(swizz_out, flag) {
                swizz_out
            } else {
                canonical_swizz(flag)
            };
            let (bytes, span_lo, span_hi) =
                mig_swizz_mem(size_swizz, total_lo, total_bytes).unwrap_or((0, 0, 0));
            if let Some(idx) = find_swizz(slots, swizz_out).or_else(|| free_slot(slots)) {
                slots[idx] = MigGi {
                    used: true,
                    swizz: swizz_out,
                    flag,
                    mem_bytes: bytes,
                    span_lo,
                    span_hi,
                };
            }
            last = MigGiNote {
                present: true,
                swizz: swizz_out,
                flag,
                valid: 1,
                mem_mib: (bytes >> 20) as u32,
            };
        } else {
            let mut s = 0;
            while s < slots.len() {
                if slots[s].used && slots[s].swizz == swizz {
                    slots[s] = MIG_GI_EMPTY;
                }
                s += 1;
            }
            last = MigGiNote {
                present: true,
                swizz,
                flag,
                valid: 0,
                mem_mib: 0,
            };
        }
        i += 1;
    }
    last
}

fn put_span(params: &mut [u8], base: usize, bytes: u64, span_lo: u64, span_hi: u64) {
    crate::le::idx::put_u64(params, base + MIG_GET_MEM, bytes);
    if bytes == 0 {
        crate::le::idx::put_u64(params, base + MIG_GET_SPAN_LO, 0);
        crate::le::idx::put_u64(params, base + MIG_GET_SPAN_HI, 0);
        return;
    }
    crate::le::idx::put_u64(params, base + MIG_GET_SPAN_LO, span_lo);
    crate::le::idx::put_u64(params, base + MIG_GET_SPAN_HI, span_hi);
}

fn get_view(params: &[u8], status: u32) -> MigGetView {
    let count = if params.len() >= MIG_GET_BYTES {
        crate::le::idx::u32(params, MIG_GET_COUNT)
    } else {
        0
    };
    let (swizz, mem) = if count > 0 && params.len() >= MIG_GET_ENTRY {
        (
            crate::le::idx::u32(params, 0),
            crate::le::idx::u64(params, MIG_GET_MEM),
        )
    } else {
        (0, 0)
    };
    MigGetView {
        status,
        count,
        swizz,
        mem,
    }
}

fn write_slot_entry(params: &mut [u8], index: usize, slot: MigGi) {
    let base = index * MIG_GET_ENTRY;
    crate::le::idx::put_u32(params, base, slot.swizz);
    crate::le::idx::put_u32(params, base + MIG_GET_FLAG, slot.flag);
    put_span(params, base, slot.mem_bytes, slot.span_lo, slot.span_hi);
    params[base + MIG_GET_VALID] = 1;
}

/// Filter an internal GET_GPU_INSTANCES reply the way stock's CPU-RM does.
///
/// No recorded swizzId: `validPartitionCount` is 0 and the status is OK.
/// `bGetAll` without admin or a live MIG config session: status
/// [`INSUFFICIENT_PERMISSIONS`] and the reply is wiped. A caller who is
/// neither, and did not set `bGetAll`, also gets a wiped count of 0. There is
/// no per-device subscription ref here, so that caller is the stock path
/// where the device has no GI. A privileged caller keeps the reply. `memSize`
/// is replaced with the recorded span length (stock assigns `rangeLength`
/// even when GSP already wrote the field). One slot adopts the reply's swizzId
/// so a later delete clears the same id GET showed.
pub fn mig_finish_get_partitions(
    params: &mut [u8],
    slots: &mut [MigGi],
    admin: bool,
    config: bool,
    total_lo: u64,
    total_bytes: u64,
) -> MigGetView {
    if params.len() < MIG_GET_BYTES {
        return MigGetView {
            status: 0,
            count: 0,
            swizz: 0,
            mem: 0,
        };
    }
    let count = crate::le::idx::u32(params, MIG_GET_COUNT) as usize;
    let all = params[MIG_GET_ALL] != 0;
    let privileged = admin || config;
    if !privileged && all {
        crate::le::idx::zero(&mut params[..MIG_GET_BYTES]);
        return get_view(params, INSUFFICIENT_PERMISSIONS.0);
    }
    if !privileged || !any_gi(slots) {
        crate::le::idx::zero(&mut params[..MIG_GET_BYTES]);
        return get_view(params, OK.0);
    }
    if count == 0 {
        crate::le::idx::zero(&mut params[..MIG_GET_BYTES]);
        let mut n = 0usize;
        let mut i = 0;
        while i < slots.len() && n < MIG_GI_SLOTS {
            if slots[i].used {
                write_slot_entry(params, n, slots[i]);
                n += 1;
            }
            i += 1;
        }
        crate::le::idx::put_u32(params, MIG_GET_COUNT, n as u32);
        return get_view(params, OK.0);
    }
    if count == 1 {
        let reply_swizz = crate::le::idx::u32(params, 0);
        if reply_swizz <= 14
            && let Some(idx) = only_gi(slots)
            && slots[idx].swizz != reply_swizz
            && find_swizz(slots, reply_swizz).is_none()
        {
            slots[idx].swizz = reply_swizz;
            if let Some((bytes, span_lo, span_hi)) =
                mig_swizz_mem(reply_swizz, total_lo, total_bytes)
                && bytes != 0
            {
                slots[idx].mem_bytes = bytes;
                slots[idx].span_lo = span_lo;
                slots[idx].span_hi = span_hi;
            }
        }
    }
    let n = count.min(MIG_GI_SLOTS);
    let mut i = 0;
    while i < n {
        let base = i * MIG_GET_ENTRY;
        let swizz = crate::le::idx::u32(params, base);
        if let Some(idx) = find_swizz(slots, swizz) {
            put_span(
                params,
                base,
                slots[idx].mem_bytes,
                slots[idx].span_lo,
                slots[idx].span_hi,
            );
        } else if let Some((bytes, span_lo, span_hi)) = mig_swizz_mem(swizz, total_lo, total_bytes)
        {
            put_span(params, base, bytes, span_lo, span_hi);
        }
        i += 1;
    }
    get_view(params, OK.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mig_set_partitions_retry_is_admin_or_config_cap_only() {
        let denied = INSUFFICIENT_PERMISSIONS.0;
        assert!(!mig_set_partitions_kernel_retry(
            CMD_GPU_SET_PARTITIONS,
            denied,
            false,
            false
        ));
        assert!(mig_set_partitions_kernel_retry(
            CMD_GPU_SET_PARTITIONS,
            denied,
            true,
            false
        ));
        assert!(mig_set_partitions_kernel_retry(
            CMD_GPU_SET_PARTITIONS,
            denied,
            false,
            true
        ));
        assert!(!mig_set_partitions_kernel_retry(
            CMD_GPU_SET_PARTITIONS,
            OK.0,
            true,
            true
        ));
        assert!(!mig_set_partitions_kernel_retry(
            0x2080_0173,
            denied,
            true,
            true
        ));
        assert!(!mig_set_partitions_kernel_retry(
            0xc637_0101,
            denied,
            true,
            true
        ));
    }

    #[test]
    fn mig_config_right_does_not_survive_revocation_or_transfer() {
        // P1-1: the session was acquired, then the cap dup is not open in this
        // caller (closed, exec'd away, or this process only received the device fd).
        let denied = INSUFFICIENT_PERMISSIONS.0;
        assert!(!mig_config_fd_live_at_use(true, false));
        assert!(!mig_set_partitions_kernel_retry(
            CMD_GPU_SET_PARTITIONS,
            denied,
            false,
            mig_config_fd_live_at_use(true, false),
        ));
    }

    #[test]
    fn mig_config_right_is_the_fd_at_this_call() {
        // P1-2: open before the parameter copy, closed before the control.
        // There is no earlier sample to reuse.
        assert!(!mig_config_fd_live_at_use(true, false));
        assert!(mig_config_fd_live_at_use(true, true));
        assert!(mig_set_partitions_kernel_retry(
            CMD_GPU_SET_PARTITIONS,
            INSUFFICIENT_PERMISSIONS.0,
            false,
            mig_config_fd_live_at_use(true, true),
        ));
    }

    #[test]
    fn ambient_cap_fd_does_not_grant_mig_config() {
        // P1-3: some fd in the caller is the config cap, but this client has no session.
        let denied = INSUFFICIENT_PERMISSIONS.0;
        assert!(!mig_config_fd_live_at_use(false, true));
        assert!(!mig_set_partitions_kernel_retry(
            CMD_GPU_SET_PARTITIONS,
            denied,
            false,
            mig_config_fd_live_at_use(false, true),
        ));
    }

    #[test]
    fn mig_kernel_reissue_is_wired_to_the_internal_command() {
        let src = include_str!("../../kernel/gsp_route.rs");
        assert!(src.contains("mig_kernel_reissue_cmd"));
        assert!(include_str!("status.rs").contains("mig_set_partitions_kernel_cmd"));
        assert!(src.contains("mig_record_set_partitions"));
        assert!(src.contains("mig_finish_get_partitions"));
        assert!(src.contains("mig get-partitions kernel"));
        assert!(src.contains("rm_control_with_copyback_staged(ic, isub, kcmd, params)"));
        assert!(src.contains("gsp_smc_subscription_class"));
        assert!(src.contains("nvdec_caps_v2_from_v1"));
        assert!(src.contains("mig_subscription_refused"));
        let objs = include_str!("../../kernel/ga10x_objects.rs");
        assert!(objs.contains("fw::falcon_ctx_size"));
        assert!(objs.contains("media falcon info begin"));
        assert!(objs.contains("media promote begin"));
        assert!(objs.contains("media rm_alloc begin"));
    }

    #[test]
    fn mig_partitioning_mode_is_the_internal_command() {
        assert_eq!(
            mig_partitioning_mode_kernel_cmd(CMD_GPU_SET_PARTITIONING_MODE),
            Some(CMD_INTERNAL_MIGMGR_SET_PARTITIONING_MODE)
        );
        assert_eq!(CMD_INTERNAL_MIGMGR_SET_PARTITIONING_MODE, 0x2080_0aa3);
        assert_eq!(CMD_INTERNAL_GPU_GET_SMC_MODE, 0x2080_0a4c);
        assert_ne!(
            mig_partitioning_mode_kernel_cmd(CMD_GPU_SET_PARTITIONING_MODE),
            Some(CMD_GPU_SET_PARTITIONING_MODE)
        );
        assert_eq!(
            mig_partitioning_mode_kernel_cmd(CMD_GPU_SET_PARTITIONS),
            None
        );
        let src = include_str!("../../kernel/gsp_route.rs");
        assert!(src.contains("mig_partitioning_mode_kernel_cmd"));
        assert!(src.contains("return mig_partitioning_mode(g, top, params)"));
        assert!(src.contains("mig partitioning mode (mode, ic, isub, kst)"));
        assert!(src.contains("mig smc mode (smc, qst, mode)"));
    }

    #[test]
    fn mig_kernel_reissue_is_the_internal_command() {
        let denied = INSUFFICIENT_PERMISSIONS.0;
        assert_eq!(
            mig_set_partitions_kernel_cmd(CMD_GPU_SET_PARTITIONS, denied, true, false),
            Some(CMD_INTERNAL_MIGMGR_SET_GPU_INSTANCES)
        );
        assert_eq!(
            mig_set_partitions_kernel_cmd(CMD_GPU_SET_PARTITIONS, denied, false, true),
            Some(0x2080_0aa5)
        );
        assert_ne!(
            mig_set_partitions_kernel_cmd(CMD_GPU_SET_PARTITIONS, denied, true, true),
            Some(CMD_GPU_SET_PARTITIONS)
        );
        assert_eq!(
            mig_set_partitions_kernel_cmd(CMD_GPU_SET_PARTITIONS, denied, false, false),
            None
        );
        assert_eq!(
            mig_set_partitions_kernel_cmd(CMD_GPU_SET_PARTITIONS, OK.0, true, true),
            None
        );
    }

    #[test]
    fn mig_subscription_create_stays_admin_or_config() {
        assert!(mig_subscription_privileged(0xc637_0101));
        assert!(mig_subscription_privileged(0xc637_0102));
        assert!(mig_subscription_privileged(0xc637_0105));
        assert!(mig_subscription_privileged(0xc637_0106));
        assert!(!mig_subscription_privileged(0xc637_0103));
        assert!(!mig_subscription_privileged(0xc638_0101));
        assert!(mig_subscription_refused(0xc637_0101, false, false));
        assert!(!mig_subscription_refused(0xc637_0101, true, false));
        assert!(!mig_subscription_refused(0xc637_0101, false, true));
        assert!(mig_subscription_refused(0xc637_0102, false, false));
        assert!(!mig_subscription_refused(0xc637_0103, false, false));
    }

    fn put_set_entry(buf: &mut [u8], index: usize, swizz: u32, flag: u32, valid: u8) {
        let base = 8 + index * 48;
        crate::le::idx::put_u32(buf, base, swizz);
        crate::le::idx::put_u32(buf, base + 20, flag);
        buf[base + 24] = valid;
    }

    #[test]
    fn mig_kernel_reissue_maps_get_and_configure() {
        let denied = INSUFFICIENT_PERMISSIONS.0;
        assert_eq!(
            mig_kernel_reissue_cmd(CMD_GPU_GET_PARTITIONS, denied, false, false),
            Some(CMD_INTERNAL_MIGMGR_GET_GPU_INSTANCES)
        );
        assert_eq!(
            mig_kernel_reissue_cmd(CMD_GPU_GET_PARTITIONS, OK.0, true, true),
            None
        );
        assert_eq!(
            mig_kernel_reissue_cmd(CMD_GPU_CONFIGURE_PARTITION, denied, true, false),
            Some(CMD_INTERNAL_MIGMGR_CONFIGURE_GPU_INSTANCE)
        );
        assert_eq!(
            mig_kernel_reissue_cmd(CMD_GPU_CONFIGURE_PARTITION, denied, false, true),
            Some(0x2080_0aa4)
        );
        assert_eq!(
            mig_kernel_reissue_cmd(CMD_GPU_CONFIGURE_PARTITION, denied, false, false),
            None
        );
        assert_eq!(
            mig_kernel_reissue_cmd(CMD_GPU_SET_PARTITIONS, denied, false, false),
            None
        );
        assert_eq!(
            mig_kernel_reissue_cmd(CMD_GPU_SET_PARTITIONS, denied, true, false),
            Some(CMD_INTERNAL_MIGMGR_SET_GPU_INSTANCES)
        );
    }

    #[test]
    fn mig_swizz_memory_is_slices_of_an_eighth() {
        let total = 8u64 << 30;
        let lo = 0x20_0000u64;
        let (b, s, e) = mig_swizz_mem(0, lo, total).unwrap();
        assert_eq!(b, total);
        assert_eq!(s, lo);
        assert_eq!(e, lo + total - 1);
        let (b, s, _) = mig_swizz_mem(1, lo, total).unwrap();
        assert_eq!(b, 4 << 30);
        assert_eq!(s, lo);
        let (b, s, _) = mig_swizz_mem(2, lo, total).unwrap();
        assert_eq!(b, 4 << 30);
        assert_eq!(s, lo + (4 << 30));
        let (b, _, _) = mig_swizz_mem(3, lo, total).unwrap();
        assert_eq!(b, 2 << 30);
        let (b, s, _) = mig_swizz_mem(7, lo, total).unwrap();
        assert_eq!(b, 1 << 30);
        assert_eq!(s, lo);
        let (b, s, _) = mig_swizz_mem(14, lo, total).unwrap();
        assert_eq!(b, 1 << 30);
        assert_eq!(s, lo + 7 * (1 << 30));
        assert_eq!(mig_swizz_mem(15, lo, total), None);
        assert_eq!(mig_swizz_mem(7, lo, 0), Some((0, 0, 0)));
    }

    #[test]
    fn mig_set_records_swizz_and_delete_clears_it() {
        let mut params = [0u8; 392];
        crate::le::idx::put_u32(&mut params, 0, 1);
        // eighth memory class is flag bits 1:0 == 3. Request swizz 0 is not that class.
        put_set_entry(&mut params, 0, 0, 3, 1);
        let mut slots = [MIG_GI_EMPTY; 8];
        let total = 8u64 << 30;
        let note = mig_record_set_partitions(&params, &mut slots, 0, total);
        assert!(note.present);
        assert_eq!(note.valid, 1);
        assert_eq!(note.mem_mib, (1u64 << 30 >> 20) as u32);
        assert!(slots[0].used);
        assert_eq!(slots[0].mem_bytes, 1 << 30);
        assert_eq!(slots[0].swizz, 0);

        put_set_entry(&mut params, 0, slots[0].swizz, 3, 0);
        let note = mig_record_set_partitions(&params, &mut slots, 0, total);
        assert_eq!(note.valid, 0);
        assert!(!slots.iter().any(|s| s.used));
    }

    #[test]
    fn mig_get_all_refuses_non_admin() {
        let mut params = [0u8; 1864];
        crate::le::idx::put_u32(&mut params, 1856, 1);
        params[1860] = 1;
        params[208] = 1;
        crate::le::idx::put_u64(&mut params, 184, 0x1000);
        let mut slots = [MIG_GI_EMPTY; 8];
        slots[0].used = true;
        slots[0].swizz = 7;
        slots[0].mem_bytes = 1 << 30;
        let view = mig_finish_get_partitions(&mut params, &mut slots, false, false, 0, 8 << 30);
        assert_eq!(view.status, INSUFFICIENT_PERMISSIONS.0);
        assert_eq!(view.count, 0);
        assert_eq!(params[208], 0);
        assert_eq!(crate::le::idx::u64(&params, 184), 0);
    }

    #[test]
    fn mig_get_fills_zero_mem_size_for_admin() {
        let mut params = [0u8; 1864];
        crate::le::idx::put_u32(&mut params, 0, 7);
        crate::le::idx::put_u32(&mut params, 1856, 1);
        params[1860] = 1;
        params[208] = 1;
        let mut slots = [MIG_GI_EMPTY; 8];
        slots[0] = MigGi {
            used: true,
            swizz: 7,
            flag: 3,
            mem_bytes: 1 << 30,
            span_lo: 0x20_0000,
            span_hi: 0x20_0000 + (1 << 30) - 1,
        };
        let view = mig_finish_get_partitions(&mut params, &mut slots, true, false, 0, 8 << 30);
        assert_eq!(view.status, OK.0);
        assert_eq!(view.count, 1);
        assert_eq!(view.swizz, 7);
        assert_eq!(view.mem, 1 << 30);
        assert_eq!(crate::le::idx::u64(&params, 192), 0x20_0000);
    }

    #[test]
    fn mig_get_adopts_reply_swizz_and_empty_mask_clears_count() {
        let mut setp = [0u8; 392];
        crate::le::idx::put_u32(&mut setp, 0, 1);
        put_set_entry(&mut setp, 0, 0, 3, 1);
        let mut slots = [MIG_GI_EMPTY; 8];
        mig_record_set_partitions(&setp, &mut slots, 0, 8 << 30);
        let mut params = [0u8; 1864];
        crate::le::idx::put_u32(&mut params, 0, 14);
        crate::le::idx::put_u32(&mut params, 1856, 1);
        params[1860] = 1;
        let view = mig_finish_get_partitions(&mut params, &mut slots, true, false, 0, 8 << 30);
        assert_eq!(view.status, OK.0);
        assert_eq!(view.mem, 1 << 30);
        assert_eq!(slots[0].swizz, 14);

        put_set_entry(&mut setp, 0, 14, 3, 0);
        mig_record_set_partitions(&setp, &mut slots, 0, 8 << 30);
        crate::le::idx::put_u32(&mut params, 1856, 1);
        crate::le::idx::put_u64(&mut params, 184, 99);
        let view = mig_finish_get_partitions(&mut params, &mut slots, true, false, 0, 8 << 30);
        assert_eq!(view.status, OK.0);
        assert_eq!(view.count, 0);
        assert_eq!(crate::le::idx::u64(&params, 184), 0);
    }

    #[test]
    fn mig_get_replaces_nonzero_mem_size() {
        let mut params = [0u8; 1864];
        crate::le::idx::put_u32(&mut params, 0, 3);
        crate::le::idx::put_u32(&mut params, 1856, 1);
        params[1860] = 1;
        crate::le::idx::put_u64(&mut params, 184, 0x5_ec28_0000);
        let mut slots = [MIG_GI_EMPTY; 8];
        slots[0] = MigGi {
            used: true,
            swizz: 3,
            flag: 2,
            mem_bytes: 2 << 30,
            span_lo: 0x1000,
            span_hi: 0x1000 + (2 << 30) - 1,
        };
        let view = mig_finish_get_partitions(&mut params, &mut slots, true, false, 0, 8 << 30);
        assert_eq!(view.mem, 2 << 30);
        assert_eq!(crate::le::idx::u64(&params, 192), 0x1000);
    }

    #[test]
    fn mig_describe_memory_size_is_the_cpu_range() {
        let mut params = [0u8; 5768];
        crate::le::idx::put_u32(&mut params, 0, 2);
        crate::le::idx::put_u32(&mut params, 8, 3);
        crate::le::idx::put_u64(&mut params, 64, 0);
        crate::le::idx::put_u32(&mut params, 8 + 64, 0);
        crate::le::idx::put_u64(&mut params, 64 + 64, 99);
        let total = 8u64 << 30;
        let n = mig_describe_fill_memory(&mut params, 0x20_0000, total);
        assert_eq!(n, 2);
        assert_eq!(crate::le::idx::u64(&params, 64), 1 << 30);
        assert_eq!(crate::le::idx::u64(&params, 128), total);
        let mut empty = [0u8; 5768];
        crate::le::idx::put_u32(&mut empty, 0, 1);
        crate::le::idx::put_u32(&mut empty, 8, 3);
        crate::le::idx::put_u64(&mut empty, 64, 99);
        assert_eq!(mig_describe_fill_memory(&mut empty, 0, 0), 1);
        assert_eq!(crate::le::idx::u64(&empty, 64), 0);
    }

    #[test]
    fn mig_subscription_fd_matches_the_gi_minor() {
        assert_eq!(mig_gi_access_minor(0, 3), Some(30));
        assert_eq!(mig_ci_access_minor(0, 3, 0), Some(31));
        assert_eq!(mig_gi_access_minor(0, 0), Some(3));
        assert_eq!(mig_ci_access_minor(1, 0, 0), Some(3 + 135 + 1));
        assert_eq!(mig_gi_access_minor(0, 15), None);
        assert_eq!(
            mig_gi_subscription_status(0, 3, true, 30, true, false),
            OK.0
        );
        assert_eq!(
            mig_gi_subscription_status(0, 3, true, 1, true, false),
            INSUFFICIENT_PERMISSIONS.0
        );
        assert_eq!(
            mig_gi_subscription_status(0, 3, true, MIG_CAP_FD_FOREIGN, true, false),
            INSUFFICIENT_PERMISSIONS.0
        );
        assert_eq!(
            mig_gi_subscription_status(0, 3, true, MIG_CAP_FD_ABSENT, false, false),
            NOT_SUPPORTED.0
        );
        assert!(!mig_subscription_cap_refused(NOT_SUPPORTED.0));
        assert!(mig_subscription_cap_refused(INSUFFICIENT_PERMISSIONS.0));
        assert_eq!(
            mig_gi_subscription_status(0, 3, false, 30, true, false),
            INVALID_ARGUMENT.0
        );
        assert_eq!(
            mig_gi_subscription_status(0, MIG_DEVICE_PROFILING_SWIZZ, false, 30, false, false),
            INSUFFICIENT_PERMISSIONS.0
        );
        assert_eq!(
            mig_gi_subscription_status(0, MIG_DEVICE_PROFILING_SWIZZ, false, 30, true, false),
            OK.0
        );
        assert_eq!(mig_ci_subscription_status(0, 3, 0, true, 31), OK.0);
        assert_eq!(
            mig_ci_subscription_status(0, 3, 0, true, 30),
            INSUFFICIENT_PERMISSIONS.0
        );
        assert_eq!(
            mig_ci_subscription_status(0, 3, 0, false, 31),
            INVALID_ARGUMENT.0
        );
        assert_eq!(
            mig_ci_subscription_status(0, 3, 8, true, 31),
            INVALID_ARGUMENT.0
        );
    }

    #[test]
    fn mig_ci_create_ids_skip_a_query() {
        let mut params = [0u8; 460];
        params[0] = 1;
        crate::le::idx::put_u32(&mut params, 8, 1);
        crate::le::idx::put_u32(&mut params, 428, 0);
        let (query, count, _) = mig_ci_create_ids(&params);
        assert!(query);
        assert_eq!(count, 0);
        params[0] = 0;
        crate::le::idx::put_u32(&mut params, 428, 0);
        crate::le::idx::put_u32(&mut params, 432, MIG_CI_ID_INVALID);
        let (query, count, ids) = mig_ci_create_ids(&params);
        assert!(!query);
        assert_eq!(count, 1);
        assert_eq!(ids[0], 0);
        let mut del = [0u8; 36];
        crate::le::idx::put_u32(&mut del, 0, 1);
        crate::le::idx::put_u32(&mut del, 4, 2);
        let (count, ids) = mig_ci_delete_ids(&del);
        assert_eq!(count, 1);
        assert_eq!(ids[0], 2);
    }

    #[test]
    fn mig_routes_use_linux_minor_for_publication_and_subscription() {
        // HW-MIG5: PCI-derived RM GPU ID 0x100, Linux minor 0, GI 3, CI 0.
        // The kernel route is outside the cargo workspace; pin both boundary
        // calls as well as running the actual capability status checks.
        let route = include_str!("../../kernel/gsp_route.rs");
        assert!(
            route.contains("Some(gpu_minor) = node.gpus.minor_of(gpu)")
                && route.contains("mig_gi_cap_publish(gpu_minor, n.swizz, 1)")
                && route.contains("mig_drop_gi_caps(gpu_minor, n.swizz)"),
            "SET publication"
        );
        assert!(
            route.contains("let gpu_minor = node.gpus.minor_of(par.gpu);")
                && route.contains("mig_sub_remember(client, object, gpu_minor, id)"),
            "subscription alloc"
        );
        assert_eq!(
            mig_gi_subscription_status(0, 3, true, 30, true, false),
            OK.0
        );
        assert_eq!(
            mig_gi_subscription_status(0x100, 3, true, 30, true, false),
            INVALID_ARGUMENT.0
        );
        assert_eq!(mig_ci_subscription_status(0, 3, 0, true, 31), OK.0);
    }

    #[test]
    fn mig_subscription_metadata_follows_mirror_lifetime() {
        let route = include_str!("../../kernel/gsp_route.rs");
        let clear = route.split_once("fn clear_mirror_slot(").unwrap().1;
        let clear = clear.split_once("\nfn rd(").unwrap().0;
        assert!(
            clear.contains("mig_sub_drop_object(e.client, e.object)"),
            "implicit file close and subtree removal must retire GI subscription metadata"
        );
        let alloc = route
            .split_once("c if fw::gsp_smc_subscription_class(c)")
            .unwrap()
            .1;
        assert!(
            alloc
                .find("if let Err(st) = record(g, mirror(par.gpu))")
                .unwrap()
                < alloc
                    .find("mig_sub_remember(client, object, gpu_minor, id)")
                    .unwrap(),
            "cannot retain metadata for an unrecorded mirror"
        );
    }

    #[test]
    fn mig_ci_create_reports_published_gsp_timeout() {
        let route = include_str!("../../kernel/gsp_route.rs");
        let reply = route
            .split_once("b\"mig subscription (cmd, status)\\0\"")
            .unwrap()
            .1;
        let reply = reply
            .split_once("fw::route_control_copyback(r, params.len())")
            .unwrap()
            .0;
        assert!(reply.contains("cmd == 0xc637_0101"));
        assert!(reply.contains("Err((crate::ga10x_gsp::ETIMEDOUT, true))"));
        assert!(reply.contains("wr(top, 28, nv_rs_core::rmapi::status::TIMEOUT.0)"));
    }

    #[test]
    fn mig_caps_are_wired() {
        let src = include_str!("../../kernel/gsp_route.rs");
        assert!(src.contains("mig_describe_fill_memory"));
        assert!(src.contains("mig_gi_subscription_status"));
        assert!(src.contains("nv_rs_mig_gi_cap_set"));
        assert!(src.contains("nv_rs_mig_ci_cap_set"));
        assert!(src.contains("nv_rs_mig_cap_fd_minor"));
        // stock nvidia-smi opens the CI access file right after the create returns
        assert!(src.contains(
            "if copied_back && matches!(r, Ok((0, _))) {\n        mig_publish_exec_caps(client, object, cmd, params);"
        ));
        assert!(src.contains("mig_ci_cap_publish(gpu, swizz, ci, 1);"));
        let c = include_str!("../../../../kernel-open/nvidia/rmapi_node.c");
        assert!(c.contains("nv_rs_mig_gi_cap_set"));
        assert!(c.contains(
            "void nv_rs_mig_ci_cap_set(u32 gpu, u32 gi, u32 ci, u32 present)\n{\n    char name[8];"
        ));
        assert!(c.contains("nv_rs_mig_cap_fd_minor"));
        let launch = include_str!("../../../../tools/rmapi_namespace_launcher.py");
        assert!(launch.contains("/proc/driver/nvidia-caps/mig-minors"));
        assert!(launch.contains("/proc/driver/nvidia/capabilities"));
        assert!(launch.contains("live-capabilities"));
    }

    // HW-MIG18 #12: stock allocs `0xc640` next to `0xc639` in one client (status 0); ours gave 0x56.
    #[test]
    fn mig_monitor_session_takes_the_monitor_cap_and_is_not_a_config_session() {
        assert_eq!(mig_session_cap_minor(0xc639), Some(1));
        assert_eq!(mig_session_cap_minor(0xc640), Some(2));
        for class in [0xc637, 0xc638, 0x0000, 0x2080] {
            assert_eq!(mig_session_cap_minor(class), None, "{class:#x}");
        }
        let src = include_str!("../../kernel/gsp_route.rs");
        assert!(src.contains(
            "if let Some(minor) = nv_rs_core::rmapi::status::mig_session_cap_minor(class) {"
        ));
        assert!(src.contains("nv_rs_mig_cap_acquire(client, object, minor, cap)"));
        let c = include_str!("../../../../kernel-open/nvidia/rmapi_node.c");
        assert!(c.contains("#define NV_RS_CAP_MINOR_MIG_CONFIG         1u"));
        assert!(c.contains("#define NV_RS_CAP_MINOR_MIG_MONITOR        2u"));
        let acquire = c
            .split_once("u32 nv_rs_mig_cap_acquire(u32 client, u32 object, u32 minor, u64 cap_descriptor)\n{")
            .unwrap()
            .1;
        let acquire = acquire.split_once("\n}\n").unwrap().0;
        // one per client and class, not one per client
        assert!(acquire.contains(
            "nv_rs_mig_sessions[i].client == client && nv_rs_mig_sessions[i].minor == minor"
        ));
        assert!(acquire.contains("if (!nv_rs_file_is_mig_cap(file, minor)) {"));
        assert!(acquire.contains("nv_rs_mig_sessions[free_slot].minor = minor;"));
        let facts = c
            .split_once("void nv_rs_mig_cap_facts(u32 client, u8 *has_session, u8 *dup_open)\n{")
            .unwrap()
            .1;
        assert!(facts.contains("slot->minor != NV_RS_CAP_MINOR_MIG_CONFIG"));
    }
}
