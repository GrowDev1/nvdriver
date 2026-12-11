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
        assert!(src.contains("mig_set_partitions_kernel_cmd"));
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
}
