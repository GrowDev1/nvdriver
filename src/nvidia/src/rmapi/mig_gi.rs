//! Transaction order for the physical GSP-client GI path. The kernel owner must
//! supply the GPU lock, GR/FIFO and framebuffer operations, and RPC transport.

use super::memory::Extent;
use super::status::{
    INVALID_ARGUMENT, INVALID_PARAMETER, INVALID_PARAM_STRUCT, INVALID_STATE, MIG_CAP_GIS,
    MIG_GI_SLOTS, MIG_SET_BYTES, MIG_SET_ENTRY, MIG_SET_FLAG, MIG_SET_INFO, MIG_SET_VALID,
};
use crate::gpu::gsp_gmc::{FbRegion, FB_REGION_MAX};
use crate::gpu::gsp_rpc::MigRunlistBuffer;
use crate::le::idx;
use nv_rs_abi::NvStatus;

const IDENTITY_BYTES: usize = 20; // swizzId and UUID
const NOTHING_TO_DO: NvStatus = NvStatus(0x0001_0006);

/// `NV2080_CTRL_INTERNAL_MEMSYS_SET_PARTITIONABLE_MEM_PARAMS` (ctrl2080internal.h:1092-1098): five aligned u64s,
/// inputs `partitionableMemSize`, `bottomRsvdSize`, `topRsvdSize`, outputs `partitionableStartAddr`,
/// `partitionableEndAddr` (inclusive, `rangeMake`).
pub const PARTITIONABLE_MEM_BYTES: usize = 40;

/// The chips this driver may run MIG on: GA100 (`0x17`, 0), GH100 (`0x18`, 0), GB202 (`0x1b`, 2), by
/// `PMC_BOOT_42` architecture and implementation.
pub const fn mig_capable(boot42_arch: u32, boot42_impl: u32) -> bool {
    matches!(
        (boot42_arch, boot42_impl),
        (0x17, 0) | (0x18, 0) | (0x1b, 2)
    )
}

/// RM controls whose GSP RPC transport result is logged as `rt GSP_MIG_RPC`: the internal MIG controls and every
/// GI (`0xc637`) and CI (`0xc638`) subscription control.
pub const fn rpc_traced_control(cmd: u32) -> bool {
    matches!(
        cmd,
        0x2080_0174
            | 0x2080_017e
            | 0x2080_0a43
            | 0x2080_0a44
            | 0x2080_0a53
            | 0x2080_0a61
            | 0x2080_0a66
            | 0x2080_0aa3..=0x2080_0aa5
            | 0x2080_0aa8
            | 0xc637_0000..=0xc638_ffff
    )
}

/// `NV2080_CTRL_CMD_INTERNAL_MIGMGR_EXPORT_GPU_INSTANCE`: swizzId, uuid[16], then the exported info, its
/// `enginesMask[4]` (RM engine types) at 24.
pub const MIG_EXPORT_CMD: u32 = 0x2080_0aa8;
pub const MIG_EXPORT_BYTES: usize = 80;
/// `NV2080_CTRL_CMD_INTERNAL_FIFO_GET_NUM_CHANNELS`: { runlistId, numChannels }.
pub const FIFO_NUM_CHANNELS_CMD: u32 = 0x2080_0a61;
/// `NV2080_CTRL_CMD_GPU_GET_VMMU_SEGMENT_SIZE`: { vmmuSegmentSize u64 }.
pub const VMMU_SEGMENT_CMD: u32 = 0x2080_017e;
/// `NV2080_CTRL_CMD_INTERNAL_STATIC_KMIGMGR_GET_SWIZZ_ID_FB_MEM_PAGE_RANGES`: one { lo, hi } u64 segment range per
/// swizz.
pub const SWIZZ_RANGES_CMD: u32 = 0x2080_0a66;
pub const SWIZZ_RANGES_BYTES: usize = MIG_CAP_GIS as usize * 16;

/// `kmigmgrAllocGPUInstanceHandles_IMPL` (kernel_mig_manager.c:742-779): for each GI CPU-RM allocates its own client,
/// device and subdevice, an `AMPERE_SMC_PARTITION_REF` to the GI and an `NV50_THIRD_PARTY_P2P`, and keeps them for the
/// GI's life. Handles under the GI's client:
pub const GI_DEVICE: u32 = 0xcaf1_0000;
pub const GI_SUBDEVICE: u32 = 0xcaf1_0001;
pub const GI_SUBSCRIPTION: u32 = 0xcaf1_0002;
pub const GI_P2P: u32 = 0xcaf1_0003;
pub const GI_HANDLE_ALLOCS: usize = 5;
/// The largest parameters: the client's, sent as the golden client is.
pub const GI_HANDLE_PARAM_BYTES: usize = 120;

/// One alloc of [`gi_handle_alloc`]. `required`: stock fails the GI create when it fails (the P2P object only warns).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GiAlloc {
    pub client: u32,
    pub parent: u32,
    pub object: u32,
    pub class: u32,
    pub len: usize,
    pub required: bool,
}

/// The GI's client, one per swizzId.
pub const fn gi_handle_client(swizz: u32) -> Option<u32> {
    if swizz < MIG_CAP_GIS {
        Some(0xc1e0_f100 | swizz)
    } else {
        None
    }
}

/// Alloc `step` of the GI's handles, in stock order, its parameters written to `p[..len]`.
pub fn gi_handle_alloc(swizz: u32, step: usize, p: &mut [u8]) -> Option<GiAlloc> {
    let c = gi_handle_client(swizz)?;
    let (parent, object, class, len) = match step {
        0 => (0, c, 0, GI_HANDLE_PARAM_BYTES),
        1 => (c, GI_DEVICE, 0x80, 0x38),
        2 => (GI_DEVICE, GI_SUBDEVICE, 0x2080, 4),
        3 => (GI_SUBDEVICE, GI_SUBSCRIPTION, 0xc637, 16),
        4 => (GI_SUBDEVICE, GI_P2P, 0x503c, 4),
        _ => return None,
    };
    let p = p.get_mut(..len)?;
    p.fill(0);
    match step {
        // hClient, processID
        0 => {
            idx::put_u32(p, 0, c);
            idx::put_u32(p, 4, u32::MAX);
        }
        // deviceId 0, hClientShare
        1 => idx::put_u32(p, 4, c),
        // capDescriptor 0, swizzId
        3 => idx::put_u32(p, 8, swizz),
        // NV503C_ALLOC_PARAMETERS_FLAGS_TYPE_BAR1
        4 => idx::put_u32(p, 0, 1),
        _ => {}
    }
    Some(GiAlloc {
        client: c,
        parent,
        object,
        class,
        len,
        required: step != 4,
    })
}

/// SwizzIds (bit per id) a SET_GPU_INSTANCES request deletes, read before it is sent.
pub fn set_partitions_deletes(params: &[u8]) -> u16 {
    if params.len() < MIG_SET_BYTES {
        return 0;
    }
    let count = (idx::u32(params, 0) as usize).min(MIG_GI_SLOTS);
    let mut mask = 0u16;
    for base in (0..count).map(|i| MIG_SET_INFO + i * MIG_SET_ENTRY) {
        let swizz = idx::u32(params, base);
        if params[base + MIG_SET_VALID] == 0 && swizz < MIG_CAP_GIS {
            mask |= 1 << swizz;
        }
    }
    mask
}

/// `kmigmgrIsEnginePartitionable_IMPL`: GR, COPY, NVDEC, NVENC, NVJPEG and OFA (`gpu_engine_type.h`).
pub const fn engine_partitionable(rm_engine_type: usize) -> bool {
    matches!(rm_engine_type, 0x01..=0x28 | 0x36..=0x3f)
}

/// The runlists `kmigmgrCreateGPUInstanceRunlists_FWCLIENT` promotes: those of the exported GI's partitionable
/// engines, by the device-info table (`runlist`, indexed by RM engine type). Every partitionable type is below 64,
/// so only `enginesMask[0]` counts. `None` for a short reply or a runlist id stock refuses (64 and up).
pub fn gi_runlist_mask(export: &[u8], runlist: &[u8; 0x40], valid: &[bool; 0x40]) -> Option<u64> {
    let engines = idx::u64(export.get(..MIG_EXPORT_BYTES)?, 24);
    let mut mask = 0u64;
    for t in (0..0x40).filter(|&t| engines >> t & 1 != 0 && engine_partitionable(t) && valid[t]) {
        mask |= 1u64.checked_shl(u32::from(runlist[t]))?;
    }
    Some(mask)
}

/// Two runlist buffers per runlist of `mask`, back to back from one base, in runlist order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RunlistPlan {
    pub mask: u64,
    pub size: u64,
    pub align: u64,
    pub stride: u64,
}

impl RunlistPlan {
    /// `kfifoGetRunlistBufInfo_IMPL` without per-runlist channel RAM (SR-IOV off, as this driver boots GSP-RM):
    /// 16-byte entries for every channel and one TSG per channel. Alignment `1 << kfifoRunlistGetBaseShift`:
    /// GA100 12, GB20x 8, otherwise GA102's 10. `None` for no channels (stock asserts `numChannels > 0`).
    pub fn new(mask: u64, num_channels: u32, boot42_arch: u32, boot42_impl: u32) -> Option<Self> {
        if num_channels == 0 {
            return None;
        }
        let shift = match (boot42_arch, boot42_impl) {
            (0x17, 0) => 12,
            (0x1b, _) => 8,
            _ => 10,
        };
        let size = 32 * u64::from(num_channels);
        let align = 1u64 << shift;
        Some(Self {
            mask,
            size,
            align,
            stride: size.next_multiple_of(align),
        })
    }

    pub fn bytes(&self) -> u64 {
        2 * u64::from(self.mask.count_ones()) * self.stride
    }

    /// The whole block at the aligned start of the GI's memory, where stock's GI ctx buf pool puts it. `None` when
    /// there is nothing to place or it does not fit.
    pub fn block_in(&self, gi: Extent) -> Option<Extent> {
        let bytes = self.bytes();
        let base = gi.base.checked_next_multiple_of(self.align)?;
        let last = base.checked_add(bytes.checked_sub(1)?)?;
        (last <= gi.last).then_some(Extent { base, last })
    }

    /// Buffer `index` (0 or 1) of `runlist` in the block at `base`: ADDR_FBMEM, write-combined
    /// (`kfifoRunlistGetBufAllocParams_IMPL`).
    pub fn buffer(&self, base: u64, runlist: u32, index: usize) -> MigRunlistBuffer {
        let before = u64::from((self.mask & ((1u64 << runlist) - 1)).count_ones());
        MigRunlistBuffer {
            base: base + (2 * before + index as u64) * self.stride,
            actual_size: self.size,
            alignment: self.align,
            address_space: 2,
            cpu_cache_attrib: 2,
        }
    }
}

/// The inputs of `memmgrSetPartitionableMem_IMPL` (mem_mgr.c:2334-2468), PMA path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PartitionableRequest {
    pub size: u64,
    pub bottom: u64,
    pub top: u64,
}

impl PartitionableRequest {
    pub fn encode(&self, out: &mut [u8; PARTITIONABLE_MEM_BYTES]) {
        idx::zero(out);
        idx::put_u64(out, 0x00, self.size);
        idx::put_u64(out, 0x08, self.bottom);
        idx::put_u64(out, 0x10, self.top);
    }
}

/// `memmgrSetPartitionableMem_IMPL` on the CPU-RM region table GSP-RM's static info gives
/// (`memmgrInitBaseFbRegions_FWCLIENT`: a region with `reserved != 0` is reserved as a whole), with the kernel pool
/// `[internal_floor, limit]` split off the top of its region as the internal heap (`memmgrRegionSetupCommon`,
/// mem_mgr_regions.c:416-437). PMA is every other region (`memmgrPmaRegisterRegions`). `Ok(None)`: no partitionable
/// memory, which stock answers with `NV_OK` and no control.
#[inline(never)]
pub fn partitionable_request(
    regions: &[FbRegion],
    internal_floor: u64,
) -> Result<Option<PartitionableRequest>, NvStatus> {
    // memmgrInitBaseFbRegions_FWCLIENT (mem_mgr_gsp_client.c:60-74)
    if regions.is_empty() || regions.len() > FB_REGION_MAX {
        return Err(INVALID_PARAMETER);
    }
    // (base, limit, reserved or internal heap) in table order
    let mut t = [(0u64, 0u64, false); FB_REGION_MAX + 1];
    let mut n = 0;
    for r in regions {
        let rsvd = r.reserved != 0;
        if !rsvd && internal_floor > r.base && internal_floor <= r.limit {
            t[n] = (r.base, internal_floor - 1, false);
            t[n + 1] = (internal_floor, r.limit, true);
            n += 2;
        } else {
            t[n] = (r.base, r.limit, rsvd || internal_floor == r.base);
            n += 1;
        }
    }
    let size_of = |b: u64, l: u64| {
        l.checked_sub(b)
            .and_then(|s| s.checked_add(1))
            .ok_or(INVALID_STATE)
    };
    let (mut bottom, mut top) = (0u64, 0u64);
    let (mut bottom_idx, mut top_idx) = (None, None);
    for i in 0..n {
        let (base, limit, res) = t[i];
        if !res {
            continue;
        }
        let size = size_of(base, limit)?;
        if base == 0 {
            bottom_idx = Some(i);
            bottom = bottom.checked_add(size).ok_or(INVALID_STATE)?;
        } else if i > 0 && t[i - 1].2 && base == t[i - 1].1.wrapping_add(1) {
            // stock leaves bottomRegionIdx on the region at 0: a third contiguous one counts as top
            if bottom_idx == Some(i - 1) {
                bottom = bottom.checked_add(size).ok_or(INVALID_STATE)?;
            } else {
                top = top.checked_add(size).ok_or(INVALID_STATE)?;
            }
        } else {
            // "More than two discontigous rsvd regions found"
            if top_idx.is_some() {
                return Err(INVALID_STATE);
            }
            top_idx = Some(i);
            top = top.checked_add(size).ok_or(INVALID_STATE)?;
        }
    }
    // pmaGetRegionInfo's first region and pmaGetTotalMemory
    let (mut pma_base, mut size) = (None, 0u64);
    for &(base, limit, res) in &t[..n] {
        if res {
            continue;
        }
        size = size
            .checked_add(size_of(base, limit)?)
            .ok_or(INVALID_STATE)?;
        pma_base.get_or_insert(base);
    }
    let Some(pma_base) = pma_base.filter(|_| size != 0) else {
        return Ok(None);
    };
    if pma_base != bottom {
        return Err(INVALID_STATE);
    }
    Ok(Some(PartitionableRequest { size, bottom, top }))
}

/// The firmware's range from a complete reply; `None` when it is empty (`rangeIsEmpty`, lo > hi).
pub fn partitionable_reply(reply: &[u8; PARTITIONABLE_MEM_BYTES]) -> Option<Extent> {
    let (base, last) = (idx::u64(reply, 0x18), idx::u64(reply, 0x20));
    (base <= last).then_some(Extent { base, last })
}

/// Whether any byte of `[base, base + bytes)` lies in `range`.
pub fn overlaps(range: Extent, base: u64, bytes: u64) -> bool {
    bytes != 0 && base <= range.last && base.saturating_add(bytes - 1) >= range.base
}

/// `0x20800a51` for one GSP boot. Valid all-zero: not attempted, nothing programmed.
pub struct Partitionable {
    attempted: bool,
    programmed: bool,
    range: Extent,
}

impl Default for Partitionable {
    fn default() -> Self {
        Self {
            attempted: false,
            programmed: false,
            range: Extent { base: 0, last: 0 },
        }
    }
}

impl Partitionable {
    /// The boot's one request. `Ok(None)` on a chip without MIG, on a later call in the same boot (an attempt that
    /// failed or went unconfirmed is not repeated) and when there is nothing to partition.
    pub fn request(
        &mut self,
        mig: bool,
        regions: &[FbRegion],
        internal_floor: u64,
    ) -> Result<Option<PartitionableRequest>, NvStatus> {
        if !mig || self.attempted {
            return Ok(None);
        }
        self.attempted = true;
        partitionable_request(regions, internal_floor)
    }

    /// Stores the range of a successful, copied-back reply.
    pub fn finish(&mut self, reply: &[u8; PARTITIONABLE_MEM_BYTES]) -> Option<Extent> {
        let range = partitionable_reply(reply)?;
        self.programmed = true;
        self.range = range;
        Some(range)
    }

    /// The programmed range; MIG stays off without one.
    pub fn programmed(&self) -> Option<Extent> {
        self.programmed.then_some(self.range)
    }
}

/// GB202 non-NUMA: convert the selected `0x20800a66` inclusive segment range to
/// FB bytes. `programmed` is the physical `0x20800a51` reply, not the current
/// free heap. The caller must still check and reserve the returned extent.
pub fn swizz_extent(swizz: u32, ranges: &[u8], segment: u64, programmed: Extent) -> Option<Extent> {
    if swizz >= MIG_CAP_GIS
        || ranges.len() < MIG_CAP_GIS as usize * 16
        || !segment.is_power_of_two()
    {
        return None;
    }
    let mask = segment - 1;
    let start = if programmed.base == 0 {
        0
    } else {
        (programmed.base & !mask).checked_add(segment)?
    };
    let end = programmed.last.checked_add(1)?;
    let end = if end & mask == 0 {
        end.checked_sub(segment)?
    } else {
        end
    };
    let total = end.checked_sub(start)? / segment;
    let row = swizz as usize * 16;
    let low = idx::u64(ranges, row);
    let high = idx::u64(ranges, row + 8);
    let count = high.checked_sub(low)?.checked_add(1)?;
    if count > total && swizz != 0 {
        return None;
    }
    Some(Extent {
        base: low.checked_mul(segment)?,
        last: high.checked_add(1)?.checked_mul(segment)?.checked_sub(1)?,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Failure {
    /// The operation was rejected or the transport failed before submission.
    Rejected(NvStatus),
    /// A mutation may have reached firmware but has no confirmed outcome.
    Unknown(NvStatus),
    /// Host and firmware may be out of sync after failed cleanup.
    Desynchronized(NvStatus),
}

pub struct Entry<'a>(&'a [u8]);

impl Entry<'_> {
    pub fn swizz(&self) -> u32 {
        idx::u32(self.0, 0)
    }

    pub fn uuid(&self) -> &[u8] {
        &self.0[4..IDENTITY_BYTES]
    }

    pub fn flag(&self) -> u32 {
        idx::u32(self.0, MIG_SET_FLAG)
    }

    pub fn placement(&self) -> (u64, u64) {
        (idx::u64(self.0, 0x20), idx::u64(self.0, 0x28))
    }
}

pub trait Host {
    fn has_instances(&self) -> bool;
    /// First-GI host transition. An ordinary rejection must leave legacy state intact.
    fn enable(&mut self, flag: u32) -> Result<(), Failure>;
    /// One physical `0x20800aa5`. `Ok` means RM success with a complete reply.
    fn set(&mut self, packet: &mut [u8]) -> Result<(), Failure>;
    /// First-GI LCE refresh (if needed), fixed FB claim, GI handles, then runlist/GR pools.
    /// On ordinary rejection, `invalidate` must be able to clean any partial state.
    fn claim_and_allocate(&mut self, entry: Entry<'_>, first: bool) -> Result<(), Failure>;
    /// Promote the runlist descriptors and trim the runlist pools only on success.
    fn promote(&mut self, swizz: u32) -> Result<(), Failure>;
    /// Finish host routing, page tables and scrubber before publishing the cap and caching the GI.
    fn finish_and_publish(&mut self, swizz: u32) -> Result<(), Failure>;
    /// Reject live GI references/CIs before any teardown. Keep the physical reservation pinned
    /// until `retire` so an unconfirmed firmware delete cannot return those pages to allocation.
    fn invalidate(&mut self, swizz: u32) -> Result<(), Failure>;
    /// Firmware deletion is confirmed: drop the cache and release the fixed reservation.
    fn retire(&mut self, swizz: u32);
    fn disable(&mut self) -> Result<(), Failure>;
}

/// One state per physical GPU. Discard it only when the GPU and its allocations are torn down.
#[derive(Default)]
pub struct Lifecycle {
    stalled: Option<Failure>,
}

impl Lifecycle {
    /// CPU-side stock permission, MIG-mode and profile checks precede dispatch.
    /// Scratch is separate from the public buffer so compensation can reuse an exact SET reply.
    pub fn dispatch(
        &mut self,
        host: &mut impl Host,
        params: &mut [u8],
        scratch: &mut [u8],
    ) -> Result<(), Failure> {
        if let Some(stalled) = self.stalled {
            return Err(stalled);
        }
        let (Some(params), Some(packet)) = (
            params.get_mut(..MIG_SET_BYTES),
            scratch.get_mut(..MIG_SET_BYTES),
        ) else {
            return Err(Failure::Rejected(INVALID_PARAM_STRUCT));
        };
        let count = idx::u32(params, 0) as usize;
        if count == 0 {
            return Err(Failure::Rejected(NOTHING_TO_DO));
        }
        if count > MIG_GI_SLOTS {
            return Err(Failure::Rejected(INVALID_ARGUMENT));
        }
        let entries = &mut params[MIG_SET_INFO..][..count * MIG_SET_ENTRY];
        for i in 0..count {
            let off = i * MIG_SET_ENTRY;
            match set_entry(host, &mut entries[off..][..MIG_SET_ENTRY], packet) {
                Ok(()) => (),
                Err(failure @ Failure::Rejected(_)) => {
                    // Stock compensates from entry zero up to, but excluding, the failed entry.
                    for entry in entries[..off].as_chunks_mut::<MIG_SET_ENTRY>().0 {
                        let valid = entry[MIG_SET_VALID];
                        entry[MIG_SET_VALID] = u8::from(valid == 0);
                        let result = set_entry(host, entry, packet);
                        entry[MIG_SET_VALID] = valid;
                        match result {
                            Ok(()) => (),
                            Err(Failure::Rejected(_)) => {
                                self.stalled = Some(Failure::Desynchronized(INVALID_STATE));
                            }
                            Err(failure) => {
                                self.quarantine(failure);
                                break;
                            }
                        }
                    }
                    return Err(failure);
                }
                Err(failure) => {
                    self.quarantine(failure);
                    return Err(failure);
                }
            }
        }
        Ok(())
    }

    fn quarantine(&mut self, failure: Failure) {
        self.stalled = Some(match failure {
            Failure::Unknown(_) => Failure::Unknown(INVALID_STATE),
            _ => Failure::Desynchronized(INVALID_STATE),
        });
    }
}

fn set_entry(host: &mut impl Host, entry: &mut [u8], packet: &mut [u8]) -> Result<(), Failure> {
    idx::zero(packet);
    idx::put_u32(packet, 0, 1);
    idx::copy(&mut packet[MIG_SET_INFO..][..MIG_SET_ENTRY], entry);
    if entry[MIG_SET_VALID] == 0 {
        let swizz = Entry(entry).swizz();
        host.invalidate(swizz)?;
        return delete_invalidated(host, swizz, packet);
    }

    let first = !host.has_instances();
    if first {
        host.enable(Entry(entry).flag())?;
    }
    if let Err(failure) = host.set(packet) {
        if first && matches!(failure, Failure::Rejected(_)) {
            host.disable().map_err(after_invalidate)?;
        }
        return Err(failure);
    }

    let reply = &packet[MIG_SET_INFO..][..MIG_SET_ENTRY];
    let swizz = Entry(reply).swizz();
    if swizz >= MIG_CAP_GIS {
        // There is no confirmed identity with which to compensate this create.
        return Err(Failure::Unknown(INVALID_STATE));
    }
    idx::copy(&mut entry[..IDENTITY_BYTES], &reply[..IDENTITY_BYTES]);
    let result = host
        .claim_and_allocate(Entry(entry), first)
        .and_then(|()| host.promote(swizz))
        .and_then(|()| host.finish_and_publish(swizz));
    if matches!(result, Err(Failure::Rejected(_))) {
        host.invalidate(swizz).map_err(after_invalidate)?;
        packet[MIG_SET_INFO + MIG_SET_VALID] = 0;
        delete_invalidated(host, swizz, packet)?;
    }
    result
}

fn after_invalidate(failure: Failure) -> Failure {
    match failure {
        Failure::Rejected(status) => Failure::Desynchronized(status),
        failure => failure,
    }
}

fn delete_invalidated(host: &mut impl Host, swizz: u32, packet: &mut [u8]) -> Result<(), Failure> {
    host.set(packet).map_err(after_invalidate)?;
    host.retire(swizz);
    if !host.has_instances() {
        host.disable().map_err(after_invalidate)?;
    }
    Ok(())
}
