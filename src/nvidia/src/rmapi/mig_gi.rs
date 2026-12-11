//! Transaction order for the physical GSP-client GI path. The kernel owner must
//! supply the GPU lock, GR/FIFO and framebuffer operations, and RPC transport.

use super::memory::Extent;
use super::status::{
    INVALID_ARGUMENT, INVALID_PARAM_STRUCT, INVALID_STATE, MIG_CAP_GIS, MIG_GI_SLOTS,
    MIG_SET_BYTES, MIG_SET_ENTRY, MIG_SET_FLAG, MIG_SET_INFO, MIG_SET_VALID,
};
use crate::le::idx;
use nv_rs_abi::NvStatus;

const IDENTITY_BYTES: usize = 20; // swizzId and UUID
const NOTHING_TO_DO: NvStatus = NvStatus(0x0001_0006);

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
