extern crate std;

use super::memory::Extent;
use super::mig_gi::{swizz_extent, Entry, Failure, Host, Lifecycle};
use super::status;
use crate::le::idx;
use nv_rs_abi::NvStatus;
use std::vec;
use std::vec::Vec;

const MIG_SET_BYTES: usize = 0x188;

use super::mig_gi::{
    engine_partitionable, gi_runlist_mask, mig_capable, overlaps, partitionable_reply,
    partitionable_request, rpc_traced_control, Partitionable, PartitionableRequest, RunlistPlan,
    MIG_EXPORT_BYTES, PARTITIONABLE_MEM_BYTES,
};
use crate::gpu::gsp_gmc::FbRegion;

fn fb(base: u64, limit: u64, reserved: u64) -> FbRegion {
    FbRegion {
        base,
        limit,
        reserved,
        ..FbRegion::default()
    }
}

// HW-MIG3.log:3891-3893 (GB202, 580.178.04): FB length 0x17e5f00000, heap [0, 0x17d0a5ffff], kernel pool
// [0x17b0a00000, 0x17d0a00000). The heap is region 0 with reserved 0, the one table for which the driver's heap
// choice and stock's region import agree.
const MIG3_HEAP_LIMIT: u64 = 0x17_d0a5_ffff;
const MIG3_FLOOR: u64 = 0x17_b0a0_0000;

#[test]
fn mig_partitionable_request_matches_stock_on_the_hw_mig3_numbers() {
    // memmgrSetPartitionableMem_IMPL: no region at 0 is reserved, so bottom 0 and the PMA base 0 agree; the pool
    // carved off the top of region 0 up to its limit is the internal heap and the only top reservation
    assert_eq!(
        partitionable_request(&[fb(0, MIG3_HEAP_LIMIT, 0)], MIG3_FLOOR),
        Ok(Some(PartitionableRequest {
            size: 0x17_b0a0_0000,
            bottom: 0,
            top: 0x2006_0000,
        }))
    );
    // a GSP-RM region above the heap, contiguous and reserved: stock adds it to the same top run
    assert_eq!(
        partitionable_request(
            &[
                fb(0, MIG3_HEAP_LIMIT, 0),
                fb(0x17_d0a6_0000, 0x17_e5ef_ffff, 0x154a_0000)
            ],
            MIG3_FLOOR
        ),
        Ok(Some(PartitionableRequest {
            size: 0x17_b0a0_0000,
            bottom: 0,
            top: 0x2006_0000 + 0x154a_0000,
        }))
    );
}

#[test]
fn mig_partitionable_request_follows_the_stock_reserved_region_rules() {
    let mib = 1u64 << 20;
    // no region holds the floor: no internal heap carve
    const NO_POOL: u64 = u64::MAX;
    // reserved != 0 reserves the whole region (memmgrInitBaseFbRegions_FWCLIENT); one at 0 is the bottom run and
    // must end where PMA starts
    assert_eq!(
        partitionable_request(&[fb(0, mib - 1, 1), fb(mib, 64 * mib - 1, 0)], 48 * mib),
        Ok(Some(PartitionableRequest {
            size: 47 * mib,
            bottom: mib,
            top: 16 * mib,
        }))
    );
    // two contiguous at 0 join the bottom run; stock keeps bottomRegionIdx on the first, so a third joins top
    let three = [
        fb(0, mib - 1, 1),
        fb(mib, 2 * mib - 1, 1),
        fb(2 * mib, 3 * mib - 1, 1),
        fb(3 * mib, 64 * mib - 1, 0),
    ];
    assert_eq!(
        partitionable_request(&three, NO_POOL),
        Err(super::status::INVALID_STATE)
    );
    // (the PMA base 3 MiB is not bottom 2 MiB: "not aligned with RM reserved region")
    let two = [
        fb(0, mib - 1, 1),
        fb(mib, 2 * mib - 1, 1),
        fb(2 * mib, 64 * mib - 1, 0),
    ];
    assert_eq!(
        partitionable_request(&two, NO_POOL),
        Ok(Some(PartitionableRequest {
            size: 62 * mib,
            bottom: 2 * mib,
            top: 0,
        }))
    );
    // a third discontiguous reserved run is INVALID_STATE
    let gaps = [
        fb(0, 8 * mib - 1, 0),
        fb(8 * mib, 9 * mib - 1, 1),
        fb(9 * mib, 16 * mib - 1, 0),
        fb(16 * mib, 17 * mib - 1, 1),
    ];
    assert_eq!(
        partitionable_request(&gaps, NO_POOL),
        Err(super::status::INVALID_STATE)
    );
    // the pool floor at a region base makes the whole region internal heap
    assert_eq!(
        partitionable_request(
            &[fb(0, 8 * mib - 1, 0), fb(8 * mib, 9 * mib - 1, 0)],
            8 * mib
        ),
        Ok(Some(PartitionableRequest {
            size: 8 * mib,
            bottom: 0,
            top: mib,
        }))
    );
    // no PMA memory: stock returns NV_OK without the control
    assert_eq!(
        partitionable_request(&[fb(0, mib - 1, 1)], NO_POOL),
        Ok(None)
    );
    // an empty table or one past 16 regions: INVALID_PARAMETER at import
    assert_eq!(
        partitionable_request(&[], NO_POOL),
        Err(super::status::INVALID_PARAMETER)
    );
    assert_eq!(
        partitionable_request(&[fb(0, mib - 1, 0); 17], NO_POOL),
        Err(super::status::INVALID_PARAMETER)
    );
    // an inverted region is refused, not wrapped
    assert_eq!(
        partitionable_request(&[fb(0, mib - 1, 0), fb(2 * mib, mib, 0)], NO_POOL),
        Err(super::status::INVALID_STATE)
    );
}

#[test]
fn mig_partitionable_reads_the_static_info_region_table() {
    use crate::gpu::ga10x_gsp::{static_fb_region, static_fb_region_count, static_info};
    let mut b = vec![0u8; static_info::BYTES];
    // numFBRegions at 0x158, fbRegion[] 8-aligned at 0x160, 0x38 each
    idx::put_u32(&mut b, 0x158, 2);
    let e = 0x160 + 0x38;
    idx::put_u64(&mut b, e, 0x17_d0a6_0000);
    idx::put_u64(&mut b, e + 8, 0x17_e5ef_ffff);
    idx::put_u64(&mut b, e + 0x10, 0x154a_0000);
    idx::put_u32(&mut b, e + 0x18, 7);
    b[e + 0x1c] = 1;
    b[e + 0x1e] = 1;
    assert_eq!(static_fb_region_count(&b).unwrap(), 2);
    let r = static_fb_region(&b, 1).unwrap();
    assert_eq!(
        (r.base, r.limit, r.reserved, r.performance),
        (0x17_d0a6_0000, 0x17_e5ef_ffff, 0x154a_0000, 7)
    );
    assert!(r.support_compressed && !r.support_iso && r.protected);
    idx::put_u64(&mut b, 0x160 + 8, MIG3_HEAP_LIMIT);
    let regions = [static_fb_region(&b, 0).unwrap(), r];
    assert_eq!(
        partitionable_request(&regions, MIG3_FLOOR),
        Ok(Some(PartitionableRequest {
            size: 0x17_b0a0_0000,
            bottom: 0,
            top: 0x2006_0000 + 0x154a_0000,
        }))
    );
}

#[test]
fn mig_partitionable_payload_is_the_stock_struct() {
    // ctrl2080internal.h:1092-1098; compiled stock layout: size=40 align=8 offsets=0,8,16,24,32 (FIX-MIG12)
    assert_eq!(PARTITIONABLE_MEM_BYTES, 40);
    assert_eq!(super::ctrl_ext5::CMD_INTERNAL_0A51, 0x2080_0a51);
    let mut p = [0xa5u8; PARTITIONABLE_MEM_BYTES];
    PartitionableRequest {
        size: 0x1111,
        bottom: 0x2222,
        top: 0x3333,
    }
    .encode(&mut p);
    assert_eq!(idx::u64(&p, 0), 0x1111);
    assert_eq!(idx::u64(&p, 8), 0x2222);
    assert_eq!(idx::u64(&p, 16), 0x3333);
    assert_eq!((idx::u64(&p, 24), idx::u64(&p, 32)), (0, 0));
    idx::put_u64(&mut p, 24, 0x4000_0000);
    idx::put_u64(&mut p, 32, 0x17_afff_ffff);
    assert_eq!(
        partitionable_reply(&p),
        Some(Extent {
            base: 0x4000_0000,
            last: 0x17_afff_ffff,
        })
    );
    // rangeIsEmpty: lo > hi
    idx::put_u64(&mut p, 32, 0x3fff_ffff);
    assert_eq!(partitionable_reply(&p), None);
    idx::put_u64(&mut p, 32, 0x4000_0000);
    assert!(partitionable_reply(&p).is_some());
}

#[test]
fn mig_rpc_trace_covers_every_gi_and_ci_subscription_control() {
    // HW-MIG13: 14 subscriptions before the CI create, none of their controls visible
    for cmd in [
        0x2080_0174,
        0x2080_0a43,
        0x2080_0a44,
        0x2080_0a53,
        0x2080_0a61,
        0x2080_0aa3,
        0x2080_0aa4,
        0x2080_0aa5,
        0x2080_0aa8,
        0xc637_0000,
        0xc637_0101,
        0xc637_0102,
        0xc637_0103,
        0xc637_01a9,
        0xc637_01aa,
        0xc638_0101,
        0xc638_ffff,
    ] {
        assert!(rpc_traced_control(cmd), "{cmd:#x}");
    }
    for cmd in [
        0x2080_0175,
        0x2080_0aa6,
        0x2080_0aa2,
        0xc636_ffff,
        0xc639_0000,
        0xc640_0101,
        0x0080_1c01,
    ] {
        assert!(!rpc_traced_control(cmd), "{cmd:#x}");
    }
}

// kmigmgrIsEnginePartitionable_IMPL over gpu_engine_type.h: GR 1..8, COPY 9..0x1c, NVDEC 0x1d..0x24,
// NVENC 0x25..0x28, NVJPEG 0x36..0x3d, OFA 0x3e..0x3f.
#[test]
fn mig_gi_partitionable_engines_are_the_stock_ranges() {
    for t in [
        1, 8, 9, 0x1c, 0x1d, 0x24, 0x25, 0x28, 0x36, 0x3d, 0x3e, 0x3f,
    ] {
        assert!(engine_partitionable(t), "{t:#x}");
    }
    for t in [0, 0x29, 0x2d, 0x31, 0x35, 0x40, 0x53] {
        assert!(!engine_partitionable(t), "{t:#x}");
    }
}

// HW-MIG14 (r26): the GI create sent 0x20800aa5 and nothing else, so GSP-RM never got the runlists
// kmigmgrCreateGPUInstanceRunlists_FWCLIENT promotes: one per partitionable engine of the exported GI.
#[test]
fn mig_gi_runlists_are_the_partitionable_engines_of_the_export() {
    let mut export = [0u8; MIG_EXPORT_BYTES];
    idx::put_u32(&mut export, 0, 3);
    // GR0, COPY2 (GR0's runlist), NVDEC0, NVENC0 (no device-info entry), SW, SEC2, OFA0; bit 0x41 in enginesMask[1]
    let engines = [1u32, 0xb, 0x1d, 0x25, 0x2d, 0x31, 0x3e];
    let mask = engines.iter().fold(0u64, |m, &t| m | 1 << t);
    idx::put_u64(&mut export, 24, mask);
    idx::put_u64(&mut export, 32, 1 << 1);
    let mut runlist = [0u8; 0x40];
    let mut valid = [false; 0x40];
    for (t, rl) in [
        (1usize, 0u8),
        (0xb, 0),
        (0x1d, 9),
        (0x2d, 5),
        (0x31, 7),
        (0x3e, 12),
        (2, 3),
    ] {
        runlist[t] = rl;
        valid[t] = true;
    }
    // a stale runlist id without a device-info entry
    runlist[0x25] = 4;
    assert_eq!(
        gi_runlist_mask(&export, &runlist, &valid),
        Some(1 << 0 | 1 << 9 | 1 << 12)
    );
    // stock refuses a runlist id past its 64-bit runlistIdMask
    runlist[0x3e] = 64;
    assert_eq!(gi_runlist_mask(&export, &runlist, &valid), None);
    assert_eq!(gi_runlist_mask(&export[..56], &runlist, &valid), None);
}

// kfifoGetRunlistBufInfo_IMPL without per-runlist channel RAM (SR-IOV off): 16-byte entries for every channel and
// one TSG per channel; base alignment 1 << kfifoRunlistGetBaseShift (GA100 12, GB202 8, otherwise GA102's 10).
#[test]
fn mig_gi_runlist_buffers_follow_stock_sizes() {
    let mask = 1u64 << 0 | 1 << 9;
    let gb202 = RunlistPlan::new(mask, 2048, 0x1b, 2).unwrap();
    assert_eq!(
        (gb202.size, gb202.align, gb202.stride),
        (0x1_0000, 0x100, 0x1_0000)
    );
    assert_eq!(gb202.bytes(), 4 * 0x1_0000);
    let ga100 = RunlistPlan::new(mask, 3, 0x17, 0).unwrap();
    assert_eq!(
        (ga100.size, ga100.align, ga100.stride),
        (96, 0x1000, 0x1000)
    );
    assert_eq!(RunlistPlan::new(mask, 3, 0x18, 0).unwrap().align, 0x400);
    assert_eq!(RunlistPlan::new(mask, 0, 0x1b, 2), None);
    assert_eq!(RunlistPlan::new(0, 2048, 0x1b, 2).unwrap().bytes(), 0);

    let base = 0x17_b0a0_0000;
    let b = gb202.buffer(base, 9, 1);
    assert_eq!(b.base, base + 3 * 0x1_0000);
    assert_eq!((b.actual_size, b.alignment), (0x1_0000, 0x100));
    // ADDR_FBMEM, NV_MEMORY_WRITECOMBINED (kfifoRunlistGetBufAllocParams_IMPL)
    assert_eq!((b.address_space, b.cpu_cache_attrib), (2, 2));
    assert_eq!(gb202.buffer(base, 0, 0).base, base);
    assert_eq!(gb202.buffer(base, 0, 1).base, base + 0x1_0000);
    assert_eq!(gb202.buffer(base, 9, 0).base, base + 2 * 0x1_0000);
}

// HW-MIG15 (r34): the promoted buffers sat in the kernel pool at 0x17b3ec4000, outside GI swizz 3, and GSP-RM never
// answered the CI create. Stock carves them from the GI's ctx buf pool, inside the GI's own memory.
#[test]
fn mig_gi_runlist_block_is_carved_from_the_gi_extent() {
    let plan = RunlistPlan::new(0x2_2221, 2048, 0x1b, 2).unwrap();
    assert_eq!(plan.bytes(), 0xa_0000);
    let gi = Extent {
        base: 0x5_e000_0000,
        last: 0xb_bfff_ffff,
    };
    assert_eq!(
        plan.block_in(gi),
        Some(Extent {
            base: 0x5_e000_0000,
            last: 0x5_e009_ffff,
        })
    );
    // an unaligned start is aligned up, and the block still has to end inside the GI
    let odd = Extent {
        base: 0x5_e000_0010,
        last: 0x5_e00a_00ff,
    };
    assert_eq!(plan.block_in(odd).map(|b| b.base), Some(0x5_e000_0100));
    let short = Extent {
        last: 0x5_e00a_00fe,
        ..odd
    };
    assert_eq!(plan.block_in(short), None);
    let pool = Extent {
        base: 0x17_b0a0_0000,
        last: 0x17_d09f_ffff,
    };
    assert!(plan
        .block_in(gi)
        .is_some_and(|b| !overlaps(pool, b.base, plan.bytes())));
    assert_eq!(
        RunlistPlan::new(0, 2048, 0x1b, 2).unwrap().block_in(gi),
        None
    );
}

// gpuInitVmmuInfo and kmigmgrLoadStaticInfo_KERNEL: the two controls that give the GI's memory
// (kmemsysSwizzIdToVmmuSegmentsRange_GH100, also GB202), 15 { lo, hi } segment ranges.
#[test]
fn mig_gi_extent_controls_are_stock_and_traced() {
    use super::mig_gi::{SWIZZ_RANGES_BYTES, SWIZZ_RANGES_CMD, VMMU_SEGMENT_CMD};
    assert_eq!(
        (VMMU_SEGMENT_CMD, SWIZZ_RANGES_CMD),
        (0x2080_017e, 0x2080_0a66)
    );
    assert_eq!(SWIZZ_RANGES_BYTES, 240);
    assert!(rpc_traced_control(VMMU_SEGMENT_CMD) && rpc_traced_control(SWIZZ_RANGES_CMD));
}

// kmigmgrAllocGPUInstanceHandles_IMPL (kernel_mig_manager.c:742-779): rmapiutilAllocClientAndDeviceHandles
// (rmapi_utils.c:42-117), then the AMPERE_SMC_PARTITION_REF with the swizzId under that subdevice. The
// _kmigmgrAllocThirdPartyP2PObject that follows (:698-736) never reaches GSP-RM: NV50_THIRD_PARTY_P2P has no
// RS_FLAGS_ALLOC_RPC_TO_* (resource_list.h:757-766, AMPERE_SMC_PARTITION_REF has RPC_TO_ALL) and
// thirdpartyp2pConstruct sends no RPC, so GSP-RM answers a 0x503c alloc with NV_ERR_INVALID_CLASS (0x22, r59)
#[test]
fn mig_gi_handles_are_the_stock_client_and_subscription_sent_to_gsp() {
    use super::mig_gi::{
        gi_handle_alloc, gi_handle_client, GiAlloc, GI_DEVICE, GI_HANDLE_ALLOCS,
        GI_HANDLE_PARAM_BYTES, GI_SUBDEVICE, GI_SUBSCRIPTION,
    };
    let c = gi_handle_client(3).unwrap();
    let want = [
        (0, c, 0u32, 120usize),
        (c, GI_DEVICE, 0x80, 0x38),
        (GI_DEVICE, GI_SUBDEVICE, 0x2080, 4),
        (GI_SUBDEVICE, GI_SUBSCRIPTION, 0xc637, 16),
    ];
    assert_eq!(GI_HANDLE_ALLOCS, want.len());
    for (step, &(parent, object, class, len)) in want.iter().enumerate() {
        let mut p = [0xa5u8; GI_HANDLE_PARAM_BYTES];
        let a = gi_handle_alloc(3, step, &mut p).unwrap();
        let alloc = GiAlloc {
            client: c,
            parent,
            object,
            class,
            len,
        };
        assert_eq!(a, alloc, "step {step}");
        let set: &[(usize, u32)] = match step {
            // NV0000_ALLOC_PARAMETERS as the golden client is sent: hClient, processID
            0 => &[(0, c), (4, u32::MAX)],
            // NV0080_ALLOC_PARAMETERS: deviceId 0, hClientShare the GI's client
            1 => &[(4, c)],
            // NVC637_ALLOCATION_PARAMETERS: capDescriptor 0 (kernel), swizzId
            3 => &[(8, 3)],
            _ => &[],
        };
        let mut words = vec![0u32; len / 4];
        for &(o, v) in set {
            words[o / 4] = v;
        }
        let got: Vec<u32> = (0..len / 4).map(|i| idx::u32(&p, i * 4)).collect();
        assert_eq!(got, words, "step {step}");
    }
    for step in GI_HANDLE_ALLOCS..GI_HANDLE_ALLOCS + 4 {
        assert_eq!(
            gi_handle_alloc(3, step, &mut [0; GI_HANDLE_PARAM_BYTES]),
            None
        );
    }
    assert_eq!(gi_handle_alloc(3, 0, &mut [0; 8]), None);
    assert_eq!(gi_handle_client(15), None);
    // one client per GI, apart from the golden client (0xc1e0f001) and GSP-RM's internal client
    let clients: Vec<u32> = (0..15).map(|s| gi_handle_client(s).unwrap()).collect();
    for (i, &a) in clients.iter().enumerate() {
        assert!(a != 0xc1e0_f001 && a >> 24 == 0xc1, "{a:#x}");
        assert!(clients[i + 1..].iter().all(|&b| b != a));
    }
}

// _kmigmgrProcessGPUInstanceEntry (kernel_mig_manager.c:7496-7620), steps 5 and 6: CPU-RM drops the GI (and its
// handles) before GSP-RM deletes it, so the swizzIds come from the request
#[test]
fn mig_gi_deletes_are_read_from_the_request() {
    use super::mig_gi::set_partitions_deletes;
    let mut p = vec![0u8; MIG_SET_BYTES];
    idx::put_u32(&mut p, 0, 3);
    let entry = |p: &mut [u8], i: usize, swizz: u32, valid: u8| {
        idx::put_u32(p, 8 + i * 48, swizz);
        p[8 + i * 48 + 24] = valid;
    };
    entry(&mut p, 0, 3, 1);
    entry(&mut p, 1, 5, 0);
    entry(&mut p, 2, 0xffff_ffff, 0);
    entry(&mut p, 3, 7, 0); // past partitionCount
    assert_eq!(set_partitions_deletes(&p), 1 << 5);
    idx::put_u32(&mut p, 0, 4);
    assert_eq!(set_partitions_deletes(&p), 1 << 5 | 1 << 7);
    assert_eq!(set_partitions_deletes(&p[..MIG_SET_BYTES - 1]), 0);
}

#[test]
fn mig_partitionable_is_sent_once_per_boot_and_only_on_mig_chips() {
    let regions = [fb(0, MIG3_HEAP_LIMIT, 0)];
    assert!(mig_capable(0x17, 0) && mig_capable(0x18, 0) && mig_capable(0x1b, 2));
    for (arch, imp) in [
        (0x17, 2),
        (0x19, 2),
        (0x1a, 0),
        (0x1b, 3),
        (0x16, 4),
        (0x14, 0),
    ] {
        assert!(!mig_capable(arch, imp), "{arch:#x} {imp}");
    }
    let mut m = Partitionable::default();
    assert_eq!(m.request(false, &regions, MIG3_FLOOR), Ok(None));
    assert_eq!(m.programmed(), None);
    assert!(m.request(true, &regions, MIG3_FLOOR).unwrap().is_some());
    // a second request in the same boot sends nothing, whatever the first one's outcome
    assert_eq!(m.request(true, &regions, MIG3_FLOOR), Ok(None));
    let mut p = [0u8; PARTITIONABLE_MEM_BYTES];
    idx::put_u64(&mut p, 24, 1);
    assert_eq!(m.finish(&p), None);
    assert_eq!(m.programmed(), None);
    idx::put_u64(&mut p, 32, 0x17_afff_ffff);
    let want = Extent {
        base: 1,
        last: 0x17_afff_ffff,
    };
    assert_eq!(m.finish(&p), Some(want));
    assert_eq!(m.programmed(), Some(want));
    // a failed computation also uses up the boot's one attempt
    let mut m = Partitionable::default();
    assert!(m.request(true, &[], MIG3_FLOOR).is_err());
    assert_eq!(m.request(true, &regions, MIG3_FLOOR), Ok(None));
}

#[test]
fn mig_partitionable_overlap_is_any_shared_byte() {
    let r = Extent {
        base: 0x1000,
        last: 0x1fff,
    };
    assert!(!overlaps(r, 0, 0x1000)); // ends where the range starts
    assert!(overlaps(r, 0, 0x1001)); // one byte in
    assert!(overlaps(r, 0x1fff, 1));
    assert!(!overlaps(r, 0x2000, 0x1000)); // starts past the end
    assert!(!overlaps(r, 0x1800, 0)); // nothing
    assert!(overlaps(r, 0x800, u64::MAX)); // saturates, no wrap
                                           // the archived pool against the range stock would compute for it: no overlap
    let range = Extent {
        base: 0,
        last: MIG3_FLOOR - 1,
    };
    assert!(!overlaps(range, MIG3_FLOOR, 0x2000_0000));
    assert!(overlaps(range, MIG3_FLOOR - 0x1000, 0x2000));
}

#[test]
fn mig_gi_swizz_extent_uses_absolute_inclusive_segments() {
    let programmed = Extent {
        base: 0x20_0000, // A nonzero aligned start consumes another segment.
        last: 0xbf_ffff, // An aligned exclusive end consumes one at the top.
    };
    let segment = 0x20_0000;
    let mut ranges = [0; 240];
    idx::put_u64(&mut ranges, 3 * 16, 2);
    idx::put_u64(&mut ranges, 3 * 16 + 8, 4);
    assert_eq!(
        swizz_extent(3, &ranges, segment, programmed),
        Some(Extent {
            base: 0x40_0000,
            last: 0x9f_ffff,
        })
    );
    idx::put_u64(&mut ranges, 3 * 16 + 8, 5);
    assert_eq!(swizz_extent(3, &ranges, segment, programmed), None);
    // Swizz 0 is exempt from the segment-count check (AMAP may include an extra segment).
    idx::put_u64(&mut ranges, 8, 4);
    assert_eq!(
        swizz_extent(0, &ranges, segment, programmed),
        Some(Extent {
            base: 0,
            last: 0x9f_ffff,
        })
    );
    idx::put_u64(&mut ranges, 8, u64::MAX);
    assert_eq!(swizz_extent(0, &ranges, segment, programmed), None);
    idx::put_u64(&mut ranges, 3 * 16 + 8, 1);
    assert_eq!(swizz_extent(3, &ranges, segment, programmed), None);
    idx::put_u64(&mut ranges, 3 * 16 + 8, 4);
    assert_eq!(swizz_extent(3, &ranges[..239], segment, programmed), None);
    assert_eq!(swizz_extent(3, &ranges, 0, programmed), None);
    assert_eq!(swizz_extent(15, &ranges, segment, programmed), None);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    Enable(u32),
    Set(u32, bool),
    ClaimAndAllocate(u32, bool),
    Promote(u32),
    FinishAndPublish(u32),
    Invalidate(u32),
    Retire(u32),
    Disable,
}

use Call::*;

#[derive(Default)]
struct Record {
    calls: Vec<Call>,
    instances: Vec<u32>,
    blocked: Option<(u32, NvStatus)>,
    set_failure: Option<(u32, Failure)>,
    promote_failure: Option<Failure>,
}

impl Host for Record {
    fn has_instances(&self) -> bool {
        !self.instances.is_empty()
    }

    fn enable(&mut self, flag: u32) -> Result<(), Failure> {
        self.calls.push(Enable(flag));
        Ok(())
    }

    fn set(&mut self, packet: &mut [u8]) -> Result<(), Failure> {
        assert_eq!(packet.len(), 392);
        assert_eq!(idx::u32(packet, 0), 1);
        assert!(packet[56..].iter().all(|&b| b == 0));
        let swizz = idx::u32(packet, 8);
        let create = packet[32] != 0;
        self.calls.push(Set(swizz, create));
        if let Some((id, failure)) = self.set_failure
            && id == swizz
        {
            return Err(failure);
        }
        if create {
            idx::put_u32(packet, 8, swizz - 100);
            packet[12..28].fill(swizz as u8);
        } else {
            assert_eq!(packet[12..28], [swizz as u8 + 100; 16]);
        }
        Ok(())
    }

    fn claim_and_allocate(&mut self, entry: Entry<'_>, first: bool) -> Result<(), Failure> {
        let swizz = entry.swizz();
        assert_eq!(entry.flag(), 3);
        self.calls.push(ClaimAndAllocate(swizz, first));
        Ok(())
    }

    fn promote(&mut self, swizz: u32) -> Result<(), Failure> {
        self.calls.push(Promote(swizz));
        self.promote_failure.map_or(Ok(()), Err)
    }

    fn finish_and_publish(&mut self, swizz: u32) -> Result<(), Failure> {
        self.calls.push(FinishAndPublish(swizz));
        self.instances.push(swizz);
        Ok(())
    }

    fn invalidate(&mut self, swizz: u32) -> Result<(), Failure> {
        self.calls.push(Invalidate(swizz));
        if let Some((id, status)) = self.blocked
            && id == swizz
        {
            return Err(Failure::Rejected(status));
        }
        self.instances.retain(|&id| id != swizz);
        Ok(())
    }

    fn retire(&mut self, swizz: u32) {
        self.calls.push(Retire(swizz));
    }

    fn disable(&mut self) -> Result<(), Failure> {
        self.calls.push(Disable);
        Ok(())
    }
}

fn batch(entries: &[(u32, bool)]) -> [u8; MIG_SET_BYTES] {
    let mut params = [0; MIG_SET_BYTES];
    idx::put_u32(&mut params, 0, entries.len() as u32);
    for (i, &(swizz, create)) in entries.iter().enumerate() {
        let off = 8 + i * 48;
        idx::put_u32(&mut params, off, swizz);
        params[off + 4..off + 20].fill(if create { 0 } else { swizz as u8 + 100 });
        idx::put_u32(&mut params, off + 20, 3);
        params[off + 24] = u8::from(create);
    }
    params
}

fn run(lifecycle: &mut Lifecycle, host: &mut Record, params: &mut [u8]) -> Result<(), Failure> {
    lifecycle.dispatch(host, params, &mut [0xff; MIG_SET_BYTES])
}

#[test]
fn mig_gi_first_and_subsequent_create_promote_before_publishing() {
    let mut host = Record::default();
    let mut params = batch(&[(103, true), (104, true)]);
    run(&mut Lifecycle::default(), &mut host, &mut params).unwrap();
    assert_eq!(
        host.calls,
        [
            Enable(3),
            Set(103, true),
            ClaimAndAllocate(3, true),
            Promote(3),
            FinishAndPublish(3),
            Set(104, true),
            ClaimAndAllocate(4, false),
            Promote(4),
            FinishAndPublish(4),
        ]
    );
    assert_eq!(idx::u32(&params, 8), 3);
    assert_eq!(&params[12..28], &[103; 16]);
    assert_eq!(idx::u32(&params, 56), 4);
    assert_eq!(&params[60..76], &[104; 16]);
}

#[test]
fn mig_gi_nonlast_and_last_delete() {
    let mut host = Record {
        instances: vec![3, 4],
        ..Record::default()
    };
    run(
        &mut Lifecycle::default(),
        &mut host,
        &mut batch(&[(3, false), (4, false)]),
    )
    .unwrap();
    assert_eq!(
        host.calls,
        [
            Invalidate(3),
            Set(3, false),
            Retire(3),
            Invalidate(4),
            Set(4, false),
            Retire(4),
            Disable,
        ]
    );
}

#[test]
fn mig_gi_live_reference_refuses_before_firmware_delete() {
    let mut host = Record {
        instances: vec![3],
        blocked: Some((3, status::STATE_IN_USE)),
        ..Record::default()
    };
    assert_eq!(
        run(
            &mut Lifecycle::default(),
            &mut host,
            &mut batch(&[(3, false)])
        ),
        Err(Failure::Rejected(status::STATE_IN_USE))
    );
    assert_eq!(host.calls, [Invalidate(3)]);
    assert_eq!(host.instances, [3]);
}

#[test]
fn mig_gi_confirmed_create_failure_deletes_with_reply_identity() {
    let failure = Failure::Rejected(status::NO_MEMORY);
    let mut host = Record {
        promote_failure: Some(failure),
        ..Record::default()
    };
    assert_eq!(
        run(
            &mut Lifecycle::default(),
            &mut host,
            &mut batch(&[(103, true)])
        ),
        Err(failure)
    );
    assert_eq!(
        host.calls,
        [
            Enable(3),
            Set(103, true),
            ClaimAndAllocate(3, true),
            Promote(3),
            Invalidate(3),
            Set(3, false),
            Retire(3),
            Disable,
        ]
    );
}

#[test]
fn mig_gi_published_timeout_quarantines_without_retry_or_compensation() {
    let timeout = Failure::Unknown(status::TIMEOUT);
    let mut host = Record {
        set_failure: Some((104, timeout)),
        ..Record::default()
    };
    let mut lifecycle = Lifecycle::default();
    assert_eq!(
        run(
            &mut lifecycle,
            &mut host,
            &mut batch(&[(103, true), (104, true)])
        ),
        Err(timeout)
    );
    assert_eq!(
        host.calls,
        [
            Enable(3),
            Set(103, true),
            ClaimAndAllocate(3, true),
            Promote(3),
            FinishAndPublish(3),
            Set(104, true),
        ]
    );
    host.calls.clear();
    assert_eq!(
        run(&mut lifecycle, &mut host, &mut batch(&[(3, false)])),
        Err(Failure::Unknown(status::INVALID_STATE))
    );
    assert!(host.calls.is_empty());
}

#[test]
fn mig_gi_delete_rejection_does_not_release_or_restore_legacy() {
    let mut lifecycle = Lifecycle::default();
    let status = status::INVALID_ARGUMENT;
    let mut host = Record {
        instances: vec![3],
        set_failure: Some((3, Failure::Rejected(status))),
        ..Record::default()
    };
    assert_eq!(
        run(&mut lifecycle, &mut host, &mut batch(&[(3, false)])),
        Err(Failure::Desynchronized(status))
    );
    assert_eq!(
        run(&mut lifecycle, &mut host, &mut batch(&[(104, true)])),
        Err(Failure::Desynchronized(status::INVALID_STATE))
    );
    assert_eq!(host.calls, [Invalidate(3), Set(3, false)]);
}

#[test]
fn mig_gi_rejected_first_create_restores_without_deleting() {
    let failure = Failure::Rejected(status::INVALID_ARGUMENT);
    let mut host = Record {
        set_failure: Some((103, failure)),
        ..Record::default()
    };
    assert_eq!(
        run(
            &mut Lifecycle::default(),
            &mut host,
            &mut batch(&[(103, true)])
        ),
        Err(failure)
    );
    assert_eq!(host.calls, [Enable(3), Set(103, true), Disable]);
}

#[test]
fn mig_gi_published_promotion_timeout_does_not_invalidate_backing() {
    let timeout = Failure::Unknown(status::TIMEOUT);
    let mut host = Record {
        promote_failure: Some(timeout),
        ..Record::default()
    };
    assert_eq!(
        run(
            &mut Lifecycle::default(),
            &mut host,
            &mut batch(&[(103, true)])
        ),
        Err(timeout)
    );
    assert_eq!(
        host.calls,
        [
            Enable(3),
            Set(103, true),
            ClaimAndAllocate(3, true),
            Promote(3)
        ]
    );
}

#[test]
fn mig_gi_batch_compensates_completed_entries_in_forward_order() {
    let failure = Failure::Rejected(status::OUT_OF_RANGE);
    let mut host = Record {
        set_failure: Some((105, failure)),
        ..Record::default()
    };
    let mut params = batch(&[(103, true), (104, true), (105, true)]);
    assert_eq!(
        run(&mut Lifecycle::default(), &mut host, &mut params),
        Err(failure)
    );
    assert_eq!(
        host.calls,
        [
            Enable(3),
            Set(103, true),
            ClaimAndAllocate(3, true),
            Promote(3),
            FinishAndPublish(3),
            Set(104, true),
            ClaimAndAllocate(4, false),
            Promote(4),
            FinishAndPublish(4),
            Set(105, true),
            Invalidate(3),
            Set(3, false),
            Retire(3),
            Invalidate(4),
            Set(4, false),
            Retire(4),
            Disable,
        ]
    );
    assert_eq!([params[32], params[80], params[128]], [1, 1, 1]);
}
