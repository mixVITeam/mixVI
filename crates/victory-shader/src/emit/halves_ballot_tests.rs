//! `EXEC` ballots in halves (`lower::exec_half_ballot`; hand port of
//! 0xjohnnydev/macbox-gdk d3681595): a wave64 compute program split into
//! 32-lane host waves takes the ballot behind its intra-half cross-lane
//! operations (`dpp`, `ds_swizzle_b32`, `ds_bpermute_b32`) in `EXEC`'s
//! defining block, never inside a structurised branch: the Metal IR converter
//! folds an in-branch `waveActiveBallot` to `true`, which counts lanes the
//! branch never entered.

use super::halves_local_tests::{PROLOGUE, S_ENDPGM, native, sop1, store, vop2};
use super::lower;
use crate::{gfx10, io, ir, resource, structure};

const EXEC: u8 = 126;
/// `s_mov_b64 s[2:3], exec` and `s_mov_b64 exec, s[2:3]`: save and restore.
const SAVE_EXEC: u32 = sop1(2, 0x04, EXEC);
const RESTORE_EXEC: u32 = sop1(EXEC, 0x04, 2);
/// `v_cmpx_lt_u32 exec, 5, v0`: lanes 6 and up.
const NARROW_EXEC: u32 = 0x7DA2_0085;
/// `v_mov_b32 v1, 1`, `v_mov_b32 v3, 0`: a value to move between lanes.
const V1_IS_1: u32 = 0x7E02_0281;
const V3_IS_0: u32 = 0x7E06_0280;
/// `s_cbranch_execz +n` words.
const fn execz(n: u32) -> u32 {
    0xBF88_0000 | n
}

/// `op` behind an `s_cbranch_execz` that the lanes `EXEC` keeps leave over,
/// with the result stored: the operation runs in a structurised branch.
fn in_a_branch(op: &[u32]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([V1_IS_1, V3_IS_0, SAVE_EXEC, NARROW_EXEC, execz(op.len() as u32)]);
    w.extend_from_slice(op);
    w.extend([RESTORE_EXEC]);
    w.extend(store(2, 0));
    w.push(S_ENDPGM);
    w
}

/// `v_add_nc_u32 v2, v1, v1` fetched by DPP, `row_xmask:4` (its second
/// word): the operation, then its DPP fetch.
const ADD_BY_ROW_XMASK: [u32; 2] = [vop2(2, 0x25, 0xFA, 1), 0xFF00_0000 | 0x164 << 8 | 1];

/// The three operations, each reading within its own 32-lane half.
const CASES: [(&str, &[u32]); 3] = [
    // ds_swizzle_b32 v2, v1 offset:0x80B1 (a quad xor-1 swizzle)
    ("ds_swizzle_b32", &[0xD8D4_80B1, 0x0200_0001]),
    // ds_bpermute_b32 v2, v3, v1 (address v3, data v1)
    ("ds_bpermute_b32", &[0xDACC_0000, 0x0200_0103]),
    ("dpp", &ADD_BY_ROW_XMASK),
];

#[test]
fn the_branch_programs_are_what_their_comments_say() {
    let code: Vec<u8> = in_a_branch(&[V1_IS_1, V3_IS_0])
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let all = gfx10::decode(&code)
        .expect("decodes")
        .iter()
        .map(|i| i.text(true))
        .collect::<Vec<_>>()
        .join("\n");
    for want in [
        "s_mov_b64 s[2:3], exec",
        "v_cmpx_lt_u32 exec, 5, v0",
        "s_cbranch_execz",
        "s_mov_b64 exec, s[2:3]",
    ] {
        assert!(all.contains(want), "{want:?} not in:\n{all}");
    }
}

/// A wave64 compute program of one group of 64 threads, lowered in halves.
fn lowered_in_halves(words: &[u32]) -> lower::Lowered {
    let native = native(words, 64, 0);
    let p = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        narrow_waves: false,
        halves_local: lower::HalvesLocal::default(),
        mac: Default::default(),
        host_wave32: true,
    })
    .unwrap_or_else(|e| panic!("lower failed: {e}"))
}

/// The block of the one written `waveActiveBallot`, and whether the
/// operation's read is in another (the branch's) block.
#[test]
fn wave64_halves_hoist_exec_ballots_out_of_divergent_branches() {
    for (name, op) in CASES {
        let l = lowered_in_halves(&in_a_branch(op));
        assert!(
            !l.wave_ballot_blocks.is_empty(),
            "{name}: no waveActiveBallot written for the operation's EXEC"
        );
        assert!(
            l.wave_ballot_blocks.iter().all(|&b| b == 0),
            "{name}: the EXEC ballot must be taken in the entry block, got {:?}",
            l.wave_ballot_blocks
        );
    }
}
