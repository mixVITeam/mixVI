//! The console's quad sample mask (`Options::quad_sample_mask`,
//! `lower::sample_mask`): the low bits of `SV_Position` pick the pixel's bit
//! of the draw's mask, and a clear one discards (from BareMetalVI 41f52b2d,
//! PR #688). These tests look at the translation and run on any host.

use super::container::SigElement;
use super::lower::sample_mask::quad_discards;
use super::lower::{self, Mac};
use super::USER_QUAD_SAMPLE_MASK;
use crate::native::{HwStage, NativeProgram, RootType, StageIo};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// `v_mov_b32 v<dst>, <src>` (128 + k: the constant k; 256 + n: VGPR n).
const fn v_mov(dst: u8, src: u32) -> u32 {
    0x7E00_0200 | (dst as u32) << 17 | src
}

fn element(name: &str, kind: u8, comp: u8, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp,
        interp: 4,
        row: Some(0),
        col: 0,
        cols,
        usage: 0,
        half: false,
    }
}

/// A pixel program: four constants to render target 0.
fn colour() -> Vec<u32> {
    let mut w: Vec<u32> = (0..4).map(|k| v_mov(k, 128 + u32::from(k))).collect();
    w.extend([0xF800_180F, 0x0302_0100]); // exp mrt0, v0, v1, v2, v3 done vm
    w.push(S_ENDPGM);
    w
}

fn pixel(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `pixel(&colour())` with `inputs` for its signature, translated for a draw
/// whose quad sample mask the shader reads or not.
fn lowered(native: &NativeProgram, inputs: Vec<SigElement>, quad_sample_mask: bool) -> lower::Lowered {
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, native).unwrap();
    lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs,
        outputs: vec![element("SV_Target", 16, 9, 4)],
        prims: vec![],
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac: Mac { quad_sample_mask, ..Mac::default() },
    })
    .unwrap()
}

/// The translation's user data that the host fills with the quad sample
/// mask.
fn masks(l: &lower::Lowered) -> Vec<super::UserData> {
    l.user_data
        .iter()
        .copied()
        .filter(|u| u.root == RootType::Other(USER_QUAD_SAMPLE_MASK))
        .collect()
}

/// With the setting the pixel program reads the draw's quad mask and
/// discards on it, with or without a position of its own; without it, the
/// same program has neither the user data nor a discard.
#[test]
fn a_quad_sample_mask_makes_the_pixel_program_discard_outside_it() {
    let native = pixel(&colour());
    for position in [false, true] {
        let inputs = if position { vec![element("SV_Position", 3, 9, 4)] } else { vec![] };
        let before = quad_discards();
        let off = lowered(&native, inputs.clone(), false);
        assert_eq!(quad_discards(), before, "position={position}");
        let on = lowered(&native, inputs, true);
        assert_eq!(quad_discards() - before, 1, "position={position}");
        assert!(masks(&off).is_empty(), "position={position}: {}", off.user_data.len());
        assert_eq!(
            masks(&on),
            [super::UserData {
                index: 4,
                slot: 0,
                root: RootType::Other(USER_QUAD_SAMPLE_MASK),
                dword: 0,
            }],
            "position={position}"
        );
        assert_ne!(on.dxil, off.dxil, "position={position}");
    }
}
