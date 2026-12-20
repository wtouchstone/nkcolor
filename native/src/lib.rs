use std::slice;
use std::sync::OnceLock;

mod analysis;
mod autocrop;
mod banding;
mod builder;
mod chart;
mod codecs;
mod dee;
mod edit;
mod emulation;
mod formats;
mod dust_cnn;
mod dust_tree;
mod fringe;
mod gpu;
mod heal;
// Unused re-exports are the vendor's public API (`complete_with`); keep them.
#[allow(unused_imports)]
#[path = "../third_party/artcraft-inpaint/inpaint.rs"]
mod inpaint;
mod lch;
mod npy;
mod parallel;
mod pixels;
mod prepare;
mod precalibration;
mod roll;
mod rolloff;
mod slides;
pub mod stream_scan;

#[unsafe(no_mangle)]
pub extern "C" fn nkcolor_cpu_threads() -> u32 {
    parallel::threads() as u32
}

const ATAN_BYTES: &[u8] = include_bytes!("../../src/nkcolor/assets/nikon/cml4/lch-atan-u16le.bin");
const SINCOS_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/lch-sincos-i16le.bin");
const RECIPROCAL_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/lch-reciprocal-u16le.bin");
const S1_INPUT_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/cml4-stage1-input-lut0.bin");
const S1_CLUT_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/cml4-stage1-clut0.bin");
const S1_OUTPUT_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/cml4-stage1-output-lut0.bin");
const LS8000_S1_INPUT_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/cml4-ls8000-stage1-input-lut0.bin");
const LS8000_S1_CLUT_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/cml4-ls8000-stage1-clut0.bin");
const LS8000_S1_OUTPUT_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/cml4-ls8000-stage1-output-lut0.bin");
const S2_INPUT_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/cml4-stage2-input-lut0.bin");
const S2_CLUT_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/cml4-stage2-clut0.bin");
const S2_OUTPUT_BYTES: &[u8] =
    include_bytes!("../../src/nkcolor/assets/nikon/cml4/cml4-stage2-output-lut0.bin");

struct Tables {
    atan: Vec<u16>,
    sincos: Vec<i16>,
    reciprocal: Vec<u16>,
    s1_input: Vec<u16>,
    s1_clut: Vec<u16>,
    s1_output: Vec<u16>,
    ls8000_s1_input: Vec<u16>,
    ls8000_s1_clut: Vec<u16>,
    ls8000_s1_output: Vec<u16>,
    s2_input: Vec<u16>,
    s2_clut: Vec<u16>,
    s2_output: Vec<u16>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

fn i16s(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

fn tables() -> &'static Tables {
    TABLES.get_or_init(|| Tables {
        atan: u16s(ATAN_BYTES),
        sincos: i16s(SINCOS_BYTES),
        reciprocal: u16s(RECIPROCAL_BYTES),
        s1_input: u16s(S1_INPUT_BYTES),
        s1_clut: u16s(S1_CLUT_BYTES),
        s1_output: u16s(S1_OUTPUT_BYTES),
        ls8000_s1_input: u16s(LS8000_S1_INPUT_BYTES),
        ls8000_s1_clut: u16s(LS8000_S1_CLUT_BYTES),
        ls8000_s1_output: u16s(LS8000_S1_OUTPUT_BYTES),
        s2_input: u16s(S2_INPUT_BYTES),
        s2_clut: u16s(S2_CLUT_BYTES),
        s2_output: u16s(S2_OUTPUT_BYTES),
    })
}

#[inline]
fn lut(table: &[u16], channel: usize, value: u16) -> u16 {
    table[channel * 65_536 + value as usize]
}

#[inline]
fn clut_node(table: &[u16], x: usize, y: usize, z: usize) -> [i32; 3] {
    let start = ((x * 32 + y) * 32 + z) * 4;
    [
        (table[start] as i32) >> 1,
        (table[start + 1] as i32) >> 1,
        (table[start + 2] as i32) >> 1,
    ]
}

#[inline]
fn lerp(a: [i32; 3], b: [i32; 3], fraction: i32) -> [i32; 3] {
    [
        a[0] + (((b[0] - a[0]) * fraction) >> 15),
        a[1] + (((b[1] - a[1]) * fraction) >> 15),
        a[2] + (((b[2] - a[2]) * fraction) >> 15),
    ]
}

#[inline]
fn axis(value: u16) -> (usize, i32) {
    let packed = (value as u64).wrapping_mul(0x1f001f).wrapping_add(0x10000);
    (
        (packed >> 32) as usize,
        ((packed & 0xffff_ffff) >> 17) as i32,
    )
}

#[inline]
fn trilinear(table: &[u16], pixel: [u16; 3]) -> [u16; 3] {
    let (x, fx) = axis(pixel[0]);
    let (y, fy) = axis(pixel[1]);
    let (z, fz) = axis(pixel[2]);
    let x1 = (x + 1).min(31);
    let y1 = (y + 1).min(31);
    let z1 = (z + 1).min(31);
    let z0 = lerp(
        lerp(clut_node(table, x, y, z), clut_node(table, x1, y, z), fx),
        lerp(clut_node(table, x, y1, z), clut_node(table, x1, y1, z), fx),
        fy,
    );
    let z1v = lerp(
        lerp(clut_node(table, x, y, z1), clut_node(table, x1, y, z1), fx),
        lerp(
            clut_node(table, x, y1, z1),
            clut_node(table, x1, y1, z1),
            fx,
        ),
        fy,
    );
    let result = lerp(z0, z1v, fz);
    [
        ((result[0] << 1) & 0xffff) as u16,
        ((result[1] << 1) & 0xffff) as u16,
        ((result[2] << 1) & 0xffff) as u16,
    ]
}

#[inline]
fn rescale(code: u16) -> i64 {
    let value = (code as u64).wrapping_sub(8192).wrapping_mul(65_535);
    let product = value.wrapping_mul(87_384);
    ((product >> 32) + ((product & 0xffff_ffff) >> 31)) as i64
}

#[inline]
fn rounded_hypot(a: i64, b: i64) -> u16 {
    let squared = a * a + b * b;
    let mut root = (squared as f64).sqrt() as i64;
    if root * root > squared {
        root -= 1;
    }
    if (root + 1) * (root + 1) <= squared {
        root += 1;
    }
    (root + i64::from(squared - root * root > root)) as u16
}

#[inline]
fn hue(a: i64, b: i64, atan: &[u16]) -> u16 {
    if a == 0 && b > 0 {
        return 16_384;
    }
    if a < 0 && b == 0 {
        return 32_768;
    }
    if a == 0 && b < 0 {
        return 49_152;
    }
    if a == 0 && b == 0 {
        return 0;
    }
    let aa = a.abs();
    let bb = b.abs();
    let high = aa.max(bb);
    let low = aa.min(bb);
    let angle = atan[((low << 13) / high) as usize] as i64;
    let a_major = aa >= bb;
    let value = if a > 0 && b > 0 {
        if a_major { angle } else { 16_384 - angle }
    } else if a < 0 && b > 0 {
        if a_major {
            32_768 - angle
        } else {
            16_384 + angle
        }
    } else if a < 0 && b < 0 {
        if a_major {
            32_768 + angle
        } else {
            49_152 - angle
        }
    } else if a > 0 && b < 0 {
        if a_major {
            65_536 - angle
        } else {
            49_152 + angle
        }
    } else {
        0
    };
    (value & 0xffff) as u16
}

#[inline]
fn lab_to_lch(pixel: [u16; 3], atan: &[u16]) -> [u16; 3] {
    let a = rescale(pixel[1]) - 32_768;
    let b = rescale(pixel[2]) - 32_768;
    [pixel[0], rounded_hypot(a, b), hue(a, b, atan)]
}

#[inline]
fn trunc_q15(product: i64) -> i64 {
    if product < 0 {
        -((-product) >> 15)
    } else {
        product >> 15
    }
}

#[inline]
fn lch_to_lab(pixel: [u16; 3], sincos: &[i16], reciprocal: &[u16]) -> [u16; 3] {
    let chroma = pixel[1] as i64;
    let hue = pixel[2] as usize;
    let used = chroma.min(reciprocal[hue] as i64);
    let a = trunc_q15(sincos[hue * 2 + 1] as i64 * used);
    let b = trunc_q15(sincos[hue * 2] as i64 * used);
    [pixel[0], (32_768 + a) as u16, (32_768 + b) as u16]
}

#[inline]
fn apply_pixel(pixel: [u16; 3], t: &Tables, variant: u8) -> [u16; 3] {
    let (s1_input, s1_clut, s1_output) = if variant == 1 {
        (&t.ls8000_s1_input, &t.ls8000_s1_clut, &t.ls8000_s1_output)
    } else {
        (&t.s1_input, &t.s1_clut, &t.s1_output)
    };
    let mut working = [
        lut(s1_input, 0, pixel[0]),
        lut(s1_input, 1, pixel[1]),
        lut(s1_input, 2, pixel[2]),
    ];
    working = trilinear(s1_clut, working);
    working = lab_to_lch(working, &t.atan);
    working = [
        lut(s1_output, 0, working[0]),
        lut(s1_output, 1, working[1]),
        lut(s1_output, 2, working[2]),
    ];
    working[0] = lut(&t.s2_input, 0, working[0]);
    working[1] = lut(&t.s2_input, 1, working[1]);
    working = lch_to_lab(working, &t.sincos, &t.reciprocal);
    working = trilinear(&t.s2_clut, working);
    [
        lut(&t.s2_output, 0, working[0]),
        lut(&t.s2_output, 1, working[1]),
        lut(&t.s2_output, 2, working[2]),
    ]
}

/// Apply Nikon's captured CML4 transform to interleaved RGB16 pixels.
///
/// Returns zero on success and one for an invalid pointer.
///
/// # Safety
///
/// `source` and `output` must each address at least `pixels * 3` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_cml4_apply(
    source: *const u16,
    output: *mut u16,
    pixels: usize,
) -> i32 {
    unsafe { nkcolor_cml4_apply_variant(source, output, pixels, 0) }
}

/// Apply one captured Nikon scanner CML4 transform.
///
/// Variant zero uses the LS-50/LS-5000 input profile. Variant one uses the
/// LS-8000 input profile. Both use the captured Nikon sRGB output stage.
///
/// # Safety
///
/// `source` and `output` must each address at least `pixels * 3` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_cml4_apply_variant(
    source: *const u16,
    output: *mut u16,
    pixels: usize,
    variant: u8,
) -> i32 {
    if source.is_null() || output.is_null() {
        return 1;
    }
    if variant > 1 {
        return 2;
    }
    let source = unsafe { slice::from_raw_parts(source, pixels.saturating_mul(3)) };
    let output = unsafe { slice::from_raw_parts_mut(output, pixels.saturating_mul(3)) };
    let t = tables();
    for (input, result) in source.chunks_exact(3).zip(output.chunks_exact_mut(3)) {
        let pixel = apply_pixel([input[0], input[1], input[2]], t, variant);
        result.copy_from_slice(&pixel);
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn nkcolor_cml4_version() -> u32 {
    1
}
