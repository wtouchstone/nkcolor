//! Nikon's slide (positive and Kodachrome) tables, CMS off (2026-11-13).
//!
//! The Rust port of `nkcolor.nikon.slides`; the evidence is in
//! `docs/research/36-slide-processing.md`. The scanner module builds one
//! 65,536-entry table per channel, and the host applies it to the raw scan:
//! `P(t, g) = floor((t / 65535)^(1/g) * 65535 + 0.5)`, with a red black level
//! `n` on the LS-50, LS-5000 and LS-9000. The modules' x87 code gives the
//! same tables as this double-precision formula, entry for entry.

use std::slice;

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;

/// One module's slide tables: the double `g` per channel (None keeps the
/// channel as scanned), whether red takes a black level, and whether
/// Kodachrome takes it after the power.
struct Family {
    positive: [Option<u64>; 3],
    kodachrome: [Option<u64>; 3],
    red_black: bool,
    kodachrome_black_after_power: bool,
}

const FAMILIES: [Family; 3] = [
    // LS-50 and LS-5000: LS5000.md3 0x100496d7, 0x100496fc, 0x1004956d
    Family {
        positive: [Some(0x3FF0_7EAE_2E26_2E12), None, Some(0x3FEF_5F5F_5BB0_29FF)],
        kodachrome: [Some(0x3FF3_831F_36D1_F932), Some(0x3FF0_AAAA_A8E0_896D), None],
        red_black: true,
        kodachrome_black_after_power: true,
    },
    // LS-9000: LS9000.md3 0x1005009f-0x100500de, 0x1005022f-0x1005026e
    Family {
        positive: [Some(0x3FF0_295F_AD39_B482), None, Some(0x3FEF_1165_E3B4_9AD2)],
        kodachrome: [Some(0x3FF1_FA3F_4666_EC9E), Some(0x3FF0_295F_AD39_B482), None],
        red_black: true,
        kodachrome_black_after_power: false,
    },
    // LS-4000 and LS-8000: LS8000.md3 0x10045c16-0x10045c89
    Family {
        positive: [None, None, None],
        kodachrome: [
            Some(0x3FF3_0C30_C2EB_7788),
            Some(0x3FF0_7EAE_30D5_5FEE),
            Some(0x3FEC_9249_2309_9A5E),
        ],
        red_black: false,
        kodachrome_black_after_power: false,
    },
];

fn power(code: u32, g: Option<u64>) -> u16 {
    match g {
        None => code as u16,
        Some(bits) => {
            let g = f64::from_bits(bits);
            ((code as f64 / 65535.0).powf(1.0 / g) * 65535.0 + 0.5).floor() as u16
        }
    }
}

/// The three tables (red, green, blue) for `family` (0 LS-50/LS-5000,
/// 1 LS-9000, 2 LS-4000/LS-8000), `film` (0 Positive, 1 Kodachrome) and the
/// red black level `black`.
pub fn tables(family: usize, film: usize, black: u32) -> Option<Vec<u16>> {
    let family = FAMILIES.get(family)?;
    let gammas = match film {
        0 => family.positive,
        1 => family.kodachrome,
        _ => return None,
    };
    let black = if family.red_black { black } else { 0 };
    let after = film == 1 && family.kodachrome_black_after_power;
    let mut out = vec![0u16; 3 * 65_536];
    for (channel, g) in gammas.iter().enumerate() {
        let table = &mut out[channel * 65_536..(channel + 1) * 65_536];
        for (code, value) in table.iter_mut().enumerate() {
            let code = code as u32;
            *value = if channel == 0 && black > 0 {
                if after {
                    (power(code, *g) as u32).saturating_sub(black) as u16
                } else {
                    power(code.saturating_sub(black), *g)
                }
            } else {
                power(code, *g)
            };
        }
    }
    Some(out)
}

/// Write Nikon's slide tables to `output` (3 x 65,536 u16).
///
/// # Safety
///
/// `output` must address 3 x 65,536 writable u16 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_slide_tables(family: u32, film: u32, black: u32, output: *mut u16) -> i32 {
    if output.is_null() {
        return INVALID_POINTER;
    }
    if black > 65_535 {
        return INVALID_ARGUMENT;
    }
    let Some(values) = tables(family as usize, film as usize, black) else {
        return INVALID_ARGUMENT;
    };
    let output = unsafe { slice::from_raw_parts_mut(output, 3 * 65_536) };
    output.copy_from_slice(&values);
    OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ls8000_positive_keeps_the_scan() {
        let values = tables(2, 0, 900).unwrap();
        assert!(values.chunks_exact(65_536).all(|t| t.iter().enumerate().all(|(i, &v)| v as usize == i)));
    }

    #[test]
    fn a_black_level_zeroes_the_red_foot() {
        let values = tables(0, 0, 200).unwrap();
        assert!(values[..=200].iter().all(|&v| v == 0));
        assert!(values[201] > 0);
        // Green is the scan in the Positive mode
        assert_eq!(values[65_536 + 1234], 1234);
    }
}
