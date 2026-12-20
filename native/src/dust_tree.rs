//! Pure-Rust inference for the compact `NKDTRE06` optical dust XGBoost tree ensemble.
//!
//! Uses an 8-byte-per-node sibling-paired flat array with zero platform-specific
//! dependencies so the same code runs on native servers and `wasm32-unknown-unknown`.

use std::sync::OnceLock;

const WEIGHTS_BYTES: &[u8] = include_bytes!("../assets/dust_tree_v6.bin");
const MAGIC: &[u8; 8] = b"NKDTRE06";

#[repr(C)]
#[derive(Clone, Copy)]
struct TreeNode {
    /// Split threshold for internal nodes, or leaf logit weight when `packed == 0`.
    val: f32,
    /// Zero for leaf nodes. For internal nodes:
    /// - bits `0..=6`  (`& 0x7F`): feature index (`< 128`)
    /// - bit  `7`      (`>> 7 & 1`): default-right flag when the feature value is NaN
    /// - bits `8..=31` (`>> 8`): index of the `yes` (`< threshold`) child; `no` is `child_base + 1`
    packed: u32,
}

pub struct DustTreeEnsemble {
    pub n_features: usize,
    #[allow(dead_code)]
    pub n_trees: usize,
    pub base_margin: f32,
    pub prob_threshold: f32,
    pub cascade_t_lo: f32,
    pub cascade_t_hi: f32,
    pub cascade_alpha: f32,
    roots: Vec<u32>,
    nodes: Vec<TreeNode>,
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> &'a [u8] {
        let end = self.pos + n;
        assert!(end <= self.bytes.len(), "unexpected EOF in dust_tree_v6.bin");
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        slice
    }

    fn read_u32(&mut self) -> u32 {
        let b = self.read_exact(4);
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    fn read_f32(&mut self) -> f32 {
        let b = self.read_exact(4);
        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

impl DustTreeEnsemble {
    fn from_bytes(bytes: &[u8]) -> Self {
        let mut r = ByteReader::new(bytes);
        assert_eq!(r.read_exact(8), MAGIC, "invalid dust tree weights magic");
        let n_features = r.read_u32() as usize;
        let n_trees = r.read_u32() as usize;
        let n_nodes = r.read_u32() as usize;
        let base_margin = r.read_f32();
        let prob_threshold = r.read_f32();
        let cascade_t_lo = r.read_f32();
        let cascade_t_hi = r.read_f32();
        let cascade_alpha = r.read_f32();

        let roots_raw = r.read_exact(n_trees * 4);
        let mut roots = Vec::with_capacity(n_trees);
        for ch in roots_raw.chunks_exact(4) {
            let root = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            assert!((root as usize) < n_nodes, "root index out of bounds");
            roots.push(root);
        }

        let nodes_raw = r.read_exact(n_nodes * 8);
        let mut nodes = Vec::with_capacity(n_nodes);
        for ch in nodes_raw.chunks_exact(8) {
            let val = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            let packed = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
            if packed != 0 {
                let feat_idx = (packed & 0x7F) as usize;
                let child_base = (packed >> 8) as usize;
                assert!(feat_idx < n_features, "feature index out of bounds");
                assert!(child_base + 1 < n_nodes, "child index out of bounds");
            }
            nodes.push(TreeNode { val, packed });
        }
        assert_eq!(r.pos, bytes.len(), "trailing bytes in dust_tree_v6.bin");

        Self {
            n_features,
            n_trees,
            base_margin,
            prob_threshold,
            cascade_t_lo,
            cascade_t_hi,
            cascade_alpha,
            roots,
            nodes,
        }
    }
}

static MODEL: OnceLock<DustTreeEnsemble> = OnceLock::new();

pub fn model() -> &'static DustTreeEnsemble {
    MODEL.get_or_init(|| DustTreeEnsemble::from_bytes(WEIGHTS_BYTES))
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-clamped).exp())
}

/// Evaluate the raw log-odds margin for one candidate feature vector.
#[inline]
pub fn predict_margin(feats: &[f32]) -> f32 {
    let m = model();
    debug_assert_eq!(feats.len(), m.n_features);
    let nodes = &m.nodes;
    let mut sum = m.base_margin;
    for &root in &m.roots {
        let mut idx = root as usize;
        loop {
            // Bounds are validated once during `from_bytes`.
            let n = unsafe { *nodes.get_unchecked(idx) };
            if n.packed == 0 {
                sum += n.val;
                break;
            }
            let feat_idx = (n.packed & 0x7F) as usize;
            let child_base = (n.packed >> 8) as usize;
            let fv = unsafe { *feats.get_unchecked(feat_idx) };
            let go_right = if fv.is_nan() {
                ((n.packed >> 7) & 1) as usize
            } else {
                (fv >= n.val) as usize
            };
            idx = child_base + go_right;
        }
    }
    sum
}

/// Evaluate the dust probability `sigmoid(margin)` for one candidate feature vector.
#[allow(dead_code)]
#[inline]
pub fn score_candidate(feats: &[f32]) -> f32 {
    sigmoid(predict_margin(feats))
}

/// Evaluate the raw log-odds margin for one candidate feature vector, returning `true`
/// when `sigmoid(margin) >= model().prob_threshold`.
#[allow(dead_code)]
#[inline]
pub fn keep_candidate(feats: &[f32]) -> bool {
    score_candidate(feats) >= model().prob_threshold
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    const GOLDEN_JSON: &str = include_str!("../assets/dust_tree_v6_golden.json");

    fn parse_opt_f32_array_after(haystack: &str, key: &str, start_from: usize) -> (Vec<f32>, usize) {
        let rel = haystack[start_from..]
            .find(key)
            .expect("golden json missing array key");
        let after_key = start_from + rel + key.len();
        let lbr = haystack[after_key..].find('[').unwrap() + after_key + 1;
        let rbr = haystack[lbr..].find(']').unwrap() + lbr;
        let vals = haystack[lbr..rbr]
            .split(',')
            .map(|s| {
                let t = s.trim();
                if t == "null" {
                    f32::NAN
                } else {
                    t.parse::<f32>().expect("valid f32 in golden json")
                }
            })
            .collect();
        (vals, rbr + 1)
    }

    fn parse_f32_scalar_after(haystack: &str, key: &str, start_from: usize) -> (f32, usize) {
        let rel = haystack[start_from..]
            .find(key)
            .expect("golden json missing scalar key");
        let after_key = start_from + rel + key.len();
        let colon = haystack[after_key..].find(':').unwrap() + after_key + 1;
        let end = haystack[colon..]
            .find(|c: char| c == ',' || c == '}' || c == '\n')
            .map(|i| colon + i)
            .unwrap_or(haystack.len());
        let val = haystack[colon..end]
            .trim()
            .parse::<f32>()
            .expect("valid f32 scalar in golden json");
        (val, end)
    }

    #[test]
    fn rust_dust_tree_matches_xgboost_golden() {
        let m = model();
        assert_eq!(m.n_features, 64);
        assert!(m.n_trees > 0 && m.nodes.len() > m.n_trees);
        let mut cursor = GOLDEN_JSON.find("\"samples\"").expect("samples key");
        let mut max_err = 0.0f32;
        for case_idx in 0..100 {
            let (feats, f_end) = parse_opt_f32_array_after(GOLDEN_JSON, "\"features\"", cursor);
            let (expected_margin, m_end) = parse_f32_scalar_after(GOLDEN_JSON, "\"margin\"", f_end);
            let (expected_prob, p_end) = parse_f32_scalar_after(GOLDEN_JSON, "\"prob\"", m_end);
            cursor = p_end;

            let got_margin = predict_margin(&feats);
            let got_prob = sigmoid(got_margin);
            let err = (got_margin - expected_margin).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(
                err < 1e-4,
                "case {case_idx} margin mismatch: got={got_margin}, expected={expected_margin}"
            );
            assert!(
                (got_prob - expected_prob).abs() < 1e-4,
                "case {case_idx} prob mismatch: got={got_prob}, expected={expected_prob}"
            );
        }
        assert!(max_err < 1e-4, "max margin err too large: {max_err}");
    }

    #[test]
    #[ignore]
    fn bench_dust_tree_3000_cands() {
        let m = model();
        let nf = m.n_features;
        let n = 3000usize;
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut feats = vec![0.0f32; n * nf];
        for v in feats.iter_mut() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *v = (state as u32) as f32 / (u32::MAX as f32);
        }
        let mut sink = 0.0f32;
        for i in 0..n {
            sink += predict_margin(&feats[i * nf..(i + 1) * nf]);
        }
        std::hint::black_box(sink);

        let mut t6 = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let chunk = (n + 5) / 6;
            let acc: f32 = std::thread::scope(|s| {
                let hs: Vec<_> = (0..6)
                    .map(|tid| {
                        let start = tid * chunk;
                        let end = (start + chunk).min(n);
                        let fs = &feats;
                        s.spawn(move || {
                            let mut a = 0.0f32;
                            for i in start..end {
                                a += predict_margin(&fs[i * nf..(i + 1) * nf]);
                            }
                            a
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).sum()
            });
            std::hint::black_box(acc);
            t6.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        t6.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "SHIPPED_TREE_V5_BENCH n_trees={} n_nodes={} bin_mb={:.2} ms_6t={:.2}",
            m.n_trees,
            m.nodes.len(),
            WEIGHTS_BYTES.len() as f64 / (1024.0 * 1024.0),
            t6[2]
        );
    }
}
