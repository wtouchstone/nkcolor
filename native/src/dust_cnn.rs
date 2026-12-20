//! Pure-Rust inference for the fused `DualScaleResSE v6` (`NKDCNN06`) optical dust classifier.
//!
//! Tier-2 cascade verifier invoked only on uncertain candidates inside
//! `[cascade_t_lo, cascade_t_hi]` from `dust_tree` (`NKDTRE06`). Uses zero
//! platform-specific dependencies so it compiles cleanly on `wasm32-unknown-unknown`.

use std::sync::OnceLock;

const WEIGHTS_BYTES: &[u8] = include_bytes!("../assets/dust_dualscale_v6.bin");
const MAGIC: &[u8; 8] = b"NKDCNN06";

struct ConvLayer {
    out_c: usize,
    in_c: usize,
    stride: usize,
    pad: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

struct Conv1x1Layer {
    out_c: usize,
    in_c: usize,
    stride: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

struct LinearLayer {
    out_f: usize,
    in_f: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

struct SeBlock {
    fc1: LinearLayer,
    fc2: LinearLayer,
}

struct ResStage {
    conv1: ConvLayer,
    conv2: ConvLayer,
    skip: Conv1x1Layer,
    se: SeBlock,
}

struct AttnConv1x1 {
    weights: Vec<f32>,
    bias: Vec<f32>,
}

struct ResBranch {
    stages: [ResStage; 3],
    attn: AttnConv1x1,
    out_c: usize,
}

struct LayerNormParams {
    dim: usize,
    eps: f32,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

pub struct DualScaleResSeCnn {
    pub in_ch: usize,
    pub patch_size: usize,
    pub n_tab: usize,
    tab_mean: Vec<f32>,
    tab_std: Vec<f32>,
    fine: ResBranch,
    wide: ResBranch,
    tab_l1: LinearLayer,
    tab_ln1: LayerNormParams,
    tab_l2: LinearLayer,
    tab_ln2: LayerNormParams,
    head_l1: LinearLayer,
    head_l2: LinearLayer,
}

pub struct CnnWorkspace {
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    buf_c: Vec<f32>,
    padded: Vec<f32>,
}

impl CnnWorkspace {
    pub fn new() -> Self {
        Self {
            buf_a: Vec::with_capacity(40 * 33 * 33),
            buf_b: Vec::with_capacity(40 * 33 * 33),
            buf_c: Vec::with_capacity(40 * 17 * 17),
            padded: Vec::with_capacity(64 * 35 * 35),
        }
    }
}

impl Default for CnnWorkspace {
    fn default() -> Self {
        Self::new()
    }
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
        assert!(end <= self.bytes.len(), "unexpected EOF in dust_dualscale_v6.bin");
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

    fn read_f32_vec(&mut self, count: usize) -> Vec<f32> {
        let raw = self.read_exact(count * 4);
        let mut out = Vec::with_capacity(count);
        for ch in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        out
    }

    fn read_linear(&mut self) -> LinearLayer {
        let out_f = self.read_u32() as usize;
        let in_f = self.read_u32() as usize;
        let weights = self.read_f32_vec(out_f * in_f);
        let bias = self.read_f32_vec(out_f);
        LinearLayer {
            out_f,
            in_f,
            weights,
            bias,
        }
    }

    fn read_layernorm(&mut self) -> LayerNormParams {
        let dim = self.read_u32() as usize;
        let eps = self.read_f32();
        let gamma = self.read_f32_vec(dim);
        let beta = self.read_f32_vec(dim);
        LayerNormParams {
            dim,
            eps,
            gamma,
            beta,
        }
    }

    fn read_conv(&mut self) -> ConvLayer {
        let out_c = self.read_u32() as usize;
        let in_c = self.read_u32() as usize;
        let stride = self.read_u32() as usize;
        let pad = self.read_u32() as usize;
        let weights = self.read_f32_vec(out_c * in_c * 9);
        let bias = self.read_f32_vec(out_c);
        ConvLayer {
            out_c,
            in_c,
            stride,
            pad,
            weights,
            bias,
        }
    }

    fn read_conv1x1(&mut self) -> Conv1x1Layer {
        let out_c = self.read_u32() as usize;
        let in_c = self.read_u32() as usize;
        let stride = self.read_u32() as usize;
        let weights = self.read_f32_vec(out_c * in_c);
        let bias = self.read_f32_vec(out_c);
        Conv1x1Layer {
            out_c,
            in_c,
            stride,
            weights,
            bias,
        }
    }

    fn read_res_stage(&mut self) -> ResStage {
        let conv1 = self.read_conv();
        let conv2 = self.read_conv();
        let skip = self.read_conv1x1();
        let se = SeBlock {
            fc1: self.read_linear(),
            fc2: self.read_linear(),
        };
        ResStage {
            conv1,
            conv2,
            skip,
            se,
        }
    }

    fn read_res_branch(&mut self) -> ResBranch {
        let s0 = self.read_res_stage();
        let s1 = self.read_res_stage();
        let s2 = self.read_res_stage();
        let attn_in = self.read_u32() as usize;
        let attn_w = self.read_f32_vec(attn_in);
        let attn_b = self.read_f32_vec(1);
        let out_c = s2.conv2.out_c;
        assert_eq!(attn_in, out_c);
        ResBranch {
            stages: [s0, s1, s2],
            attn: AttnConv1x1 {
                weights: attn_w,
                bias: attn_b,
            },
            out_c,
        }
    }
}

impl DualScaleResSeCnn {
    fn from_bytes(bytes: &[u8]) -> Self {
        let mut r = ByteReader::new(bytes);
        assert_eq!(r.read_exact(8), MAGIC, "invalid dust CNN weights magic");
        let in_ch = r.read_u32() as usize;
        let patch_size = r.read_u32() as usize;
        let n_tab = r.read_u32() as usize;
        let tab_mean = r.read_f32_vec(n_tab);
        let tab_std = r.read_f32_vec(n_tab);
        let fine = r.read_res_branch();
        let wide = r.read_res_branch();
        let tab_l1 = r.read_linear();
        let tab_ln1 = r.read_layernorm();
        let tab_l2 = r.read_linear();
        let tab_ln2 = r.read_layernorm();
        let head_l1 = r.read_linear();
        let head_l2 = r.read_linear();
        assert_eq!(r.pos, bytes.len(), "trailing bytes in dust_dualscale_v6.bin");

        Self {
            in_ch,
            patch_size,
            n_tab,
            tab_mean,
            tab_std,
            fine,
            wide,
            tab_l1,
            tab_ln1,
            tab_l2,
            tab_ln2,
            head_l1,
            head_l2,
        }
    }
}

static MODEL: OnceLock<DualScaleResSeCnn> = OnceLock::new();

pub fn model() -> &'static DualScaleResSeCnn {
    MODEL.get_or_init(|| DualScaleResSeCnn::from_bytes(WEIGHTS_BYTES))
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    let c = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-c).exp())
}

#[inline]
fn linear_forward(layer: &LinearLayer, input: &[f32], out: &mut [f32]) {
    let in_f = layer.in_f;
    for o in 0..layer.out_f {
        let w = &layer.weights[o * in_f..(o + 1) * in_f];
        let mut s = layer.bias[o];
        for i in 0..in_f {
            s += input[i] * w[i];
        }
        out[o] = s;
    }
}

#[inline]
fn layernorm_silu_inplace(ln: &LayerNormParams, vals: &mut [f32]) {
    let dim = ln.dim;
    let mean = vals[..dim].iter().sum::<f32>() / (dim as f32);
    let var = vals[..dim]
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / (dim as f32);
    let inv_std = 1.0 / (var + ln.eps).sqrt();
    for i in 0..dim {
        vals[i] = silu((vals[i] - mean) * inv_std * ln.gamma[i] + ln.beta[i]);
    }
}

fn conv_bn_3x3(
    layer: &ConvLayer,
    input: &[f32],
    ih: usize,
    iw: usize,
    apply_silu: bool,
    padded: &mut Vec<f32>,
    out: &mut Vec<f32>,
) -> (usize, usize) {
    let pad = layer.pad;
    let stride = layer.stride;
    let ph = ih + 2 * pad;
    let pw = iw + 2 * pad;
    let p_plane = ph * pw;
    padded.clear();
    padded.resize(layer.in_c * p_plane, 0.0);
    for c in 0..layer.in_c {
        let src = &input[c * ih * iw..(c + 1) * ih * iw];
        let dst = &mut padded[c * p_plane..(c + 1) * p_plane];
        for y in 0..ih {
            let sr = &src[y * iw..(y + 1) * iw];
            let dr = &mut dst[(y + pad) * pw + pad..(y + pad) * pw + pad + iw];
            dr.copy_from_slice(sr);
        }
    }

    let oh = (ph - 3) / stride + 1;
    let ow = (pw - 3) / stride + 1;
    let out_plane = oh * ow;
    out.clear();
    out.resize(layer.out_c * out_plane, 0.0);

    for oc in 0..layer.out_c {
        let out_oc = &mut out[oc * out_plane..(oc + 1) * out_plane];
        out_oc.fill(layer.bias[oc]);
        for ic in 0..layer.in_c {
            let src_plane = &padded[ic * p_plane..(ic + 1) * p_plane];
            let w_base = (oc * layer.in_c + ic) * 9;
            for ky in 0..3 {
                for kx in 0..3 {
                    let wv = layer.weights[w_base + ky * 3 + kx];
                    if stride == 1 {
                        for oy in 0..oh {
                            let iy = oy + ky;
                            let in_row = &src_plane[iy * pw + kx..iy * pw + kx + ow];
                            let out_row = &mut out_oc[oy * ow..(oy + 1) * ow];
                            for ox in 0..ow {
                                out_row[ox] += in_row[ox] * wv;
                            }
                        }
                    } else {
                        for oy in 0..oh {
                            let iy = oy * stride + ky;
                            let in_row = &src_plane[iy * pw..iy * pw + pw];
                            let out_row = &mut out_oc[oy * ow..(oy + 1) * ow];
                            for ox in 0..ow {
                                out_row[ox] += in_row[ox * stride + kx] * wv;
                            }
                        }
                    }
                }
            }
        }
        if apply_silu {
            for v in out_oc.iter_mut() {
                *v = silu(*v);
            }
        }
    }
    (oh, ow)
}

fn add_skip_1x1_silu(
    skip: &Conv1x1Layer,
    input: &[f32],
    ih: usize,
    iw: usize,
    oh: usize,
    ow: usize,
    out: &mut [f32],
) {
    let stride = skip.stride;
    let in_plane = ih * iw;
    let out_plane = oh * ow;
    for oc in 0..skip.out_c {
        let out_oc = &mut out[oc * out_plane..(oc + 1) * out_plane];
        let b = skip.bias[oc];
        for v in out_oc.iter_mut() {
            *v += b;
        }
        let w_row = &skip.weights[oc * skip.in_c..(oc + 1) * skip.in_c];
        for ic in 0..skip.in_c {
            let wv = w_row[ic];
            let src_plane = &input[ic * in_plane..(ic + 1) * in_plane];
            for oy in 0..oh {
                let in_row = &src_plane[oy * stride * iw..(oy * stride + 1) * iw];
                let out_row = &mut out_oc[oy * ow..(oy + 1) * ow];
                for ox in 0..ow {
                    out_row[ox] += in_row[ox * stride] * wv;
                }
            }
        }
        for v in out_oc.iter_mut() {
            *v = silu(*v);
        }
    }
}

fn apply_se(se: &SeBlock, feat: &mut [f32], ch: usize, spatial: usize) {
    let inv = 1.0 / (spatial as f32);
    let mut avg = [0.0f32; 64];
    for c in 0..ch {
        let plane = &feat[c * spatial..(c + 1) * spatial];
        let mut s = 0.0f32;
        for &v in plane {
            s += v;
        }
        avg[c] = s * inv;
    }
    let mut h = [0.0f32; 32];
    let h_dim = se.fc1.out_f;
    linear_forward(&se.fc1, &avg[..ch], &mut h[..h_dim]);
    for v in &mut h[..h_dim] {
        *v = silu(*v);
    }
    let mut scale = [0.0f32; 64];
    linear_forward(&se.fc2, &h[..h_dim], &mut scale[..ch]);
    for c in 0..ch {
        let g = sigmoid(scale[c]);
        let plane = &mut feat[c * spatial..(c + 1) * spatial];
        for v in plane.iter_mut() {
            *v *= g;
        }
    }
}

fn run_res_branch(
    branch: &ResBranch,
    patch: &[f32],
    patch_size: usize,
    ws: &mut CnnWorkspace,
    out_dst: &mut [f32],
) {
    let mut cur_h = patch_size;
    let mut cur_w = patch_size;
    ws.buf_a.clear();
    ws.buf_a.extend_from_slice(patch);

    for stage in &branch.stages {
        // buf_a (input) -> conv1 + SiLU -> buf_b
        let (h1, w1) = conv_bn_3x3(
            &stage.conv1,
            &ws.buf_a,
            cur_h,
            cur_w,
            true,
            &mut ws.padded,
            &mut ws.buf_b,
        );
        // buf_b -> conv2 (no SiLU) -> buf_c
        let (oh, ow) = conv_bn_3x3(
            &stage.conv2,
            &ws.buf_b,
            h1,
            w1,
            false,
            &mut ws.padded,
            &mut ws.buf_c,
        );
        // buf_c += skip(buf_a); buf_c = SiLU(buf_c)
        add_skip_1x1_silu(&stage.skip, &ws.buf_a, cur_h, cur_w, oh, ow, &mut ws.buf_c);
        apply_se(&stage.se, &mut ws.buf_c, stage.conv2.out_c, oh * ow);
        std::mem::swap(&mut ws.buf_a, &mut ws.buf_c);
        cur_h = oh;
        cur_w = ow;
    }

    let feat = &ws.buf_a;
    let ch = branch.out_c;
    let spatial = cur_h * cur_w;
    let inv = 1.0 / (spatial as f32);

    // GAP + GMP
    for c in 0..ch {
        let plane = &feat[c * spatial..(c + 1) * spatial];
        let mut s = 0.0f32;
        let mut mx = f32::NEG_INFINITY;
        for &v in plane {
            s += v;
            if v > mx {
                mx = v;
            }
        }
        out_dst[c] = s * inv;
        out_dst[ch + c] = mx;
    }

    // Attention pooling: softmax(1x1 conv(feat)) weighted sum
    let mut attn_logits = [0.0f32; 64]; // 5x5 = 25 <= 64
    debug_assert!(spatial <= attn_logits.len());
    let b0 = branch.attn.bias[0];
    let mut max_a = f32::NEG_INFINITY;
    for sp in 0..spatial {
        let mut s = b0;
        for c in 0..ch {
            s += feat[c * spatial + sp] * branch.attn.weights[c];
        }
        attn_logits[sp] = s;
        if s > max_a {
            max_a = s;
        }
    }
    let mut exp_sum = 0.0f32;
    for sp in 0..spatial {
        let e = (attn_logits[sp] - max_a).exp();
        attn_logits[sp] = e;
        exp_sum += e;
    }
    let inv_exp = 1.0 / exp_sum.max(1e-12);
    for c in 0..ch {
        let plane = &feat[c * spatial..(c + 1) * spatial];
        let mut s = 0.0f32;
        for sp in 0..spatial {
            s += plane[sp] * (attn_logits[sp] * inv_exp);
        }
        out_dst[ch * 2 + c] = s;
    }
}

/// Evaluate raw logit on fine `[6, 33, 33]`, wide `[6, 33, 33]`, and unnormalized `tab[64]`.
pub fn predict_logit_with_ws(
    fine_patch: &[f32],
    wide_patch: &[f32],
    tab: &[f32],
    ws: &mut CnnWorkspace,
) -> f32 {
    let m = model();
    let p_len = m.in_ch * m.patch_size * m.patch_size;
    debug_assert_eq!(fine_patch.len(), p_len);
    debug_assert_eq!(wide_patch.len(), p_len);
    debug_assert_eq!(tab.len(), m.n_tab);

    let f_dim = m.fine.out_c * 3;
    let w_dim = m.wide.out_c * 3;
    let t_dim = m.tab_l2.out_f;
    let total_dim = f_dim + w_dim + t_dim;
    let mut head_in = [0.0f32; 400];
    debug_assert_eq!(total_dim, 400);

    run_res_branch(&m.fine, fine_patch, m.patch_size, ws, &mut head_in[..f_dim]);
    run_res_branch(&m.wide, wide_patch, m.patch_size, ws, &mut head_in[f_dim..f_dim + w_dim]);

    // Tabular branch (standardized and clamped to [-8, 8] to match training)
    let mut tab_norm = [0.0f32; 64];
    for i in 0..m.n_tab {
        let s = if m.tab_std[i] < 1e-6 { 1.0 } else { m.tab_std[i] };
        tab_norm[i] = ((tab[i] - m.tab_mean[i]) / s).clamp(-8.0, 8.0);
    }

    let mut t1 = [0.0f32; 96];
    let ln1_dim = m.tab_ln1.dim;
    linear_forward(&m.tab_l1, &tab_norm[..m.n_tab], &mut t1[..ln1_dim]);
    layernorm_silu_inplace(&m.tab_ln1, &mut t1[..ln1_dim]);

    let t_dst = &mut head_in[f_dim + w_dim..total_dim];
    linear_forward(&m.tab_l2, &t1[..ln1_dim], t_dst);
    layernorm_silu_inplace(&m.tab_ln2, t_dst);

    let mut h1 = [0.0f32; 96];
    linear_forward(&m.head_l1, &head_in[..total_dim], &mut h1);
    for v in &mut h1 {
        *v = silu(*v);
    }

    let mut logit = [0.0f32; 1];
    linear_forward(&m.head_l2, &h1, &mut logit);
    logit[0]
}

/// Evaluate dust probability `sigmoid(logit)` for one candidate.
pub fn score_candidate_with_ws(
    fine_patch: &[f32],
    wide_patch: &[f32],
    tab: &[f32],
    ws: &mut CnnWorkspace,
) -> f32 {
    sigmoid(predict_logit_with_ws(fine_patch, wide_patch, tab, ws))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOLDEN_JSON: &str = include_str!("../assets/dust_dualscale_v6_golden.json");

    fn parse_f32_array_after(haystack: &str, key: &str, start_from: usize) -> (Vec<f32>, usize) {
        let rel = haystack[start_from..]
            .find(key)
            .expect("golden json missing array key");
        let after_key = start_from + rel + key.len();
        let lbr = haystack[after_key..].find('[').unwrap() + after_key + 1;
        let rbr = haystack[lbr..].find(']').unwrap() + lbr;
        let vals = haystack[lbr..rbr]
            .split(',')
            .map(|s| s.trim().parse::<f32>().expect("valid f32 in golden json"))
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
    fn rust_dust_cnn_matches_pytorch_golden() {
        let m = model();
        assert_eq!(m.in_ch, 6);
        assert_eq!(m.patch_size, 33);
        assert_eq!(m.n_tab, 64);

        let mut cursor = GOLDEN_JSON.find("\"samples\"").expect("samples key");
        let mut ws = CnnWorkspace::new();
        let mut max_err = 0.0f32;
        for case_idx in 0..16 {
            let (p33, p_end) = parse_f32_array_after(GOLDEN_JSON, "\"p33\"", cursor);
            let (p33w, pw_end) = parse_f32_array_after(GOLDEN_JSON, "\"p33w\"", p_end);
            let (tab, t_end) = parse_f32_array_after(GOLDEN_JSON, "\"tab_raw\"", pw_end);
            let (expected_logit, l_end) = parse_f32_scalar_after(GOLDEN_JSON, "\"logit\"", t_end);
            let (expected_prob, pr_end) = parse_f32_scalar_after(GOLDEN_JSON, "\"prob\"", l_end);
            cursor = pr_end;

            let got_logit = predict_logit_with_ws(&p33, &p33w, &tab, &mut ws);
            let got_prob = sigmoid(got_logit);
            let err = (got_logit - expected_logit).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(
                err < 1e-3,
                "case {case_idx} logit mismatch: got={got_logit}, expected={expected_logit}"
            );
            assert!(
                (got_prob - expected_prob).abs() < 1e-3,
                "case {case_idx} prob mismatch: got={got_prob}, expected={expected_prob}"
            );
        }
        assert!(max_err < 1e-3, "max logit err too large: {max_err}");
    }
}
