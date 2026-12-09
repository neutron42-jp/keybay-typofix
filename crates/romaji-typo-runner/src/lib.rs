use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde::Deserialize;

pub const FEATURE_DIM: usize = 14;
const LOG_MAX_DT: f64 = 8.517193191416238; // ln(5000.0)

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

#[derive(Debug, Clone, Copy)]
pub struct KeyEvent {
    pub key: char,
    pub t_ms: f64,
}

#[derive(Debug, Deserialize)]
struct KeySpecMeta {
    id: i64,
    x: f32,
    y: f32,
    hand: i32,
    finger: i32,
}

#[derive(Debug, Deserialize)]
struct ModelFiles {
    encoder_int8: String,
    predictor_fp32: String,
    joint_out_bin: String,
    #[allow(dead_code)]
    decoder_step_fp32: Option<String>,
    #[allow(dead_code)]
    encoder_fp32: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Metadata {
    blank_id: usize,
    pad_id: usize,
    unk_id: usize,
    pred_context: usize,
    d_joint: usize,
    layout_unk_id: i64,
    vocab_tokens: Vec<String>,
    shift_map: HashMap<String, String>,
    key_table: HashMap<String, KeySpecMeta>,
    files: ModelFiles,
}

pub struct TypoCorrector {
    enc: Session,
    pred: Session,
    joint_w: Vec<f32>, // [V, d_joint]
    joint_b: Vec<f32>, // [V]
    meta: Metadata,
    char_to_vocab: HashMap<char, usize>,
    shift_char_map: HashMap<char, char>,
    key_specs: HashMap<char, KeySpecMeta>,
}

fn get_ort_env(dylib_path: Option<&Path>) -> Result<&'static Environment> {
    let res = ORT_ENV.get_or_init(|| {
        let resolved: Option<PathBuf> = dylib_path
            .map(|p| p.to_path_buf())
            .or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from))
            .or_else(find_default_ort_dylib);

        let builder = match resolved {
            Some(path) => ort::init_from(path).map_err(|e| format!("ort init_from failed: {e}"))?,
            None => ort::init(),
        };
        builder
            .with_name("romaji-typo-runner")
            .build()
            .map_err(|e| format!("ort env build failed: {e}"))
    });
    res.as_ref().map_err(|e| anyhow!("{e}"))
}

fn find_default_ort_dylib() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        candidates.push(PathBuf::from(&xdg).join("keybay/plugins/typofix/libonnxruntime.so"));
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        let h = PathBuf::from(&home);
        candidates.push(h.join(".local/share/keybay/plugins/typofix/libonnxruntime.so"));
        candidates.push(h.join(".local/lib/libonnxruntime.so"));
    }
    for c in [
        "/usr/lib64/libonnxruntime.so",
        "/usr/local/lib/libonnxruntime.so",
        "/usr/lib/libonnxruntime.so",
    ] {
        candidates.push(PathBuf::from(c));
    }
    candidates.into_iter().find(|p| p.exists())
}

impl TypoCorrector {
    pub fn load(model_dir: impl AsRef<Path>, threads: usize, dylib_path: Option<&Path>) -> Result<Self> {
        let env = get_ort_env(dylib_path)?;
        let dir = model_dir.as_ref();
        let meta_raw = std::fs::read_to_string(dir.join("metadata.json"))
            .with_context(|| format!("failed to read {}", dir.join("metadata.json").display()))?;
        let meta: Metadata = serde_json::from_str(&meta_raw)?;

        let enc_path = dir.join(&meta.files.encoder_int8);
        let pred_path = dir.join(&meta.files.predictor_fp32);
        let joint_path = dir.join(&meta.files.joint_out_bin);

        let enc = Session::builder(env)
            .map_err(|e| anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(&enc_path)
            .map_err(|e| anyhow!("failed to load {}: {e}", enc_path.display()))?;

        let pred = Session::builder(env)
            .map_err(|e| anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(1)
            .map_err(|e| anyhow!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(&pred_path)
            .map_err(|e| anyhow!("failed to load {}: {e}", pred_path.display()))?;

        let joint_bytes = std::fs::read(&joint_path)
            .with_context(|| format!("failed to read {}", joint_path.display()))?;
        let v_size = meta.vocab_tokens.len();
        let w_elems = v_size * meta.d_joint;
        let expected_bytes = (w_elems + v_size) * 4;
        if joint_bytes.len() != expected_bytes {
            return Err(anyhow!(
                "joint_out.bin size mismatch: got {}, expected {}",
                joint_bytes.len(),
                expected_bytes
            ));
        }
        let mut joint_w = Vec::with_capacity(w_elems);
        for chunk in joint_bytes[..w_elems * 4].chunks_exact(4) {
            joint_w.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let mut joint_b = Vec::with_capacity(v_size);
        for chunk in joint_bytes[w_elems * 4..].chunks_exact(4) {
            joint_b.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let mut char_to_vocab = HashMap::with_capacity(meta.vocab_tokens.len());
        for (i, tok) in meta.vocab_tokens.iter().enumerate() {
            if tok.chars().count() == 1 {
                if let Some(ch) = tok.chars().next() {
                    char_to_vocab.insert(ch, i);
                }
            }
        }

        let mut shift_char_map = HashMap::with_capacity(meta.shift_map.len());
        for (k, v) in &meta.shift_map {
            if let (Some(kc), Some(vc)) = (k.chars().next(), v.chars().next()) {
                shift_char_map.insert(kc, vc);
            }
        }

        let mut key_specs = HashMap::with_capacity(meta.key_table.len());
        for (k, v) in &meta.key_table {
            if let Some(kc) = k.chars().next() {
                key_specs.insert(
                    kc,
                    KeySpecMeta {
                        id: v.id,
                        x: v.x,
                        y: v.y,
                        hand: v.hand,
                        finger: v.finger,
                    },
                );
            }
        }

        Ok(Self {
            enc,
            pred,
            joint_w,
            joint_b,
            meta,
            char_to_vocab,
            shift_char_map,
            key_specs,
        })
    }

    fn normalize_key(&self, raw: char) -> (char, bool) {
        if raw.is_ascii_uppercase() {
            return (raw.to_ascii_lowercase(), true);
        }
        if let Some(&base) = self.shift_char_map.get(&raw) {
            return (base, true);
        }
        (raw, false)
    }

    fn extract_features(&self, events: &[KeyEvent]) -> (Vec<f32>, Vec<i64>) {
        let n = events.len();
        let mut feats = vec![0.0f32; n * FEATURE_DIM];
        let mut key_ids = vec![0i64; n];
        if n == 0 {
            return (feats, key_ids);
        }

        let mut prev_xn = 0.5f32;
        let mut prev_yn = 0.5f32;
        let mut prev_spec: Option<&KeySpecMeta> = None;
        let mut prev_t = events[0].t_ms;

        for (i, ev) in events.iter().enumerate() {
            let (base, is_shifted) = self.normalize_key(ev.key);
            let spec = self.key_specs.get(&base);
            key_ids[i] = spec.map(|s| s.id).unwrap_or(self.meta.layout_unk_id);

            let (xn, yn, is_known, is_right) = match spec {
                Some(s) => {
                    let r = if s.hand == 2 { 0.5 } else { s.hand as f32 };
                    (s.x, s.y, 1.0f32, r)
                }
                None => (0.5, 0.5, 0.0, 0.5),
            };

            let (dx, dy, dist, log_dt, fast_dt, is_first, same_hand, same_finger) = if i == 0 {
                (0.0, 0.0, 0.0, 0.5f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32)
            } else {
                let dx = xn - prev_xn;
                let dy = yn - prev_yn;
                let dist = dx.hypot(dy);
                let mut raw_dt = ev.t_ms - prev_t;
                if !raw_dt.is_finite() {
                    raw_dt = 150.0;
                }
                let clipped_dt = raw_dt.clamp(1.0, 5000.0);
                let log_dt = (clipped_dt.ln() / LOG_MAX_DT) as f32;
                let fast_dt = (-(raw_dt.max(0.0)) / 60.0).exp() as f32;
                let (sh, sf) = match (spec, prev_spec) {
                    (Some(s), Some(ps)) if (s.hand == 0 || s.hand == 1) && (ps.hand == 0 || ps.hand == 1) => {
                        let sh = if s.hand == ps.hand { 1.0 } else { 0.0 };
                        let sf = if s.finger == ps.finger { 1.0 } else { 0.0 };
                        (sh, sf)
                    }
                    _ => (0.0, 0.0),
                };
                (dx, dy, dist, log_dt, fast_dt, 0.0, sh, sf)
            };

            let is_alpha = if base.is_ascii_lowercase() { 1.0 } else { 0.0 };
            let off = i * FEATURE_DIM;
            feats[off] = xn;
            feats[off + 1] = yn;
            feats[off + 2] = dx;
            feats[off + 3] = dy;
            feats[off + 4] = dist;
            feats[off + 5] = log_dt;
            feats[off + 6] = fast_dt;
            feats[off + 7] = is_first;
            feats[off + 8] = is_right;
            feats[off + 9] = same_hand;
            feats[off + 10] = same_finger;
            feats[off + 11] = if is_shifted { 1.0 } else { 0.0 };
            feats[off + 12] = is_alpha;
            feats[off + 13] = is_known;

            prev_xn = xn;
            prev_yn = yn;
            prev_spec = spec;
            prev_t = ev.t_ms;
        }

        (feats, key_ids)
    }

    fn encode(&mut self, events: &[KeyEvent]) -> Result<Vec<f32>> {
        let t_len = events.len();
        let (feats, key_ids) = self.extract_features(events);
        let f_tensor = Tensor::from_array(([1usize, t_len, FEATURE_DIM], feats))?;
        let k_tensor = Tensor::from_array(([1usize, t_len], key_ids))?;
        let l_tensor = Tensor::from_array(([1usize], vec![t_len as i64]))?;

        let outputs = self.enc.run(ort::inputs![
            "features" => f_tensor,
            "key_ids" => k_tensor,
            "lengths" => l_tensor,
        ])?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }

    fn run_predictor(&mut self, ctx_flat: Vec<i64>, batch: usize) -> Result<Vec<f32>> {
        let ctx_len = self.meta.pred_context;
        let c_tensor = Tensor::from_array(([batch, ctx_len], ctx_flat))?;
        let out = self.pred.run(ort::inputs!["ctx_ids" => c_tensor])?;
        let (_, data) = out[0].try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }

    #[inline]
    fn joint_logits_into(&self, e_t: &[f32], p_u: &[f32], h_buf: &mut [f32], logits_out: &mut [f32]) {
        let d_j = self.meta.d_joint;
        let v_size = self.meta.vocab_tokens.len();
        for k in 0..d_j {
            h_buf[k] = (e_t[k] + p_u[k]).tanh();
        }
        for v in 0..v_size {
            let w_row = &self.joint_w[v * d_j..(v + 1) * d_j];
            let mut acc = self.joint_b[v];
            for k in 0..d_j {
                acc += h_buf[k] * w_row[k];
            }
            logits_out[v] = acc;
        }
    }

    fn greedy_decode(&mut self, enc_j: &[f32], t_len: usize, max_sym_per_frame: usize) -> Result<(String, Vec<usize>)> {
        let d_j = self.meta.d_joint;
        let ctx_len = self.meta.pred_context;
        let v_size = self.meta.vocab_tokens.len();
        let blank = self.meta.blank_id;
        let pad = self.meta.pad_id;
        let unk = self.meta.unk_id;

        let mut ctx = vec![blank as i64; ctx_len];
        let mut pred_h = self.run_predictor(ctx.clone(), 1)?;
        let mut h_buf = vec![0.0f32; d_j];
        let mut logits = vec![0.0f32; v_size];
        let mut emitted: Vec<usize> = Vec::with_capacity(t_len + 8);

        for t in 0..t_len {
            let e_slice = &enc_j[t * d_j..(t + 1) * d_j];
            for _ in 0..max_sym_per_frame {
                self.joint_logits_into(e_slice, &pred_h, &mut h_buf, &mut logits);

                let mut best_id = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for (i, &v) in logits.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_id = i;
                    }
                }

                if best_id == blank || best_id == pad {
                    break;
                }
                if best_id != unk {
                    emitted.push(best_id);
                }
                if ctx_len > 1 {
                    ctx.copy_within(1..ctx_len, 0);
                }
                ctx[ctx_len - 1] = best_id as i64;
                pred_h = self.run_predictor(ctx.clone(), 1)?;
            }
        }

        let mut text = String::with_capacity(emitted.len());
        for &id in &emitted {
            if let Some(tok) = self.meta.vocab_tokens.get(id) {
                text.push_str(tok);
            }
        }
        Ok((text, emitted))
    }

    fn forced_score(&mut self, enc_j: &[f32], t_len: usize, target_ids: &[usize]) -> Result<f64> {
        let u_len = target_ids.len();
        if t_len == 0 {
            return Ok(-1e9);
        }
        let d_j = self.meta.d_joint;
        let ctx_len = self.meta.pred_context;
        let blank = self.meta.blank_id;
        let v_size = self.meta.vocab_tokens.len();

        // Compute predictor embeddings for all U+1 positions in a single batched ONNX call
        let mut ctx_batch = Vec::with_capacity((u_len + 1) * ctx_len);
        let mut cur = vec![blank as i64; ctx_len];
        ctx_batch.extend_from_slice(&cur);
        for &tid in target_ids {
            if ctx_len > 1 {
                cur.copy_within(1..ctx_len, 0);
            }
            cur[ctx_len - 1] = tid as i64;
            ctx_batch.extend_from_slice(&cur);
        }
        let pred_all = self.run_predictor(ctx_batch, u_len + 1)?;

        // Exact RNN-T forward DP with on-the-fly joint_out (zero giant [T, U+1, V] allocation)
        let mut h_buf = vec![0.0f32; d_j];
        let mut logits = vec![0.0f32; v_size];
        let mut alpha_prev = vec![-1e9f64; u_len + 1];
        let mut alpha_curr = vec![-1e9f64; u_len + 1];
        let mut blank_lp_prev = vec![0.0f64; u_len + 1];

        let eval_lp = |e_t: &[f32], p_u: &[f32], h_buf: &mut [f32], logits: &mut [f32], tok_b: usize, tok_y: Option<usize>| -> (f64, f64) {
            self.joint_logits_into(e_t, p_u, h_buf, logits);
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum_exp = 0.0f64;
            for &x in logits.iter() {
                sum_exp += ((x as f64) - max_v).exp();
            }
            let lse = max_v + sum_exp.ln();
            let lp_b = (logits[tok_b] as f64) - lse;
            let lp_y = tok_y.map(|y| (logits[y] as f64) - lse).unwrap_or(-1e9);
            (lp_b, lp_y)
        };

        // t = 0
        alpha_curr[0] = 0.0;
        let e0 = &enc_j[0..d_j];
        for u in 0..=u_len {
            let p_u = &pred_all[u * d_j..(u + 1) * d_j];
            let next_y = if u < u_len { Some(target_ids[u]) } else { None };
            let (lp_b, lp_y) = eval_lp(e0, p_u, &mut h_buf, &mut logits, blank, next_y);
            blank_lp_prev[u] = lp_b;
            if u < u_len {
                alpha_curr[u + 1] = alpha_curr[u] + lp_y;
            }
        }
        std::mem::swap(&mut alpha_prev, &mut alpha_curr);

        // t = 1..t_len
        for t in 1..t_len {
            let e_t = &enc_j[t * d_j..(t + 1) * d_j];
            alpha_curr[0] = alpha_prev[0] + blank_lp_prev[0];
            for u in 0..=u_len {
                let p_u = &pred_all[u * d_j..(u + 1) * d_j];
                let next_y = if u < u_len { Some(target_ids[u]) } else { None };
                let (lp_b, lp_y) = eval_lp(e_t, p_u, &mut h_buf, &mut logits, blank, next_y);
                if u < u_len {
                    let from_blank = alpha_prev[u + 1] + blank_lp_prev[u + 1];
                    let from_emit = alpha_curr[u] + lp_y;
                    let m = from_blank.max(from_emit);
                    alpha_curr[u + 1] = m + (-(from_blank - from_emit).abs()).exp().ln_1p();
                }
                blank_lp_prev[u] = lp_b;
            }
            std::mem::swap(&mut alpha_prev, &mut alpha_curr);
        }

        Ok(alpha_prev[u_len] + blank_lp_prev[u_len])
    }

    fn encode_vocab_text(&self, text: &str) -> Option<Vec<usize>> {
        let mut ids = Vec::with_capacity(text.len());
        for ch in text.chars() {
            ids.push(*self.char_to_vocab.get(&ch)?);
        }
        Some(ids)
    }

    /// Correct raw keystrokes. Pass `margin_tau < 0.0` for pure greedy (fastest),
    /// or `margin_tau >= 0.0` (e.g. `0.0` balanced, `1.0` conservative, `2.5` ultra-safe)
    /// to enable the exact 1-line RNN-T margin gate against overcorrection.
    pub fn correct_events(&mut self, events: &[KeyEvent], margin_tau: f32) -> Result<String> {
        if events.is_empty() {
            return Ok(String::new());
        }
        let raw_text: String = events.iter().map(|e| e.key).collect();
        let t_len = events.len();
        let enc_j = self.encode(events)?;
        let (pred_text, pred_ids) = self.greedy_decode(&enc_j, t_len, 3)?;

        if margin_tau < 0.0 || pred_text == raw_text {
            return Ok(pred_text);
        }
        let Some(raw_ids) = self.encode_vocab_text(&raw_text) else {
            return Ok(pred_text);
        };
        let s_pred = self.forced_score(&enc_j, t_len, &pred_ids)?;
        let s_raw = self.forced_score(&enc_j, t_len, &raw_ids)?;
        if (s_pred - s_raw) >= margin_tau as f64 {
            Ok(pred_text)
        } else {
            Ok(raw_text)
        }
    }

    /// Convenience helper when only text is available (synthesizes steady inter-key timing).
    pub fn correct_text(&mut self, text: &str, step_ms: f64, margin_tau: f32) -> Result<String> {
        let events: Vec<KeyEvent> = text
            .chars()
            .enumerate()
            .map(|(i, key)| KeyEvent {
                key,
                t_ms: (i as f64) * step_ms,
            })
            .collect();
        self.correct_events(&events, margin_tau)
    }
}
