//! `p2b-cell` — the P2b one-layer forward parity cell (plan 001, bench 002).
//!
//! Replays the layer-0/17 MoE block over the NATIVE Pack-of-Pups with the
//! pack reader and adjudicates it against the prism-fork llama.cpp oracle
//! dumps (lane A) per the bands pinned in `.benchmarks/002` BEFORE the first
//! run.
//!
//! Forms (bench 002 pin ii — CORRECTED by the first run's adjudication, see
//! the record's "Convention correction"): the patch comment's `W` is the
//! ORIGINAL weight and `W_f = W·H·D` is the STORED PAYLOAD, so the GGUF's net
//! expert operator is `W_orig·x = P·D·H·x = wpre·(H·x) = row_rot·x` — the
//! pack's final post-rotation weight against the RAW activation.
//! - PRIMARY (gated): `out·x` — final bf16 weight vs raw x.
//! - LEG-4 (identity diagnostic): `wpre·(H·x)` — the payload form of the same
//!   product (signs stripped, Hadamard applied to the activation per 512
//!   block); algebraically identical to PRIMARY, different fp order.
//! - LEG-1 (refuted pre-registered reading): `Q_raw·x` — diagnostic only.
//! - LEG-2: `wpre·x` (signs kept, raw x) — diagnostic only.
//!
//! usage: p2b-cell <pack-dir> <dump-dir>

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use riir_infer_watch::pack::{rotation_scale, wht512, ExpertRead, PackOpen};
use riir_infer_watch::safetensors::Dtype;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pack_dir = args.first().expect("usage: p2b-cell <pack-dir> <dump-dir>");
    let dump_dir = args.get(1).expect("usage: p2b-cell <pack-dir> <dump-dir>");

    let mut pack = PackOpen::open(Path::new(pack_dir)).expect("pack open");
    let manifest = read_manifest(&Path::new(dump_dir).join("manifest.jsonl"), dump_dir);

    let mut failures: usize = 0;
    let mut lines: Vec<String> = Vec::new();

    for il in [0usize, 17usize] {
        let x = manifest.f32(&format!("hc_mixed-{il}"));
        assert_eq!(x.len(), 2048, "hc_mixed-{il}");
        println!("== layer {il} ==");

        // ---- router (raw BF16 -> f32 exact; the GGUF carries the same values as F32)
        let rkey = format!("model.language_model.layers.{il}.mlp.gate.weight");
        let mut rbuf = Vec::new();
        let rdt = pack.read_raw(&rkey, &mut rbuf).expect("router raw");
        let logits = raw_to_f32(&rdt, &rbuf);
        assert_eq!(logits.len(), 256 * 2048, "router shape");
        let mut our_logits = vec![0f32; 256];
        for (r, slot) in our_logits.iter_mut().enumerate() {
            let row = &logits[r * 2048..(r + 1) * 2048];
            let mut acc = 0f32;
            for k in 0..2048 {
                acc += row[k] * x[k];
            }
            *slot = acc;
        }
        let oracle_logits = manifest.f32(&format!("ffn_moe_logits-{il}"));
        report(
            &mut lines,
            &mut failures,
            &format!("L{il} logits"),
            &our_logits,
            &oracle_logits,
            1e-3,
            1e-3,
        );

        let probs = softmax256(&our_logits);
        let oracle_probs = manifest.f32(&format!("ffn_moe_probs-{il}"));
        report(
            &mut lines,
            &mut failures,
            &format!("L{il} probs"),
            &probs,
            &oracle_probs,
            1e-3,
            1e-3,
        );

        let our_order = argsort_desc(&probs);
        let our_top8: Vec<usize> = our_order[..8].to_vec();
        let oracle_top8: Vec<usize> = manifest
            .i32(&format!("ffn_moe_topk-{il}"))
            .iter()
            .map(|&v| v as usize)
            .collect();
        let (set_ok, note) = top8_verdict(&oracle_probs, &our_top8, &oracle_top8);
        println!("  top8 ours   = {our_top8:?}");
        println!("  top8 oracle = {oracle_top8:?}");
        println!(
            "  router SET: {} ({note})",
            if set_ok { "PASS" } else { "FAIL" }
        );
        if !set_ok {
            failures += 1;
        }

        // ---- expert weights (renorm), compared per matched expert id
        let oracle_w = manifest.f32(&format!("ffn_moe_weights_norm-{il}"));
        assert_eq!(oracle_w.len(), 8);
        let mut oracle_w_by_id = BTreeMap::new();
        for (k, &e) in oracle_top8.iter().enumerate() {
            oracle_w_by_id.insert(e, oracle_w[k]);
        }
        let sum: f32 = our_top8.iter().map(|&e| probs[e]).sum();
        // the oracle's clamp literal, verbatim from llama-graph.cpp
        #[allow(clippy::excessive_precision)]
        let denom = sum.max(6.103_515_625e-5);
        let mut our_w_by_id = BTreeMap::new();
        for &e in &our_top8 {
            our_w_by_id.insert(e, probs[e] / denom);
        }
        let mut se = 0f64;
        let mut sv = 0f64;
        for (&e, &ow) in &oracle_w_by_id {
            if let Some(&ow2) = our_w_by_id.get(&e) {
                let d = (ow2 - ow) as f64;
                se += d * d;
                sv += (ow as f64) * (ow as f64);
            }
        }
        let rel_rms_w = se.sqrt() / (sv.sqrt() + 1e-9);
        let w_ok = rel_rms_w <= 1e-3;
        println!(
            "  weights_norm rel_rms={rel_rms_w:.3e}  {}",
            if w_ok { "PASS" } else { "FAIL" }
        );
        if !w_ok {
            failures += 1;
        }

        // ---- expert decode (whole tensor per key; all forms read from it)
        let signs2048 = pack.spec.signs.get(&2048).expect("signs[2048]").clone();
        let signs512 = pack.spec.signs.get(&512).expect("signs[512]").clone();

        let gu = format!("model.language_model.layers.{il}.mlp.experts.gate_up_proj");
        let dn = format!("model.language_model.layers.{il}.mlp.experts.down_proj");

        let (e_cnt, rows_pe, n_full) = *pack.spec.expert_shapes.get(&gu).expect("gu shape");
        assert_eq!((e_cnt, rows_pe, n_full), (256, 1024, 2048));
        let n_ff = rows_pe / 2;
        let (de_cnt, drows, din) = *pack.spec.expert_shapes.get(&dn).expect("dn shape");
        assert_eq!((de_cnt, drows, din), (256, 2048, 512));

        let mut wpre_gu = vec![0f32; 256 * 1024 * 2048];
        let mut out_gu = vec![0u16; 256 * 1024 * 2048];
        pack.decode_expert(
            &gu,
            ExpertRead {
                out: Some(&mut out_gu),
                wpre: Some(&mut wpre_gu),
                wpre0: None,
                wpost0: None,
                want_diag: false,
            },
        )
        .expect("decode gate_up");

        let mut wpre_dn = vec![0f32; 256 * 2048 * 512];
        let mut out_dn = vec![0u16; 256 * 2048 * 512];
        pack.decode_expert(
            &dn,
            ExpertRead {
                out: Some(&mut out_dn),
                wpre: Some(&mut wpre_dn),
                wpre0: None,
                wpost0: None,
                want_diag: false,
            },
        )
        .expect("decode down");

        // Hadamard-transformed activations for LEG-4: x is 4 x 512 blocks
        let mut hx = x.clone();
        for slab in hx.as_chunks_mut::<512>().0 {
            wht512(slab);
        }
        let rs = rotation_scale();
        for v in hx.iter_mut() {
            *v *= rs;
        }

        // ---- per-expert forward over the union of both top-8 sets
        let mut ids: Vec<usize> = our_top8.clone();
        for &e in &oracle_top8 {
            if !ids.contains(&e) {
                ids.push(e);
            }
        }

        let mut moe = vec![0f32; 2048]; // PRIMARY (out·x)
        let mut moe_l1 = vec![0f32; 2048]; // Q_raw·x (refuted reading)
        let mut moe_l2 = vec![0f32; 2048]; // wpre·x
        let mut moe_l4 = vec![0f32; 2048]; // wpre·(H·x) (patch form)
        let mut gate_by_id: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut up_by_id: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut swig_by_id: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut down_by_id: BTreeMap<usize, Vec<f32>> = BTreeMap::new();

        let mut act = vec![0f32; n_ff];
        let mut y = vec![0f32; 2048];
        let mut act_h = vec![0f32; n_ff];
        for &e in &ids {
            let w = our_w_by_id.get(&e).copied().unwrap_or(0.0);
            // PRIMARY: out rows vs raw x / raw act
            for (f, a_slot) in act.iter_mut().enumerate() {
                let g = dot_row_bf16(&out_gu, e * 1024 + f, n_full, &x);
                let u = dot_row_bf16(&out_gu, e * 1024 + n_ff + f, n_full, &x);
                *a_slot = silu(g) * u;
            }
            for (o, y_slot) in y.iter_mut().enumerate() {
                *y_slot = dot_row_bf16(&out_dn, e * 2048 + o, din, &act);
            }
            for (dst_v, &yv) in moe.iter_mut().zip(y.iter()) {
                *dst_v += w * yv;
            }
            // LEG-4: wpre rows vs H·x / H·act
            for (f, a_slot) in act_h.iter_mut().enumerate() {
                let g = dot_row_w(&wpre_gu, e * 1024 + f, n_full, &hx, None);
                let u = dot_row_w(&wpre_gu, e * 1024 + n_ff + f, n_full, &hx, None);
                *a_slot = silu(g) * u;
            }
            let mut ha = act_h.clone();
            for slab in ha.as_chunks_mut::<512>().0 {
                wht512(slab);
            }
            for v in ha.iter_mut() {
                *v *= rs;
            }
            for (o, y_slot) in y.iter_mut().enumerate() {
                *y_slot = dot_row_w(&wpre_dn, e * 2048 + o, din, &ha, None);
            }
            for (dst_v, &yv) in moe_l4.iter_mut().zip(y.iter()) {
                *dst_v += w * yv;
            }
            // LEG-1/LEG-2 raw-x forms
            // LEG-1 (strip signs = Q_raw) and LEG-2 (signs kept)
            for (leg_dst, strip) in [(&mut moe_l1, true), (&mut moe_l2, false)] {
                let sg: Option<&[f32]> = if strip { Some(&signs2048[..]) } else { None };
                let sgd: Option<&[f32]> = if strip { Some(&signs512[..]) } else { None };
                for (f, a_slot) in act.iter_mut().enumerate() {
                    let g = dot_row_w(&wpre_gu, e * 1024 + f, n_full, &x, sg);
                    let u = dot_row_w(&wpre_gu, e * 1024 + n_ff + f, n_full, &x, sg);
                    *a_slot = silu(g) * u;
                }
                for (o, y_slot) in y.iter_mut().enumerate() {
                    *y_slot = dot_row_w(&wpre_dn, e * 2048 + o, din, &act, sgd);
                }
                for (dst_v, &yv) in leg_dst.iter_mut().zip(y.iter()) {
                    *dst_v += w * yv;
                }
            }
            // PRIMARY-form intermediates for the compare
            let mut g = vec![0f32; n_ff];
            let mut u = vec![0f32; n_ff];
            let mut sw = vec![0f32; n_ff];
            let mut d = vec![0f32; 2048];
            for f in 0..n_ff {
                let gv = dot_row_bf16(&out_gu, e * 1024 + f, n_full, &x);
                let uv = dot_row_bf16(&out_gu, e * 1024 + n_ff + f, n_full, &x);
                g[f] = gv;
                u[f] = uv;
                sw[f] = silu(gv) * uv;
            }
            for (o, d_slot) in d.iter_mut().enumerate() {
                *d_slot = dot_row_bf16(&out_dn, e * 2048 + o, din, &sw);
            }
            gate_by_id.insert(e, g);
            up_by_id.insert(e, u);
            swig_by_id.insert(e, sw);
            down_by_id.insert(e, d);
        }

        // intermediates vs oracle, in ORACLE topk column order, matched by id
        for (name, by_id, dim) in [
            ("gate", &gate_by_id, n_ff),
            ("up", &up_by_id, n_ff),
            ("swiglu", &swig_by_id, n_ff),
            ("down", &down_by_id, 2048),
        ] {
            let oracle = manifest.f32(&format!("ffn_moe_{name}-{il}"));
            assert_eq!(oracle.len(), dim * 8, "oracle {name}-{il}");
            let mut ours_flat = Vec::with_capacity(dim * 8);
            let mut orac_flat = Vec::with_capacity(dim * 8);
            for (k, &e) in oracle_top8.iter().enumerate() {
                if let Some(v) = by_id.get(&e) {
                    ours_flat.extend_from_slice(v);
                    orac_flat.extend_from_slice(&oracle[k * dim..(k + 1) * dim]);
                }
            }
            report(
                &mut lines,
                &mut failures,
                &format!("L{il} moe_{name}"),
                &ours_flat,
                &orac_flat,
                2e-2,
                0.999,
            );
        }

        let oracle_moe = manifest.f32(&format!("ffn_moe_out-{il}"));
        report(
            &mut lines,
            &mut failures,
            &format!("L{il} ffn_moe_out PRIMARY (out·x)"),
            &moe,
            &oracle_moe,
            2e-2,
            0.999,
        );
        report_diag(
            &format!("L{il} ffn_moe_out LEG-4 (wpre·H·x, patch form)"),
            &moe_l4,
            &oracle_moe,
        );
        report_diag(
            &format!("L{il} ffn_moe_out LEG-1 (Q_raw·x, refuted reading)"),
            &moe_l1,
            &oracle_moe,
        );
        report_diag(
            &format!("L{il} ffn_moe_out LEG-2 (wpre·x, signs kept)"),
            &moe_l2,
            &oracle_moe,
        );

        // ---- shared expert (q8) + gated + ffn_out
        let skey =
            |s: &str| format!("model.language_model.layers.{il}.mlp.shared_expert.{s}.weight");
        let mut g_bits = vec![0u16; 512 * 2048];
        let mut u_bits = vec![0u16; 512 * 2048];
        let mut d_bits = vec![0u16; 2048 * 512];
        pack.decode_q8_into(&skey("gate_proj"), &mut g_bits).expect("shexp gate q8");
        pack.decode_q8_into(&skey("up_proj"), &mut u_bits).expect("shexp up q8");
        pack.decode_q8_into(&skey("down_proj"), &mut d_bits).expect("shexp down q8");

        let mut sgb = Vec::new();
        let sdt = pack
            .read_raw(
                &format!("model.language_model.layers.{il}.mlp.shared_expert_gate.weight"),
                &mut sgb,
            )
            .expect("shexp gate raw");
        let sgv = raw_to_f32(&sdt, &sgb);
        assert_eq!(sgv.len(), 2048, "shared_expert_gate");
        let mut sg_in = 0f32;
        for k in 0..2048 {
            sg_in += sgv[k] * x[k];
        }
        let sg = 1.0 / (1.0 + (-sg_in).exp());
        let oracle_sg = manifest.f32(&format!("shared_expert_gate_sigmoid-{il}"));
        println!("  shared_gate ours={sg:.6} oracle={:.6}", oracle_sg[0]);

        let mut sh = vec![0f32; 2048];
        {
            let mut act = vec![0f32; 512];
            for (f, a_slot) in act.iter_mut().enumerate() {
                let g = dot_row_bf16(&g_bits, f, 2048, &x);
                let u = dot_row_bf16(&u_bits, f, 2048, &x);
                *a_slot = silu(g) * u;
            }
            for (o, sh_slot) in sh.iter_mut().enumerate() {
                let row = o * 512;
                let mut acc = 0f32;
                for k in 0..512 {
                    acc += bf16_f32(d_bits[row + k]) * act[k];
                }
                *sh_slot = acc;
            }
        }
        let oracle_sh = manifest.f32(&format!("ffn_shexp-{il}"));
        report(
            &mut lines,
            &mut failures,
            &format!("L{il} ffn_shexp"),
            &sh,
            &oracle_sh,
            2e-2,
            0.999,
        );

        let gated: Vec<f32> = sh.iter().map(|&v| v * sg).collect();
        let oracle_gated = manifest.f32(&format!("ffn_shexp_gated-{il}"));
        report(
            &mut lines,
            &mut failures,
            &format!("L{il} ffn_shexp_gated"),
            &gated,
            &oracle_gated,
            2e-2,
            0.999,
        );

        let ffn: Vec<f32> = moe.iter().zip(gated.iter()).map(|(a, b)| a + b).collect();
        let oracle_ffn = manifest.f32(&format!("ffn_out-{il}"));
        report(
            &mut lines,
            &mut failures,
            &format!("L{il} ffn_out"),
            &ffn,
            &oracle_ffn,
            2e-2,
            0.999,
        );
    }

    let verdict = if failures == 0 {
        "PASS (all gates)".to_string()
    } else {
        format!("FAIL ({failures} gate failures)")
    };
    println!("\n==== cell verdict: {verdict} ====");
    if failures > 0 {
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// One bf16 weight row (`out`) vs an activation vector — the PRIMARY form.
fn dot_row_bf16(out: &[u16], row: usize, n: usize, a: &[f32]) -> f32 {
    let mut acc = 0f32;
    let base = row * n;
    for k in 0..n {
        acc += bf16_f32(out[base + k]) * a[k];
    }
    acc
}

/// One wpre f32 row vs an activation vector. `signs = None` takes the rows
/// as-is (signs kept); `Some(s)` strips them (`wpre·s` = the no-signs payload
/// decode, s^2 = I elementwise).
fn dot_row_w(wpre: &[f32], row: usize, n: usize, a: &[f32], signs: Option<&[f32]>) -> f32 {
    let mut acc = 0f32;
    let base = row * n;
    match signs {
        None => {
            for k in 0..n {
                acc += wpre[base + k] * a[k];
            }
        }
        Some(s) => {
            for k in 0..n {
                acc += wpre[base + k] * s[k] * a[k];
            }
        }
    }
    acc
}

fn bf16_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn softmax256(l: &[f32]) -> Vec<f32> {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out = vec![0f32; l.len()];
    let mut sum = 0f32;
    for (o, &v) in out.iter_mut().zip(l.iter()) {
        *o = (v - m).exp();
        sum += *o;
    }
    for o in out.iter_mut() {
        *o /= sum;
    }
    out
}

/// descending by value, ties -> lower index first (the oracle top-k order
/// convention; the tie margin covers residual order drift)
fn argsort_desc(v: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
    idx
}

/// top-8 SET verdict with the pre-registered tie margin (bench 002): equality,
/// or exactly one pair differing where the two swapped experts are adjacent at
/// the (rank8, rank9) boundary of the ORACLE order and |p_a - p_b| < 5e-4.
fn top8_verdict(oracle_probs: &[f32], ours: &[usize], oracle: &[usize]) -> (bool, String) {
    if ours == oracle {
        return (true, "sets equal".to_string());
    }
    let a: HashSet<usize> = ours.iter().copied().collect();
    let b: HashSet<usize> = oracle.iter().copied().collect();
    let only_ours: Vec<usize> = a.difference(&b).copied().collect();
    let only_orc: Vec<usize> = b.difference(&a).copied().collect();
    if only_ours.len() != 1 || only_orc.len() != 1 {
        return (
            false,
            format!("sets diverge by >1 pair: ours-only {only_ours:?}, oracle-only {only_orc:?}"),
        );
    }
    let (x_id, y_id) = (only_ours[0], only_orc[0]);
    let rank_in = |id: usize| oracle.iter().position(|&e| e == id);
    let (rx, ry) = match (rank_in(x_id), rank_in(y_id)) {
        (Some(r), None) => (9usize, r),
        (None, Some(r)) => (r, 9usize),
        _ => return (false, "swapped pair not at the (8,9) boundary".to_string()),
    };
    if rx.max(ry) != 9 || rx.min(ry) != 7 {
        return (false, format!("swap not adjacent at ranks ({rx},{ry})"));
    }
    let gap = (oracle_probs[x_id] - oracle_probs[y_id]).abs();
    if gap < 5e-4 {
        (
            true,
            format!("tie-exempt swap {x_id}<->{y_id}, gap {gap:.3e} < 5e-4"),
        )
    } else {
        (
            false,
            format!("swap {x_id}<->{y_id} gap {gap:.3e} >= 5e-4"),
        )
    }
}

fn metrics(ours: &[f32], oracle: &[f32]) -> (f32, f64, f32) {
    assert_eq!(ours.len(), oracle.len());
    let mut sd = 0f64;
    let mut so = 0f64;
    let mut max_abs = 0f32;
    let mut mo = 0f64;
    let mut mu = 0f64;
    let mut suu = 0f64;
    let mut soo = 0f64;
    let mut suo = 0f64;
    let n = ours.len() as f64;
    for (&u, &o) in ours.iter().zip(oracle.iter()) {
        let d = (u - o) as f64;
        sd += d * d;
        so += o as f64 * o as f64;
        max_abs = max_abs.max((u - o).abs());
        mo += o as f64;
        mu += u as f64;
    }
    let mu = mu / n;
    let mo = mo / n;
    for (&u, &o) in ours.iter().zip(oracle.iter()) {
        let du = u as f64 - mu;
        let dv = o as f64 - mo;
        suu += du * du;
        soo += dv * dv;
        suo += du * dv;
    }
    let rel_rms = sd.sqrt() / (so.sqrt() + 1e-9);
    let rho = if suu > 0.0 && soo > 0.0 {
        suo / (suu.sqrt() * soo.sqrt())
    } else {
        f64::NAN
    };
    (rel_rms as f32, rho, max_abs)
}

fn report(
    lines: &mut Vec<String>,
    failures: &mut usize,
    name: &str,
    ours: &[f32],
    oracle: &[f32],
    band_rms: f32,
    band_rho: f64,
) {
    let (rel_rms, rho, max_abs) = metrics(ours, oracle);
    let ok = rel_rms <= band_rms && rho >= band_rho;
    if !ok {
        *failures += 1;
    }
    let line = format!(
        "  {name}: rel_rms={rel_rms:.3e} rho={rho:.6} max_abs={max_abs:.3e}  {}",
        if ok { "PASS" } else { "FAIL" }
    );
    println!("{line}");
    lines.push(line);
}

fn report_diag(name: &str, ours: &[f32], oracle: &[f32]) {
    let (rel_rms, rho, max_abs) = metrics(ours, oracle);
    println!(
        "  {name}: rel_rms={rel_rms:.3e} rho={rho:.6} max_abs={max_abs:.3e}  (diagnostic, ungated)"
    );
}

fn raw_to_f32(dt: &Dtype, buf: &[u8]) -> Vec<f32> {
    match dt {
        Dtype::Bf16 => buf.as_chunks::<2>().0.iter()
            .map(|c| bf16_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        Dtype::F16 => buf.as_chunks::<2>().0.iter()
            .map(|c| f16_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        Dtype::F32 => buf.as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        other => panic!("unexpected raw dtype {other:?}"),
    }
}

fn f16_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match exp {
        0 => sign,
        31 => sign | 0x7f80_0000 | (man << 13),
        e => sign | ((e + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

// ---------------------------------------------------------------------------
// dump files
// ---------------------------------------------------------------------------

struct Manifest {
    rows: BTreeMap<String, (String, PathBuf)>,
}

impl Manifest {
    fn f32(&self, name: &str) -> Vec<f32> {
        let (ext, file) = self
            .rows
            .get(name)
            .unwrap_or_else(|| panic!("manifest missing {name}"));
        assert_eq!(ext, "f32", "{name}");
        let bytes = std::fs::read(file).unwrap_or_else(|e| panic!("read {}: {e}", file.display()));
        bytes.as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn i32(&self, name: &str) -> Vec<i32> {
        let (ext, file) = self
            .rows
            .get(name)
            .unwrap_or_else(|| panic!("manifest missing {name}"));
        assert_eq!(ext, "i32", "{name}");
        let bytes = std::fs::read(file).unwrap_or_else(|e| panic!("read {}: {e}", file.display()));
        bytes.as_chunks::<4>().0.iter()
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

fn read_manifest(path: &Path, dir: &str) -> Manifest {
    let text = std::fs::read_to_string(path).expect("manifest.jsonl");
    let mut rows = BTreeMap::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').collect();
        assert!(parts.len() == 7, "manifest line: {line}");
        // name,ext,ne0..ne3,file(basename) — dedupe repeated names (last wins)
        rows.insert(
            parts[0].to_string(),
            (parts[1].to_string(), Path::new(dir).join(parts[6])),
        );
    }
    Manifest { rows }
}
