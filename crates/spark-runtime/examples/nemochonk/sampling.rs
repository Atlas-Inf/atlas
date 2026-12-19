// SPDX-License-Identifier: AGPL-3.0-only
//! Full-vocabulary temperature and relative-probability sampling.
use super::*;
use std::io::Read;

pub(super) fn draw(logits: &[u8], [temp, min_p]: [f32; 2], u: f64) -> Result<u32> {
    let vals = logits
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()));
    let top = vals.clone().fold(f32::NEG_INFINITY, f32::max);
    ensure!(
        top.is_finite() && vals.clone().all(|x| !x.is_nan()),
        "invalid logits"
    );
    let weights = vals.map(|x| {
        let p = ((x as f64 - top as f64) / temp as f64).exp();
        if p < min_p as f64 { 0. } else { p }
    });
    let mut cut = u * weights.clone().sum::<f64>();
    let mut last = 0;
    for (i, p) in weights.enumerate() {
        if p > 0. {
            last = i as u32;
            cut -= p;
            if cut < 0. {
                break;
            }
        }
    }
    Ok(last)
}

pub(super) fn pack_params(specs: &[Option<[f32; 2]>]) -> Result<Vec<u8>> {
    let mut rand_bytes = vec![0u8; specs.len() * 8];
    if specs.iter().any(Option::is_some) {
        std::fs::File::open("/dev/urandom")?.read_exact(&mut rand_bytes)?;
    }
    let mut out = Vec::with_capacity(specs.len() * 16);
    for (spec, chunk) in specs.iter().zip(rand_bytes.chunks_exact(8)) {
        let (temp, min_p, u) = match *spec {
            Some([t, mp]) => {
                let raw = u64::from_le_bytes(chunk.try_into().unwrap());
                (t, mp, (raw >> 11) as f64 / (1_u64 << 53) as f64)
            }
            None => (0.0f32, 0.0f32, 0.0f64),
        };
        let ub = u.to_bits();
        out.extend_from_slice(&temp.to_le_bytes());
        out.extend_from_slice(&min_p.to_le_bytes());
        out.extend_from_slice(&(ub as u32).to_le_bytes());
        out.extend_from_slice(&((ub >> 32) as u32).to_le_bytes());
    }
    Ok(out)
}

pub(super) fn sample(e: &forward::Engine<'_>, params: [f32; 2]) -> Result<u32> {
    let mut logits = vec![0; VOCAB as usize * 4];
    e.gpu.copy_d2h(e.slot(13), &mut logits)?;
    let mut bytes = [0; 8];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    let u = (u64::from_le_bytes(bytes) >> 11) as f64 / (1_u64 << 53) as f64;
    draw(&logits, params, u)
}

#[cfg(test)]
#[test]
fn temperature_and_min_p() {
    let b: Vec<_> = [-1.0_f32, 0., -1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(draw(&b, [1., 0.], 0.1).unwrap(), 0);
    assert_eq!(draw(&b, [1., 0.5], 0.1).unwrap(), 1);
    assert_eq!(draw(&b, [2., 0.5], 0.9).unwrap(), 2);
    assert!(draw(&f32::NAN.to_le_bytes(), [1., 0.], 0.1).is_err());
}
