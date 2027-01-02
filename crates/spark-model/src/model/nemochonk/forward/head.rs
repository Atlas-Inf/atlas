// SPDX-License-Identifier: AGPL-3.0-only
//! Vocabulary-head sidecars. Native serving uses exact FP32 logits, so the
//! example runner's approximate screening sidecars are not constructed.
use super::*;

pub(super) fn init_sidecars(
    _gpu: &dyn GpuBackend,
    _w: P,
    screen: bool,
    draft: bool,
    cert_mode: bool,
    _cert_q4: bool,
    _cert_dual: bool,
    _q2_greedy: bool,
) -> Result<[P; 8]> {
    ensure!(
        !screen && !draft && !cert_mode,
        "NemoChonk screened/draft head is unsupported"
    );
    Ok([P::NULL; 8])
}
