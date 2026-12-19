// SPDX-License-Identifier: AGPL-3.0-only

//! Window-sizing invariants for [`DeepseekV41VisionTower::required_output_rows`].

use super::DeepseekV41VisionTower;
use crate::vision_limits::{VisionRowLimits, worst_chunk_rows};

const MAX_IMAGE_TOKENS: usize = 1024;
const CHUNK_32K: usize = 32_784;

#[test]
fn small_or_unset_batch_keeps_eight_image_floor() {
    assert_eq!(
        DeepseekV41VisionTower::required_output_rows(MAX_IMAGE_TOKENS, 0),
        8192
    );
    assert_eq!(
        DeepseekV41VisionTower::required_output_rows(MAX_IMAGE_TOKENS, 4096),
        8192
    );
    assert_eq!(
        DeepseekV41VisionTower::required_output_rows(MAX_IMAGE_TOKENS, 6144),
        8192
    );
}

#[test]
fn large_prefill_chunk_covers_chunk_plus_two_boundary_images() {
    assert_eq!(
        DeepseekV41VisionTower::required_output_rows(MAX_IMAGE_TOKENS, 8208),
        10_256
    );
    assert_eq!(
        DeepseekV41VisionTower::required_output_rows(MAX_IMAGE_TOKENS, 16_400),
        18_448
    );
    assert_eq!(
        DeepseekV41VisionTower::required_output_rows(MAX_IMAGE_TOKENS, CHUNK_32K),
        CHUNK_32K + 2 * MAX_IMAGE_TOKENS
    );
}

#[test]
fn multi_image_requests_never_exceed_window_on_32k_prefill_chunk() {
    let window = DeepseekV41VisionTower::required_output_rows(MAX_IMAGE_TOKENS, CHUNK_32K);
    let default_limits = VisionRowLimits::resolve(window, CHUNK_32K, 32_768, 1_048_576, 65_536);

    // Exact regression case: 9 screenshots at 968 tokens each (8712 rows) used
    // to be rejected against the hard-coded 8192-row buffer.
    let nine = vec![968; 9];
    assert!(default_limits.check(&nine, false).is_ok());

    // 32 max-size images (32768 rows) fit the default per-request cap.
    let thirty_two = vec![MAX_IMAGE_TOKENS; 32];
    assert!(default_limits.check(&thirty_two, false).is_ok());

    // Across multiple chunks (with raised request/in-flight caps), even 64
    // max-size images (65536 rows > 32K chunk) never trip the encoder window.
    let extended_limits = VisionRowLimits::resolve(window, CHUNK_32K, 65_536, 1_048_576, 131_072);
    let sixty_four = vec![MAX_IMAGE_TOKENS; 64];
    assert!(worst_chunk_rows(&sixty_four, CHUNK_32K) <= window);
    assert!(extended_limits.check(&sixty_four, false).is_ok());
}

#[test]
fn max_prefill_window_stays_within_one_gib_wire_payload_limit() {
    // Preflight caps max_batch_tokens at 65535; BF16 rows at hidden=5120 must
    // stay below vision_transport::VISION_MAX_PAYLOAD_BYTES (1 GiB).
    let rows = DeepseekV41VisionTower::required_output_rows(MAX_IMAGE_TOKENS, 65_535);
    assert!(rows * 5120 * 2 <= (1usize << 30));
}
