// SPDX-License-Identifier: AGPL-3.0-only

//! The reply channel of a buffered (`stream: false`) request, with the
//! request's client stop strings. A stop string that spans several tokens has
//! no stop token, so the scheduler matches it on the decoded text and ends the
//! sequence on the token that completes it, on every decode path.

use tokio::sync::oneshot;

use super::inference_types::InferenceResponse;

/// Incremental detokenizer: `(tokens, prefix_offset, read_offset) -> new text`
/// (`ChatTokenizer::incremental_decode`).
type Decode = Box<dyn Fn(&[u32], &mut usize, &mut usize) -> String + Send>;

pub struct StopWatch {
    stops: Vec<String>,
    decode: Decode,
    /// First output token after the reasoning block: stop strings match
    /// content only, as on the streaming path.
    start: usize,
    prefix: usize,
    read: usize,
    /// Decoded text a later token could still complete a stop string in.
    tail: String,
    matched: bool,
}

impl StopWatch {
    /// `None` when no stop string is set.
    pub fn new(stops: &[String], decode: Decode) -> Option<Self> {
        let stops: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        (!stops.is_empty()).then_some(Self {
            stops,
            decode,
            start: 0,
            prefix: 0,
            read: 0,
            tail: String::new(),
            matched: false,
        })
    }

    /// Whether `output`, which just grew, completes a stop string.
    pub fn hit(&mut self, output: &[u32], inside_thinking: bool) -> bool {
        // A new reasoning block, or a rollback below what was decoded.
        if inside_thinking || output.len() < self.start + self.read {
            self.start = if inside_thinking {
                output.len()
            } else {
                self.start.min(output.len())
            };
            (self.prefix, self.read) = (0, 0);
            self.tail.clear();
        }
        let text = (self.decode)(&output[self.start..], &mut self.prefix, &mut self.read);
        self.tail.push_str(&text);
        self.matched = self.stops.iter().any(|s| self.tail.contains(s.as_str()));
        let keep = self.stops.iter().map(String::len).max().unwrap_or(1) - 1;
        let cut = self
            .tail
            .floor_char_boundary(self.tail.len().saturating_sub(keep));
        self.tail.drain(..cut);
        self.matched
    }
}

pub struct BlockingTx {
    tx: oneshot::Sender<anyhow::Result<InferenceResponse>>,
    stop: Option<StopWatch>,
}

impl BlockingTx {
    pub fn new(
        tx: oneshot::Sender<anyhow::Result<InferenceResponse>>,
        stop: Option<StopWatch>,
    ) -> Self {
        Self { tx, stop }
    }

    pub fn stop_hit(&mut self, output: &[u32], inside_thinking: bool) -> bool {
        self.stop
            .as_mut()
            .is_some_and(|w| w.hit(output, inside_thinking))
    }

    /// Whether a stop string ended the sequence.
    pub fn stop_matched(&self) -> bool {
        self.stop.as_ref().is_some_and(|w| w.matched)
    }

    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    #[allow(clippy::result_large_err)]
    pub fn send(
        self,
        r: anyhow::Result<InferenceResponse>,
    ) -> Result<(), anyhow::Result<InferenceResponse>> {
        self.tx.send(r)
    }
}

impl From<oneshot::Sender<anyhow::Result<InferenceResponse>>> for BlockingTx {
    fn from(tx: oneshot::Sender<anyhow::Result<InferenceResponse>>) -> Self {
        Self::new(tx, None)
    }
}

#[cfg(test)]
#[path = "blocking_tx_tests.rs"]
mod tests;
