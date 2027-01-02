// SPDX-License-Identifier: AGPL-3.0-only
//
// Canonical chat IR (streaming direction). The streaming generation
// core emits a flat sequence of these provider-neutral deltas; each API
// surface owns a thin encoder that turns them into its SSE wire format
// (OpenAI chat: `openai::delta_to_chunk_events`). Emission sites never
// build wire chunks directly, so surfaces cannot drift on framing.

/// One streaming output event from the generation core. Each API
/// surface encodes these into its own SSE wire format.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamDelta {
    /// Assistant text fragment. `token_ids` are the exact sampled ids
    /// for this fragment (empty unless the client opted in).
    Content { text: String, token_ids: Vec<u32> },
    /// Logprobs of one generated token, sent ahead of the deltas its text
    /// lands in (that text can be held back, split or suppressed).
    Logprobs(super::ChoiceLogprobs),
    /// Reasoning/thinking fragment.
    Reasoning { text: String, token_ids: Vec<u32> },
    /// A tool call opens: OpenAI-slot `index`, call id, tool name.
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    /// Argument JSON fragment for the open tool call at `index`.
    ToolCallArgs {
        index: usize,
        fragment: String,
        token_ids: Vec<u32>,
    },
    /// Refusal message (safety classifier).
    Refusal { text: String },
    /// Terminal event: finish reason + final usage. `token_ids` are the
    /// residual sampled ids not yet attached to any earlier delta
    /// (tokens whose decoded text was buffered or suppressed, tool-call
    /// body tokens); carrying them on the terminal event keeps
    /// Σ token_ids == `usage.completion_tokens` for clients that opted
    /// into `return_token_ids`.
    Finish {
        reason: super::response::FinishReason,
        usage: super::response::Usage,
        token_ids: Vec<u32>,
        /// #55 (Enntity/atlas 8150f896): the server-side guard that cut
        /// this response, when one did. Extension field on the final
        /// wire chunk; additive, ignored by every SDK.
        guard_stop: Option<&'static str>,
        /// The client `stop` sequence that ended the reply, if one did.
        matched_stop: Option<String>,
    },
    /// Stream-level error payload, sent verbatim as SSE data.
    Error { message: String },
}

/// Boxed stream of deltas — the streaming counterpart of
/// [`super::ChatResponse`]: the pipeline produces it, each surface
/// encoder consumes it.
pub type DeltaStream = std::pin::Pin<Box<dyn futures::Stream<Item = StreamDelta> + Send>>;

/// The client closed its connection.
#[derive(Debug, PartialEq)]
pub struct ClientGone;

/// The next delta for the client reading `tx`, or [`ClientGone`] as soon as it
/// leaves. Nothing is sent while a prompt loads, so waiting for a failed send
/// would load the whole prompt for a reply nobody reads. Dropping `deltas`
/// then is what stops the request.
pub async fn next_while_read<T>(
    deltas: &mut DeltaStream,
    tx: &tokio::sync::mpsc::Sender<T>,
) -> Result<Option<StreamDelta>, ClientGone> {
    use futures::StreamExt;
    tokio::select! {
        biased;
        _ = tx.closed() => Err(ClientGone),
        delta = deltas.next() => Ok(delta),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_client_that_leaves_while_the_prompt_loads_is_noticed() {
        let (tx, rx) = tokio::sync::mpsc::channel::<()>(1);
        let mut loading: DeltaStream = Box::pin(futures::stream::pending());
        let mut ended: DeltaStream = Box::pin(futures::stream::empty());
        assert!(matches!(next_while_read(&mut ended, &tx).await, Ok(None)));
        let waiting = tokio::spawn(async move { next_while_read(&mut loading, &tx).await.err() });
        tokio::task::yield_now().await;
        drop(rx);
        assert_eq!(waiting.await.unwrap(), Some(ClientGone));
    }
}
