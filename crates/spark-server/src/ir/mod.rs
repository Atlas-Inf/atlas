// SPDX-License-Identifier: AGPL-3.0-only
//
// Canonical, model-agnostic chat IR. One IR, N adapters: each API
// surface (OpenAI chat, OpenAI Responses, Anthropic) converts its wire
// format into these types, and the core pipeline (`build_msg_entries`,
// template rendering) reads only the IR — never an endpoint-specific
// request/response type. This is the narrow waist that keeps the
// OpenAI/Anthropic surfaces from drifting (AGENTS.md).

pub mod message;
pub mod request;
pub mod response;
pub mod stream;

pub use message::{ContentPart, ImageData, MediaKind, Message, Role, VideoSource};
pub use request::{
    ChatRequest, EffortLevel, MAX_TOKENS_UNSET, ReasoningEffort, ResponseFormat, SamplingParams,
    ThinkingDirective, parse_wire_effort, resolve_max_tokens,
};
pub use response::{
    ChatResponse, Choice, ChoiceLogprobs, FINISH_REASON_TIMEOUT, FinishReason, TokenLogprob, Usage,
    is_cut_short,
};
pub use stream::{ClientGone, DeltaStream, StreamDelta, next_while_read};

#[cfg(test)]
mod tests;
