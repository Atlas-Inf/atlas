// SPDX-License-Identifier: AGPL-3.0-only

//! The output items of one streamed response. At most one item is open. Its
//! index is the number of items already done, and its id follows from that,
//! so a reply can hold any number of items in any order.

use crate::ir::{FinishReason, StreamDelta, Usage};
use crate::openai::{
    ResponsesContentPart, ResponsesOutputItem as Item, ResponsesStreamEvent as Ev,
    ResponsesSummaryPart,
};

enum Open {
    Reasoning(String),
    Message(String),
    Call {
        call_id: String,
        name: String,
        arguments: String,
    },
}

/// How the pipeline's stream ended.
pub(super) enum End {
    Finished(FinishReason, Usage),
    /// The error payload.
    Failed(String),
}

pub(super) struct StreamItems {
    resp_id: String,
    pub(super) seq: u64,
    open: Option<Open>,
    pub(super) done: Vec<Item>,
    /// Id and index of the newest message item: what a refusal refers to.
    pub(super) message: (String, usize),
    pub(super) refusal: Option<String>,
    pub(super) end: Option<End>,
}

impl StreamItems {
    pub(super) fn new(resp_id: String, seq: u64) -> Self {
        Self {
            message: (format!("msg_{resp_id}_0"), 0),
            resp_id,
            seq,
            open: None,
            done: Vec::new(),
            refusal: None,
            end: None,
        }
    }

    /// The next event's sequence number.
    fn next(&mut self) -> u64 {
        self.seq += 1;
        self.seq - 1
    }

    fn open_id(&self) -> String {
        let kind = match self.open {
            Some(Open::Reasoning(_)) => "rs",
            Some(Open::Call { .. }) => "fc",
            Some(Open::Message(_)) | None => "msg",
        };
        format!("{kind}_{}_{}", self.resp_id, self.done.len())
    }

    pub(super) fn on_delta(&mut self, delta: StreamDelta, out: &mut Vec<Ev>) {
        match delta {
            StreamDelta::Reasoning { text, .. } if !text.is_empty() => {
                if !matches!(self.open, Some(Open::Reasoning(_))) {
                    self.start(Open::Reasoning(String::new()), out);
                }
                if let Some(Open::Reasoning(buf)) = &mut self.open {
                    buf.push_str(&text);
                }
                out.push(Ev::ReasoningSummaryTextDelta {
                    sequence_number: self.next(),
                    item_id: self.open_id(),
                    output_index: self.done.len(),
                    summary_index: 0,
                    delta: text,
                });
            }
            StreamDelta::Content { text, .. } if !text.is_empty() => {
                if !matches!(self.open, Some(Open::Message(_))) {
                    self.start(Open::Message(String::new()), out);
                }
                if let Some(Open::Message(buf)) = &mut self.open {
                    buf.push_str(&text);
                }
                out.push(Ev::OutputTextDelta {
                    sequence_number: self.next(),
                    item_id: self.open_id(),
                    output_index: self.done.len(),
                    content_index: 0,
                    delta: text,
                });
            }
            StreamDelta::ToolCallStart { id, name, .. } => {
                let call = Open::Call {
                    call_id: id,
                    name,
                    arguments: String::new(),
                };
                self.start(call, out);
            }
            StreamDelta::ToolCallArgs { fragment, .. } if !fragment.is_empty() => {
                let Some(Open::Call { arguments, .. }) = &mut self.open else {
                    tracing::warn!("responses stream: tool-call arguments with no open call");
                    return;
                };
                arguments.push_str(&fragment);
                out.push(Ev::FunctionCallArgumentsDelta {
                    sequence_number: self.next(),
                    item_id: self.open_id(),
                    output_index: self.done.len(),
                    delta: fragment,
                });
            }
            // Post-hoc: one delta carries the whole refusal sentence.
            StreamDelta::Refusal { text } if !text.is_empty() => {
                out.push(Ev::RefusalDelta {
                    sequence_number: self.next(),
                    item_id: self.message.0.clone(),
                    output_index: self.message.1,
                    content_index: 0,
                    delta: text.clone(),
                });
                self.refusal = Some(text);
            }
            StreamDelta::Finish { reason, usage, .. } => {
                self.end = Some(End::Finished(reason, usage));
            }
            StreamDelta::Error { message } => self.end = Some(End::Failed(message)),
            StreamDelta::Reasoning { .. }
            | StreamDelta::Content { .. }
            | StreamDelta::ToolCallArgs { .. }
            | StreamDelta::Refusal { .. }
            | StreamDelta::Logprobs(_) => {}
        }
    }

    /// Closes the open item, then opens `item`.
    fn start(&mut self, item: Open, out: &mut Vec<Ev>) {
        self.close(out);
        self.open = Some(item);
        let (id, output_index) = (self.open_id(), self.done.len());
        let added = match self.open.as_ref().expect("just opened") {
            Open::Reasoning(_) => Item::Reasoning {
                id: id.clone(),
                summary: vec![],
            },
            Open::Message(_) => Item::Message {
                id: id.clone(),
                status: "in_progress",
                role: "assistant",
                content: vec![],
            },
            Open::Call { call_id, name, .. } => Item::FunctionCall {
                id: id.clone(),
                call_id: call_id.clone(),
                name: name.clone(),
                arguments: String::new(),
                status: "in_progress",
            },
        };
        out.push(Ev::OutputItemAdded {
            sequence_number: self.next(),
            output_index,
            item: added,
        });
        match self.open {
            Some(Open::Reasoning(_)) => out.push(Ev::ReasoningSummaryPartAdded {
                sequence_number: self.next(),
                item_id: id,
                output_index,
                summary_index: 0,
                part: ResponsesSummaryPart::SummaryText {
                    text: String::new(),
                },
            }),
            Some(Open::Message(_)) => {
                self.message = (id.clone(), output_index);
                out.push(Ev::ContentPartAdded {
                    sequence_number: self.next(),
                    item_id: id,
                    output_index,
                    content_index: 0,
                    part: ResponsesContentPart::OutputText {
                        text: String::new(),
                        annotations: None,
                    },
                });
            }
            _ => {}
        }
    }

    /// Closes the open item, if any, and records it in `done`.
    pub(super) fn close(&mut self, out: &mut Vec<Ev>) {
        let (item_id, output_index) = (self.open_id(), self.done.len());
        let item = match self.open.take() {
            None => return,
            Some(Open::Reasoning(text)) => {
                let part = ResponsesSummaryPart::SummaryText { text: text.clone() };
                out.push(Ev::ReasoningSummaryTextDone {
                    sequence_number: self.next(),
                    item_id: item_id.clone(),
                    output_index,
                    summary_index: 0,
                    text,
                });
                out.push(Ev::ReasoningSummaryPartDone {
                    sequence_number: self.next(),
                    item_id: item_id.clone(),
                    output_index,
                    summary_index: 0,
                    part: part.clone(),
                });
                Item::Reasoning {
                    id: item_id,
                    summary: vec![part],
                }
            }
            Some(Open::Message(text)) => {
                out.push(Ev::OutputTextDone {
                    sequence_number: self.next(),
                    item_id: item_id.clone(),
                    output_index,
                    content_index: 0,
                    text: text.clone(),
                });
                Item::Message {
                    id: item_id,
                    status: "completed",
                    role: "assistant",
                    content: vec![ResponsesContentPart::OutputText {
                        annotations: crate::openai::merged_annotations(&text),
                        text,
                    }],
                }
            }
            Some(Open::Call {
                call_id,
                name,
                arguments,
            }) => {
                out.push(Ev::FunctionCallArgumentsDone {
                    sequence_number: self.next(),
                    item_id: item_id.clone(),
                    output_index,
                    arguments: arguments.clone(),
                });
                Item::FunctionCall {
                    id: item_id,
                    call_id,
                    name,
                    arguments,
                    status: "completed",
                }
            }
        };
        self.done.push(item.clone());
        out.push(Ev::OutputItemDone {
            sequence_number: self.next(),
            output_index,
            item,
        });
    }
}

#[cfg(test)]
#[path = "items_tests.rs"]
mod tests;
