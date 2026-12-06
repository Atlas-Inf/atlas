// SPDX-License-Identifier: AGPL-3.0-only

//! Tag names of the Poolside v1 call layout,
//! `<CALL>NAME<KEY>K</KEY><VALUE>V</VALUE></CALL>`, which GLM/Laguna emit
//! bare and Hy4 emits namespaced inside an envelope.

pub struct PoolsideTags {
    pub call: &'static str,
    pub key: &'static str,
    pub value: &'static str,
    /// The block wrapping a turn's calls (`<ENVELOPE>…</ENVELOPE>`), which a
    /// forced call emits around itself.
    pub envelope: Option<&'static str>,
    /// Whether `<{call}>` and `<{key}>` are dedicated atomic tokens in the
    /// model tokenizer (as in HY4's `<tool_call:opensource>` /
    /// `<arg_key:opensource>`, token 120040). When true, automatic-mode
    /// `triggered_tags` must trigger on the shared `<{call}>` opener rather
    /// than `<{call}>{name}<`: a trigger ending in `<` stays inside
    /// `TagDispatch` until that trailing `<` is matched, which consumes the
    /// opening `<` of `<arg_key:opensource>` at the `TagDispatch` → tag-body
    /// boundary and causes xgrammar to reject the atomic `<arg_key:opensource>`
    /// token (collapsing to byte-prefix tokens `a`, `ar`, `arg`).
    pub atomic_call_marker: bool,
}

pub const POOLSIDE_V1_TAGS: PoolsideTags = PoolsideTags {
    call: "tool_call",
    key: "arg_key",
    value: "arg_value",
    envelope: None,
    atomic_call_marker: false,
};

pub const HY4_TAGS: PoolsideTags = PoolsideTags {
    call: "tool_call:opensource",
    key: "arg_key:opensource",
    value: "arg_value:opensource",
    envelope: Some("tool_calls:opensource"),
    atomic_call_marker: true,
};

impl PoolsideTags {
    /// `</KEY>{separator}<VALUE>`, between an argument name and its value.
    /// `separator` is `GrammarEngine::poolside_tag_separator` (`"\n"` for
    /// bailing_moe_v3_vl's checkpoint layout, `""` for every other format).
    pub(super) fn key_to_value(&self, separator: &str) -> String {
        format!("</{}>{separator}<{}>", self.key, self.value)
    }

    /// The (opener, closer) wrapping a forced call: the call tag inside the
    /// envelope when the format has one.
    pub(super) fn forced_frame(&self) -> (String, String) {
        let (open, close) = (format!("<{}>", self.call), format!("</{}>", self.call));
        match self.envelope {
            Some(envelope) => (
                format!("<{envelope}>{open}"),
                format!("{close}</{envelope}>"),
            ),
            None => (open, close),
        }
    }
}
