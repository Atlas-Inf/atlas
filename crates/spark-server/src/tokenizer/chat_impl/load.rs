// SPDX-License-Identifier: AGPL-3.0-only
//! `ChatTokenizer::from_model_dir`/`from_model_dir_with` — tokenizer + template load (extracted; identical content).

use super::*;

impl ChatTokenizer {
    /// Locate the directory carrying `tokenizer.json`: `model_dir` itself when
    /// present, else `model_dir/tokenizer-compat/` (Qwen4 ships `tiktoken.model`
    /// at the root and places the HF compatibility tokenizer and Jinja template
    /// under `tokenizer-compat/`).
    pub(crate) fn resolve_tokenizer_dir(model_dir: &Path) -> std::path::PathBuf {
        if model_dir.join("tokenizer.json").exists() {
            model_dir.to_path_buf()
        } else {
            let compat = model_dir.join("tokenizer-compat");
            if compat.join("tokenizer.json").exists() {
                compat
            } else {
                model_dir.to_path_buf()
            }
        }
    }

    pub fn from_model_dir(
        model_dir: &Path,
        eos_token_id: u32,
        supports_thinking: bool,
        model_type: &str,
        // MODEL.toml `[behavior].jinja_template`; empty = derive from
        // `model_type`.
        template_override: &str,
        repo_root: Option<&Path>,
        disable_template_overrides: bool,
        // MODEL.toml `[behavior].verbatim_prompt`: `tojson` spaced like
        // Python's `json.dumps`, as transformers renders it (otherwise the
        // process-wide `ATLAS_USE_HF_REF_JSON_DUMPS` choice), and an
        // effort-silent render keeps the template's own effort default.
        verbatim_prompt: bool,
    ) -> Result<Self> {
        let tok_dir = Self::resolve_tokenizer_dir(model_dir);
        let tokenizer_path = tok_dir.join("tokenizer.json");
        let tekken_path = tok_dir.join("tekken.json");
        let (mut tokenizer, tokenizer_source) = if tokenizer_path.exists() {
            (
                Tokenizer::from_file(&tokenizer_path)
                    .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?,
                tokenizer_path.clone(),
            )
        } else if tekken_path.exists() {
            (
                crate::tokenizer::tekken::load_tekken_tokenizer(&tekken_path)?,
                tekken_path.clone(),
            )
        } else {
            (
                Tokenizer::from_file(&tokenizer_path)
                    .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?,
                tokenizer_path.clone(),
            )
        };
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow::anyhow!("Failed to disable tokenizer truncation: {e}"))?;

        // Template-source priority.
        //
        // Conceptually the default is now MODEL-FIRST: render off the
        // model's OWN `chat_template.jinja` / `tokenizer_config.json`.
        // Atlas's cross-cutting behaviors (autoclose-think,
        // think-control, F76 arg-parse) are applied in Rust
        // message-preprocessing (see `preprocess_for_render`), so a model
        // no longer needs a bespoke `jinja-templates/{model_type}.jinja`
        // override that is otherwise a byte-copy of its own template.
        // This is what makes `holo3_1_moe.jinja` REDUNDANT: Holo renders
        // correctly off its own template + Rust behaviors. (The override
        // file itself is still present for now only because
        // `tokenizer/tests.rs::render_holo_template_*` reads it directly;
        // it goes away together with those tests.)
        //
        // A `jinja-templates/{model_type}.jinja` override is OPT-IN by
        // FILE PRESENCE: dropping the file in is the explicit signal that
        // this model genuinely needs a template fix the Rust preprocessing
        // can't express (MiniMax's `_args.items()`, Gemma-4's
        // `strip_thinking`, etc.). We deliberately do NOT prefer the
        // model's own template when such a file exists — that would
        // silently undo those fixes. Instead, the operator opts OUT of all
        // overrides with `--disable-template-overrides`, which forces
        // every model onto its own template (relying purely on the Rust
        // behaviors).
        //
        // Priority (high → low):
        //   1. jinja-templates/<template> override, where <template> is
        //      MODEL.toml [behavior].jinja_template when set and
        //      {model_type}.jinja otherwise
        //      (opt-in: file present AND overrides not disabled)
        //   2. tokenizer_config.json / chat_template.jinja (the MODEL's own)
        //   3. bundled Muse Glimmer / NemoChonk templates for their model
        //      types when the checkpoint has none (keeps standalone serve
        //      independent of the process working directory)
        //   4. Default ChatML fallback
        let override_tmpl = if disable_template_overrides {
            None
        } else {
            crate::tokenizer::jinja_helpers::load_override_template(
                model_type,
                template_override,
                repo_root,
            )
        };
        let config_tmpl = match crate::tokenizer::jinja_helpers::load_config_template(model_dir)? {
            Some(t) => Some(t),
            None if tok_dir != model_dir => {
                crate::tokenizer::jinja_helpers::load_config_template(&tok_dir)?
            }
            None => None,
        };
        let chat_template = if let Some(override_tmpl) = override_tmpl {
            override_tmpl
        } else if let Some(config_tmpl) = config_tmpl {
            config_tmpl
        } else if model_type == "muse_glimmer" {
            const BUNDLED_MUSE_GLIMMER_JINJA: &str =
                include_str!("../../../../../jinja-templates/muse_glimmer.jinja");
            tracing::info!(
                "Using bundled Muse Glimmer Jinja template ({} chars)",
                BUNDLED_MUSE_GLIMMER_JINJA.len()
            );
            crate::tokenizer::jinja_helpers::convert_python_jinja_to_minijinja(
                BUNDLED_MUSE_GLIMMER_JINJA,
            )
        } else if model_type == "nemochonk_nano" {
            const BUNDLED_NEMOCHONK_JINJA: &str =
                include_str!("../../../../../jinja-templates/nemochonk_nano.jinja");
            tracing::info!(
                "Using bundled NemoChonk Jinja template ({} chars)",
                BUNDLED_NEMOCHONK_JINJA.len()
            );
            crate::tokenizer::jinja_helpers::convert_python_jinja_to_minijinja(
                BUNDLED_NEMOCHONK_JINJA,
            )
        } else {
            tracing::warn!("No chat template found — using default ChatML");
            crate::tokenizer::jinja_helpers::default_chatml_template(supports_thinking)
        };

        let build_env = |t: &str| {
            if verbatim_prompt {
                crate::tokenizer::jinja_helpers::build_jinja_env_with(
                    t,
                    crate::tokenizer::jinja_helpers::ToolJsonStyle::HfSpaced,
                )
            } else {
                crate::tokenizer::jinja_helpers::build_jinja_env(t)
            }
        };
        let jinja_env = build_env(&chat_template)?;

        // Load OpenAI-variant template if it exists (jinja-templates/openai/{model_type}.jinja).
        // This variant gates historical <think> wrappers on enable_thinking, preventing
        // spontaneous thinking during tool-use when thinking is disabled.
        //
        // It lives under `jinja-templates/` too, so `--disable-template-overrides`
        // skips it: the flag promises the MODEL's own template, and the chat
        // completions path renders through this variant whenever it exists. Before
        // this, Qwen3.6-35B kept the qwen3_5_moe variant under the flag — and that
        // variant ignores `preserve_thinking`, dropping prior-turn reasoning.
        let openai_jinja_env = if disable_template_overrides {
            None
        } else {
            crate::tokenizer::jinja_helpers::load_openai_template(model_type, repo_root).and_then(
                |tmpl| {
                    tracing::info!("Loaded OpenAI-variant Jinja template for {model_type}");
                    build_env(&tmpl).ok()
                },
            )
        };
        let effort_uses_off = chat_template.contains("'xhigh', 'high', 'low', 'off'");
        // The checkpoint ships `encoding_qwen4.py`: its segment-aware
        // anti-injection encoding, not a flat template render. The
        // `effort_uses_off` template is its byte-identical stand-in, so a
        // checkpoint that ships only the template still takes this path.
        let chat_encoding = match model_type {
            "deepseek_v4" => ChatEncoding::Deepseek(crate::tokenizer::deepseek_v4::Dialect::V4),
            "deepseek_v41" => ChatEncoding::Deepseek(crate::tokenizer::deepseek_v4::Dialect::V41),
            "qwen4_exp" if model_dir.join("encoding_qwen4.py").exists() || effort_uses_off => {
                ChatEncoding::Qwen4
            }
            _ => ChatEncoding::Jinja,
        };
        if chat_encoding != ChatEncoding::Jinja {
            tracing::info!(
                "Using checkpoint-native {} message encoding",
                match chat_encoding {
                    ChatEncoding::Qwen4 => "Qwen4 segment-aware",
                    _ => "DeepSeek",
                }
            );
        }

        // Data segments of the Qwen4 encoding must not recognize special
        // tokens: the same tokenizer.json minus `added_tokens`.
        let plain_tokenizer = if chat_encoding == ChatEncoding::Qwen4 {
            let mut json: serde_json::Value = serde_json::from_slice(
                &std::fs::read(&tokenizer_path)
                    .map_err(|e| anyhow::anyhow!("Failed to read tokenizer: {e}"))?,
            )
            .map_err(|e| anyhow::anyhow!("Failed to parse tokenizer.json: {e}"))?;
            json["added_tokens"] = serde_json::json!([]);
            let mut plain = Tokenizer::from_bytes(
                serde_json::to_vec(&json)
                    .map_err(|e| anyhow::anyhow!("Failed to reserialize tokenizer.json: {e}"))?,
            )
            .map_err(|e| anyhow::anyhow!("Failed to load plain tokenizer: {e}"))?;
            plain
                .with_truncation(None)
                .map_err(|e| anyhow::anyhow!("Failed to disable tokenizer truncation: {e}"))?;
            Some(plain)
        } else {
            None
        };

        // nemotron_h_omni: `<image>`(18) placeholders expand to
        // `<img>`(19) + N x id-18 + `</img>`(20) per the checkpoint's
        // processing_nemotron_h_omni.py. Resolve the three ids once.
        let omni_image_tokens = if model_type == "nemotron_h_omni" {
            let e = |t: &str| -> Option<u32> {
                tokenizer.encode(t, false).ok().and_then(|enc| {
                    let ids = enc.get_ids();
                    (ids.len() == 1).then(|| ids[0])
                })
            };
            match (e("<image>"), e("<img>"), e("</img>")) {
                (Some(img), Some(start), Some(end)) => Some((img, start, end)),
                _ => anyhow::bail!(
                    "nemotron_h_omni tokenizer is missing <image>/<img>/</img> special tokens"
                ),
            }
        } else {
            None
        };

        if model_type == "hy_v4_flash" {
            super::super::hy4::validate(&tokenizer)?;
        }
        tracing::info!("Loaded tokenizer from {}", tokenizer_source.display());
        Ok(Self {
            tokenizer,
            plain_tokenizer,
            large_encode_gate: crate::tokenizer::large_encode::configured(
                std::env::var("ATLAS_LARGE_ENCODE_CONCURRENCY")
                    .ok()
                    .as_deref(),
            )
            .map_err(anyhow::Error::msg)?,
            ids_only: crate::tokenizer::ids_only::configured(
                std::env::var("ATLAS_TOKENIZER_IDS_ONLY").ok().as_deref(),
            )
            .map_err(anyhow::Error::msg)?,
            eos_token_id,
            supports_thinking,
            glm_tool_markup_as_text: matches!(model_type, "glm5_next" | "qwen4_exp"),
            // Inkling 2 names a tool result by matching its tool_call_id.
            tool_call_ids_in_template: matches!(model_type, "glm5_next" | "inkling2_loop")
                || chat_encoding != ChatEncoding::Jinja,
            chat_encoding,
            omni_image_tokens,
            chat_template,
            jinja_env,
            openai_jinja_env,
            verbatim_prompt,
            effort_uses_off,
        })
    }
}
