// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Chat prompt rendering for DeepSeek-V4.1 (`encoding/encoding.py::encode_messages`),
//! Qwen4 (`encoding_qwen4.py`), HY-V4-Flash, and generic ChatML (`Qwen3.5-35B-A3B` / `Qwen2.5`),
//! including multimodal (`image_url` / `video_url`) content part extraction gated on model vision
//! capabilities.

use serde::{Deserialize, Serialize};

use crate::multimodal::{
    DEEPSEEK_IMAGE_TOKEN, MultimodalConfig, QWEN_IMAGE_PAD_TOKEN, QWEN_VIDEO_PAD_TOKEN,
    QWEN_VISION_END_TOKEN, QWEN_VISION_START_TOKEN,
};

use crate::qwen4_tools::{
    render_qwen4_assistant_tool_calls, render_qwen4_tools_segments, reorder_qwen4_tool_results,
};
use crate::tools::{
    DEEPSEEK_TOOL_RESULT_END, DEEPSEEK_TOOL_RESULT_START, ResolvedToolChoice, ToolChoice,
    ToolDefinition, push_deepseek_assistant_text, push_deepseek_tool_calls_segments,
    push_deepseek_tools_prompt_segments, render_chatml_tool_calls, render_chatml_tools_prompt,
    validate_tools_and_choice,
};
use crate::{
    ASSISTANT_TOKEN, BOS_TOKEN, EOS_TOKEN, HY_ARGKEY_BEGIN_TOKEN, HY_ARGKEY_END_TOKEN,
    HY_ARGVALUE_BEGIN_TOKEN, HY_ARGVALUE_END_TOKEN, HY_END_TOKEN, HY_MIDDLE_TOKEN,
    HY_REASONING_MODE_TOKEN, HY_START_TOKEN, HY_THINK_BEGIN_TOKEN, HY_THINK_END_TOKEN,
    HY_TOOLCALL_BEGIN_TOKEN, HY_TOOLCALL_END_TOKEN, HY_TOOLCALLS_BEGIN_TOKEN,
    HY_TOOLCALLS_END_TOKEN, HY_TOOLRESPONSE_BEGIN_TOKEN, HY_TOOLRESPONSE_END_TOKEN,
    LATEST_REMINDER_TOKEN, Result, SYSTEM_TOKEN, THINK_END_TOKEN, THINK_START_TOKEN,
    TokenizerError, USER_TOKEN,
};

/// Prompt template dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatTemplateFormat {
    #[default]
    DeepSeekV41,
    ChatMl,
    Qwen4,
    HyV4Flash,
}

/// Segment inside a token-space prompt (`allow_special=true` for protocol control scaffolding,
/// `allow_special=false` for user/assistant/tool text so literal `<think>` or `<|im_end|>`
/// never becomes a special token, plus explicit multimodal image/video segments).
#[derive(Debug, Clone, PartialEq)]
pub enum EncodeSegmentKind {
    Text {
        text: String,
        allow_special: bool,
    },
    Image {
        url: String,
    },
    Video {
        frame_urls: Vec<String>,
        fps: Option<f64>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub kind: EncodeSegmentKind,
}

impl EncodeSegment {
    pub fn special(text: impl Into<String>) -> Self {
        let s = text.into();
        Self {
            kind: EncodeSegmentKind::Text {
                text: s.clone(),
                allow_special: true,
            },
            text: s,
            allow_special: true,
        }
    }

    pub fn data(text: impl Into<String>) -> Self {
        let s = text.into();
        Self {
            kind: EncodeSegmentKind::Text {
                text: s.clone(),
                allow_special: false,
            },
            text: s,
            allow_special: false,
        }
    }

    pub fn media_image(url: impl Into<String>, placeholder: &str) -> Self {
        Self {
            text: placeholder.to_owned(),
            allow_special: true,
            kind: EncodeSegmentKind::Image { url: url.into() },
        }
    }

    pub fn media_video(frame_urls: Vec<String>, fps: Option<f64>, placeholder: &str) -> Self {
        Self {
            text: placeholder.to_owned(),
            allow_special: true,
            kind: EncodeSegmentKind::Video { frame_urls, fps },
        }
    }
}

/// Extracted OpenAI message content piece (text, image URL, or video frame URLs).
#[derive(Debug, Clone, PartialEq)]
pub enum ContentPiece {
    Text(String),
    Image {
        url: String,
    },
    Video {
        frame_urls: Vec<String>,
        fps: Option<f64>,
    },
}

/// OpenAI `image_url` value (`{"url": "...", "detail": "..."}` or shorthand string).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MediaUrlField {
    Url(String),
    Object {
        url: String,
        #[serde(default)]
        detail: Option<String>,
    },
}

impl MediaUrlField {
    pub fn url(&self) -> &str {
        match self {
            Self::Url(s) => s.as_str(),
            Self::Object { url, .. } => url.as_str(),
        }
    }
}

/// OpenAI / Qwen-VL `video_url` / `video` value (single URL, frame URL list, or `{url|urls, fps}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum VideoUrlField {
    Single(String),
    Frames(Vec<String>),
    Object {
        #[serde(default)]
        url: Option<String>,
        #[serde(default)]
        urls: Option<Vec<String>>,
        #[serde(default)]
        fps: Option<f64>,
    },
}

impl VideoUrlField {
    pub fn into_frames_and_fps(self) -> Result<(Vec<String>, Option<f64>)> {
        match self {
            Self::Single(url) => Ok((vec![url], None)),
            Self::Frames(urls) => {
                if urls.is_empty() {
                    return Err(TokenizerError::Invalid(
                        "video frame URL list must not be empty".to_owned(),
                    ));
                }
                Ok((urls, None))
            }
            Self::Object { url, urls, fps } => {
                if let Some(list) = urls {
                    if list.is_empty() {
                        return Err(TokenizerError::Invalid(
                            "video_url `urls` list must not be empty".to_owned(),
                        ));
                    }
                    Ok((list, fps))
                } else if let Some(single) = url {
                    Ok((vec![single], fps))
                } else {
                    Err(TokenizerError::Invalid(
                        "video content part is missing `url` or `urls`".to_owned(),
                    ))
                }
            }
        }
    }
}

/// Thinking mode (`chat` renders a closed `</think>` on DeepSeek-V4.1, `thinking` opens `<think>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingMode {
    Chat,
    Thinking,
}

/// Content part inside an OpenAI array-valued `content` field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<MediaUrlField>,
    #[serde(default)]
    pub image: Option<MediaUrlField>,
    #[serde(default)]
    pub video_url: Option<VideoUrlField>,
    #[serde(default)]
    pub video: Option<VideoUrlField>,
    #[serde(default)]
    pub fps: Option<f64>,
}

/// OpenAI message `content` (`string` or `[{type: "text"|"image_url"|"video_url", ...}]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
    UnsupportedValue(serde_json::Value),
}

impl MessageContent {
    pub fn resolve_text(&self) -> Result<String> {
        let pieces = self.resolve_pieces(None)?;
        let mut joined = String::new();
        for piece in pieces {
            if let ContentPiece::Text(t) = piece {
                joined.push_str(&t);
            }
        }
        Ok(joined)
    }

    pub fn resolve_pieces(&self, mm_cfg: Option<&MultimodalConfig>) -> Result<Vec<ContentPiece>> {
        match self {
            Self::Text(text) => Ok(if text.is_empty() {
                Vec::new()
            } else {
                vec![ContentPiece::Text(text.clone())]
            }),
            Self::Parts(parts) => {
                let mut pieces = Vec::with_capacity(parts.len());
                for part in parts {
                    match part.kind.as_str() {
                        "text" => {
                            let Some(text) = &part.text else {
                                return Err(TokenizerError::Invalid(
                                    "content part of type `text` is missing `text` field"
                                        .to_owned(),
                                ));
                            };
                            if !text.is_empty() {
                                pieces.push(ContentPiece::Text(text.clone()));
                            }
                        }
                        "image_url" | "image" | "input_image" => {
                            let Some(cfg) = mm_cfg.filter(|c| c.supports_images()) else {
                                return Err(TokenizerError::Unsupported(format!(
                                    "multimodal content part type `{}` is not supported",
                                    part.kind
                                )));
                            };
                            let _ = cfg;
                            let field = part
                                .image_url
                                .as_ref()
                                .or(part.image.as_ref())
                                .ok_or_else(|| {
                                    TokenizerError::Invalid(format!(
                                        "content part of type `{}` is missing `image_url` field",
                                        part.kind
                                    ))
                                })?;
                            pieces.push(ContentPiece::Image {
                                url: field.url().to_owned(),
                            });
                        }
                        "video_url" | "video" => {
                            let Some(cfg) = mm_cfg.filter(|c| c.supports_videos()) else {
                                return Err(TokenizerError::Unsupported(format!(
                                    "multimodal content part type `{}` is not supported",
                                    part.kind
                                )));
                            };
                            let _ = cfg;
                            let field = part
                                .video_url
                                .clone()
                                .or_else(|| part.video.clone())
                                .ok_or_else(|| {
                                    TokenizerError::Invalid(format!(
                                        "content part of type `{}` is missing `video_url` field",
                                        part.kind
                                    ))
                                })?;
                            let (frame_urls, field_fps) = field.into_frames_and_fps()?;
                            pieces.push(ContentPiece::Video {
                                frame_urls,
                                fps: part.fps.or(field_fps),
                            });
                        }
                        other => {
                            return Err(TokenizerError::Unsupported(format!(
                                "multimodal content part type `{other}` is not supported"
                            )));
                        }
                    }
                }
                Ok(pieces)
            }
            Self::UnsupportedValue(_) => Err(TokenizerError::Invalid(
                "message `content` must be a string or an array of content parts".to_owned(),
            )),
        }
    }
}

/// One OpenAI chat message (text-only subset).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function_call: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_blocks: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<serde_json::Value>,
    #[serde(default)]
    pub wo_eos: bool,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            ..Self::default()
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            ..Self::default()
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_owned(),
            content: Some(MessageContent::Text(content.into())),
            ..Self::default()
        }
    }

    fn resolved_content(&self) -> Result<String> {
        match &self.content {
            None => Ok(String::new()),
            Some(content) => content.resolve_text(),
        }
    }

    fn resolved_pieces(&self, mm_cfg: Option<&MultimodalConfig>) -> Result<Vec<ContentPiece>> {
        if let Some(blocks) = &self.content_blocks {
            let Some(cfg) = mm_cfg.filter(|c| c.supports_images()) else {
                return Err(TokenizerError::Unsupported(
                    "multimodal content blocks are not supported".to_owned(),
                ));
            };
            let Some(arr) = blocks.as_array() else {
                return Err(TokenizerError::Invalid(
                    "`content_blocks` must be a JSON array".to_owned(),
                ));
            };
            let mut out = Vec::with_capacity(arr.len());
            for (idx, block) in arr.iter().enumerate() {
                let btype = block
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                if idx > 0 {
                    out.push(ContentPiece::Text("\n\n".to_owned()));
                }
                match btype {
                    "text" => {
                        let txt = block
                            .get("text")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("");
                        if !txt.is_empty() {
                            out.push(ContentPiece::Text(txt.to_owned()));
                        }
                    }
                    "image" | "image_url" => {
                        let url = block
                            .get("image_url")
                            .and_then(|v| {
                                v.as_str()
                                    .or_else(|| v.get("url").and_then(serde_json::Value::as_str))
                            })
                            .or_else(|| {
                                block.get("image").and_then(|v| {
                                    v.as_str().or_else(|| {
                                        v.get("url").and_then(serde_json::Value::as_str)
                                    })
                                })
                            })
                            .or_else(|| block.get("url").and_then(serde_json::Value::as_str))
                            .ok_or_else(|| {
                                TokenizerError::Invalid(format!(
                                    "content_blocks entry of type `{btype}` is missing image URL"
                                ))
                            })?;
                        out.push(ContentPiece::Image {
                            url: url.to_owned(),
                        });
                    }
                    "video" | "video_url" => {
                        if !cfg.supports_videos() {
                            return Err(TokenizerError::Unsupported(format!(
                                "multimodal content_blocks type `{btype}` is not supported"
                            )));
                        }
                        let raw_val = block
                            .get("video_url")
                            .or_else(|| block.get("video"))
                            .ok_or_else(|| {
                                TokenizerError::Invalid(format!(
                                    "content_blocks entry of type `{btype}` is missing video URL"
                                ))
                            })?;
                        let field: VideoUrlField = serde_json::from_value(raw_val.clone())
                            .map_err(|err| {
                                TokenizerError::Invalid(format!(
                                    "invalid video_url in content_blocks: {err}"
                                ))
                            })?;
                        let (frame_urls, fps) = field.into_frames_and_fps()?;
                        out.push(ContentPiece::Video { frame_urls, fps });
                    }
                    other => {
                        return Err(TokenizerError::Unsupported(format!(
                            "multimodal content_blocks type `{other}` is not supported"
                        )));
                    }
                }
            }
            return Ok(out);
        }
        match &self.content {
            None => Ok(Vec::new()),
            Some(content) => content.resolve_pieces(mm_cfg),
        }
    }

    fn resolved_reasoning(&self) -> Result<Option<String>> {
        if let Some(rc) = &self.reasoning_content {
            return Ok(Some(rc.clone()));
        }
        if let Some(th) = &self.thinking {
            return Ok(Some(th.clone()));
        }
        if let Some(r) = &self.reasoning {
            return Ok(Some(r.resolve_text()?));
        }
        Ok(None)
    }

    fn validate_supported(&self) -> Result<()> {
        self.validate_supported_with_mm(None)
    }

    fn validate_supported_with_mm(&self, mm_cfg: Option<&MultimodalConfig>) -> Result<()> {
        if self.tools.is_some() {
            return Err(TokenizerError::Unsupported(
                "per-message `tools` is not supported; pass top-level `tools` instead".to_owned(),
            ));
        }
        if self.function_call.is_some() {
            return Err(TokenizerError::Unsupported(
                "legacy `function_call` is not supported; use `tool_calls` instead".to_owned(),
            ));
        }
        if self.tool_calls.is_some() && self.role != "assistant" {
            return Err(TokenizerError::Invalid(
                "`tool_calls` is only valid on `assistant` messages".to_owned(),
            ));
        }
        if self.tool_call_id.is_some() && self.role != "tool" {
            return Err(TokenizerError::Invalid(
                "`tool_call_id` is only valid on `tool` messages".to_owned(),
            ));
        }
        if self.response_format.is_some() {
            return Err(TokenizerError::Unsupported(
                "response_format is not supported by xengine online serving (P0)".to_owned(),
            ));
        }
        if self.task.is_some() {
            return Err(TokenizerError::Unsupported(
                "internal task messages are not supported".to_owned(),
            ));
        }
        if self.audio.is_some() {
            return Err(TokenizerError::Unsupported(
                "multimodal audio inputs are not supported".to_owned(),
            ));
        }
        if self.content_blocks.is_some() && !mm_cfg.is_some_and(MultimodalConfig::supports_images) {
            return Err(TokenizerError::Unsupported(
                "multimodal content blocks are not supported".to_owned(),
            ));
        }
        let _ = self.resolved_pieces(mm_cfg)?;
        let _ = self.resolved_reasoning()?;
        Ok(())
    }
}

/// Rendering options mirroring `encode_messages(...)` parameters plus dialect selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatTemplateOptions {
    #[serde(default)]
    pub format: ChatTemplateFormat,
    pub thinking_mode: ThinkingMode,
    /// `"low" | "high" | "max"` or a numeric string in `1..=100`.
    pub reasoning_effort: Option<String>,
    pub drop_thinking: bool,
    /// Optional explicit Qwen4 `preserve_thinking` toggle (`true` by default on Qwen4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preserve_thinking: Option<bool>,
    /// Optional explicit `enable_thinking` toggle for conflict checking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    pub add_bos: bool,
    /// Optional OpenAI function tool definitions for the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    /// Optional OpenAI `tool_choice` directive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Place the DeepSeek required-call instruction in a final system segment.
    #[serde(default)]
    pub deepseek_tool_suffix: bool,
    /// OpenAI `parallel_tool_calls`. `false` asks for a single tool call.
    #[serde(default = "default_parallel_tool_calls")]
    pub parallel_tool_calls: bool,
}

fn default_parallel_tool_calls() -> bool {
    true
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            format: ChatTemplateFormat::DeepSeekV41,
            thinking_mode: ThinkingMode::Chat,
            reasoning_effort: None,
            drop_thinking: true,
            preserve_thinking: None,
            enable_thinking: None,
            add_bos: true,
            tools: None,
            tool_choice: None,
            deepseek_tool_suffix: false,
            parallel_tool_calls: true,
        }
    }
}

impl ChatTemplateOptions {
    pub fn chat() -> Self {
        Self::default()
    }

    pub fn for_format(format: ChatTemplateFormat) -> Self {
        let thinking_mode = if matches!(
            format,
            ChatTemplateFormat::Qwen4 | ChatTemplateFormat::HyV4Flash
        ) {
            ThinkingMode::Thinking
        } else {
            ThinkingMode::Chat
        };
        Self {
            format,
            thinking_mode,
            ..Self::default()
        }
    }

    pub fn thinking(effort: Option<&str>) -> Self {
        Self {
            thinking_mode: ThinkingMode::Thinking,
            reasoning_effort: effort.map(str::to_owned),
            ..Self::default()
        }
    }
}

fn reasoning_budget(effort: Option<&str>) -> Result<u32> {
    let Some(raw) = effort else {
        return Ok(75); // DEFAULT_REASONING_EFFORT = "high"
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "minimal" | "low" => Ok(50),
        "none" | "off" | "medium" | "high" | "xhigh" => Ok(75),
        "max" => Ok(100),
        other => {
            let budget: u32 = other.parse().map_err(|_| {
                TokenizerError::Invalid(format!(
                    "invalid reasoning_effort `{raw}`: expected none/minimal/low/medium/high/xhigh/max or an integer in 1..=100"
                ))
            })?;
            if (1..=100).contains(&budget) {
                Ok(budget)
            } else {
                Err(TokenizerError::Invalid(format!(
                    "reasoning_effort {budget} is outside 1..=100"
                )))
            }
        }
    }
}

fn render_reasoning_effort(
    index: usize,
    mode: ThinkingMode,
    effort: Option<&str>,
) -> Result<String> {
    if index != 0 {
        return Ok(String::new());
    }
    let budget = reasoning_budget(effort)?;
    if mode != ThinkingMode::Thinking {
        return Ok(String::new());
    }
    Ok(format!(
        "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
    ))
}

#[derive(Debug, Clone)]
enum DeepSeekUserBlock {
    Piece(ContentPiece),
    ToolResult {
        tool_use_id: String,
        pieces: Vec<ContentPiece>,
    },
}

#[derive(Debug, Clone)]
enum DeepSeekTurn {
    System {
        pieces: Vec<ContentPiece>,
    },
    User {
        blocks: Vec<DeepSeekUserBlock>,
    },
    LatestReminder {
        pieces: Vec<ContentPiece>,
    },
    Assistant {
        pieces: Vec<ContentPiece>,
        reasoning: Option<String>,
        tool_calls: Option<serde_json::Value>,
        wo_eos: bool,
    },
}

impl DeepSeekTurn {
    fn is_assistant_or_reminder(&self) -> bool {
        matches!(self, Self::Assistant { .. } | Self::LatestReminder { .. })
    }
}

fn reject_deepseek_image_placeholder_in_text(text: &str, field_desc: &str) -> Result<()> {
    if text.contains(DEEPSEEK_IMAGE_TOKEN) {
        return Err(TokenizerError::Invalid(format!(
            "{field_desc} contains image special token `{DEEPSEEK_IMAGE_TOKEN}`; images must be separate image content blocks"
        )));
    }
    Ok(())
}

fn parse_deepseek_block_item(
    block: &serde_json::Value,
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Option<ContentPiece>> {
    let btype = block
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    match btype {
        "text" => {
            let txt = block
                .get("text")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            reject_deepseek_image_placeholder_in_text(txt, "text content block")?;
            if txt.is_empty() {
                Ok(None)
            } else {
                Ok(Some(ContentPiece::Text(txt.to_owned())))
            }
        }
        "image" | "image_url" => {
            if !mm_cfg.is_some_and(MultimodalConfig::supports_images) {
                return Err(TokenizerError::Unsupported(format!(
                    "multimodal content_blocks type `{btype}` is not supported"
                )));
            }
            let url = block
                .get("image_url")
                .and_then(|v| {
                    v.as_str()
                        .or_else(|| v.get("url").and_then(serde_json::Value::as_str))
                })
                .or_else(|| {
                    block.get("image").and_then(|v| {
                        v.as_str()
                            .or_else(|| v.get("url").and_then(serde_json::Value::as_str))
                    })
                })
                .or_else(|| block.get("url").and_then(serde_json::Value::as_str))
                .ok_or_else(|| {
                    TokenizerError::Invalid(format!(
                        "content_blocks entry of type `{btype}` is missing image URL"
                    ))
                })?;
            Ok(Some(ContentPiece::Image {
                url: url.to_owned(),
            }))
        }
        "video" | "video_url" => Err(TokenizerError::Unsupported(format!(
            "multimodal content_blocks type `{btype}` is not supported for DeepSeek-V4.1"
        ))),
        other => Err(TokenizerError::Unsupported(format!(
            "multimodal content_blocks type `{other}` is not supported"
        ))),
    }
}

fn extract_deepseek_non_user_pieces(
    message: &ChatMessage,
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Vec<ContentPiece>> {
    if let Some(blocks) = &message.content_blocks {
        let Some(arr) = blocks.as_array() else {
            return Err(TokenizerError::Invalid(
                "`content_blocks` must be a JSON array".to_owned(),
            ));
        };
        let mut out = Vec::with_capacity(arr.len());
        for block in arr {
            if let Some(piece) = parse_deepseek_block_item(block, mm_cfg)? {
                out.push(piece);
            }
        }
        return Ok(out);
    }
    match &message.content {
        None => Ok(Vec::new()),
        Some(MessageContent::Text(txt)) => {
            reject_deepseek_image_placeholder_in_text(txt, "message content")?;
            if txt.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![ContentPiece::Text(txt.clone())])
            }
        }
        Some(content) => {
            let pieces = content.resolve_pieces(mm_cfg)?;
            let has_image = pieces
                .iter()
                .any(|p| matches!(p, ContentPiece::Image { .. }));
            for piece in &pieces {
                match piece {
                    ContentPiece::Text(t) => {
                        reject_deepseek_image_placeholder_in_text(t, "text content block")?;
                    }
                    ContentPiece::Video { .. } => {
                        return Err(TokenizerError::Unsupported(
                            "multimodal content part type `video_url` is not supported for DeepSeek-V4.1"
                                .to_owned(),
                        ));
                    }
                    ContentPiece::Image { .. } => {}
                }
            }
            if !has_image && pieces.len() > 1 {
                let mut joined = String::new();
                for p in pieces {
                    if let ContentPiece::Text(t) = p {
                        joined.push_str(&t);
                    }
                }
                return Ok(if joined.is_empty() {
                    Vec::new()
                } else {
                    vec![ContentPiece::Text(joined)]
                });
            }
            Ok(pieces)
        }
    }
}

fn extract_deepseek_user_blocks(
    message: &ChatMessage,
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Vec<DeepSeekUserBlock>> {
    if let Some(blocks) = &message.content_blocks {
        let Some(arr) = blocks.as_array() else {
            return Err(TokenizerError::Invalid(
                "`content_blocks` must be a JSON array".to_owned(),
            ));
        };
        let mut out = Vec::with_capacity(arr.len());
        for block in arr {
            let btype = block
                .get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if btype == "tool_result" {
                let tool_use_id = block
                    .get("tool_use_id")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let mut tr_pieces = Vec::new();
                match block.get("content") {
                    None | Some(serde_json::Value::Null) => {}
                    Some(serde_json::Value::String(s)) => {
                        reject_deepseek_image_placeholder_in_text(s, "tool_result content")?;
                        if !s.is_empty() {
                            tr_pieces.push(ContentPiece::Text(s.clone()));
                        }
                    }
                    Some(serde_json::Value::Array(sub_arr)) => {
                        for sub in sub_arr {
                            if let Some(p) = parse_deepseek_block_item(sub, mm_cfg)? {
                                tr_pieces.push(p);
                            }
                        }
                    }
                    Some(_) => {
                        return Err(TokenizerError::Invalid(
                            "`tool_result.content` must be a string or content block array"
                                .to_owned(),
                        ));
                    }
                }
                out.push(DeepSeekUserBlock::ToolResult {
                    tool_use_id,
                    pieces: tr_pieces,
                });
            } else if let Some(piece) = parse_deepseek_block_item(block, mm_cfg)? {
                out.push(DeepSeekUserBlock::Piece(piece));
            }
        }
        return Ok(out);
    }
    let pieces = extract_deepseek_non_user_pieces(message, mm_cfg)?;
    Ok(pieces.into_iter().map(DeepSeekUserBlock::Piece).collect())
}

fn preprocess_deepseek_turns(
    messages: &[ChatMessage],
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Vec<DeepSeekTurn>> {
    let mut turns: Vec<DeepSeekTurn> = Vec::with_capacity(messages.len());
    for message in messages {
        if message.tools.is_some() {
            return Err(TokenizerError::Unsupported(
                "per-message `tools` is not supported; pass top-level `tools` instead".to_owned(),
            ));
        }
        if message.function_call.is_some() {
            return Err(TokenizerError::Unsupported(
                "legacy `function_call` is not supported; use `tool_calls` instead".to_owned(),
            ));
        }
        if message.tool_calls.is_some() && message.role != "assistant" {
            return Err(TokenizerError::Invalid(
                "`tool_calls` is only valid on `assistant` messages".to_owned(),
            ));
        }
        if message.tool_call_id.is_some() && message.role != "tool" {
            return Err(TokenizerError::Invalid(
                "`tool_call_id` is only valid on `tool` messages".to_owned(),
            ));
        }
        if message.response_format.is_some() {
            return Err(TokenizerError::Unsupported(
                "response_format is not supported by xengine online serving (P0)".to_owned(),
            ));
        }
        if message.task.is_some() {
            return Err(TokenizerError::Unsupported(
                "internal task messages are not supported".to_owned(),
            ));
        }
        if message.audio.is_some() {
            return Err(TokenizerError::Unsupported(
                "multimodal audio inputs are not supported".to_owned(),
            ));
        }
        let reasoning = message.resolved_reasoning()?;
        if let Some(ref rc) = reasoning {
            reject_deepseek_image_placeholder_in_text(rc, "reasoning_content")?;
        }
        match message.role.as_str() {
            "system" => {
                let pieces = extract_deepseek_non_user_pieces(message, mm_cfg)?;
                turns.push(DeepSeekTurn::System { pieces });
            }
            "user" => {
                let user_blocks = extract_deepseek_user_blocks(message, mm_cfg)?;
                if let Some(DeepSeekTurn::User { blocks }) = turns.last_mut() {
                    blocks.extend(user_blocks);
                } else {
                    turns.push(DeepSeekTurn::User {
                        blocks: user_blocks,
                    });
                }
            }
            "tool" => {
                let tr_pieces = extract_deepseek_non_user_pieces(message, mm_cfg)?;
                let tr_block = DeepSeekUserBlock::ToolResult {
                    tool_use_id: message.tool_call_id.clone().unwrap_or_default(),
                    pieces: tr_pieces,
                };
                if let Some(DeepSeekTurn::User { blocks }) = turns.last_mut() {
                    blocks.push(tr_block);
                } else {
                    turns.push(DeepSeekTurn::User {
                        blocks: vec![tr_block],
                    });
                }
            }
            "latest_reminder" => {
                let pieces = extract_deepseek_non_user_pieces(message, mm_cfg)?;
                turns.push(DeepSeekTurn::LatestReminder { pieces });
            }
            "assistant" => {
                let pieces = extract_deepseek_non_user_pieces(message, mm_cfg)?;
                turns.push(DeepSeekTurn::Assistant {
                    pieces,
                    reasoning,
                    tool_calls: message.tool_calls.clone(),
                    wo_eos: message.wo_eos,
                });
            }
            other => {
                return Err(TokenizerError::Invalid(format!("unknown role `{other}`")));
            }
        }
    }

    // Reorder `tool_result` blocks within merged user turns to match the preceding assistant's `tool_calls` ID order.
    let mut last_call_order: Vec<String> = Vec::new();
    for turn in &mut turns {
        match turn {
            DeepSeekTurn::Assistant {
                tool_calls: Some(raw_calls),
                ..
            } => {
                last_call_order.clear();
                if let Some(arr) = raw_calls.as_array() {
                    for tc in arr {
                        let tc_id = tc
                            .get("id")
                            .and_then(serde_json::Value::as_str)
                            .or_else(|| {
                                tc.get("function")
                                    .and_then(|f| f.get("id"))
                                    .and_then(serde_json::Value::as_str)
                            })
                            .unwrap_or("");
                        if !tc_id.is_empty() {
                            last_call_order.push(tc_id.to_owned());
                        }
                    }
                }
            }
            DeepSeekTurn::User { blocks } if !last_call_order.is_empty() => {
                let tool_count = blocks
                    .iter()
                    .filter(|b| matches!(b, DeepSeekUserBlock::ToolResult { .. }))
                    .count();
                if tool_count > 1 {
                    let mut tool_blocks: Vec<(usize, DeepSeekUserBlock)> = blocks
                        .iter()
                        .filter_map(|b| match b {
                            DeepSeekUserBlock::ToolResult { tool_use_id, .. } => {
                                let ord = last_call_order
                                    .iter()
                                    .position(|id| id == tool_use_id)
                                    .unwrap_or(0);
                                Some((ord, b.clone()))
                            }
                            DeepSeekUserBlock::Piece(_) => None,
                        })
                        .collect();
                    tool_blocks.sort_by_key(|(ord, _)| *ord);
                    let mut sorted_iter = tool_blocks.into_iter().map(|(_, b)| b);
                    for slot in blocks.iter_mut() {
                        if matches!(slot, DeepSeekUserBlock::ToolResult { .. })
                            && let Some(next_tr) = sorted_iter.next()
                        {
                            *slot = next_tr;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Ok(turns)
}

fn find_last_deepseek_user_turn(turns: &[DeepSeekTurn]) -> Option<usize> {
    turns
        .iter()
        .enumerate()
        .rev()
        .find(|(idx, turn)| match turn {
            DeepSeekTurn::System { .. } => *idx > 0,
            DeepSeekTurn::User { blocks } => {
                blocks.is_empty()
                    || blocks
                        .iter()
                        .any(|b| matches!(b, DeepSeekUserBlock::Piece(_)))
            }
            _ => false,
        })
        .map(|(idx, _)| idx)
}

fn render_chatml(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
    tools_prompt: &str,
) -> Result<String> {
    if let Some(effort) = options.reasoning_effort.as_deref() {
        let _ = reasoning_budget(Some(effort))?;
    }
    let mut prompt = String::new();
    let has_leading_system = messages.first().is_some_and(|m| m.role == "system");
    if !tools_prompt.is_empty() && !has_leading_system {
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(tools_prompt);
        prompt.push_str("<|im_end|>\n");
    }

    let mut index = 0usize;
    while index < messages.len() {
        let message = &messages[index];
        let content = message.resolved_content()?;
        match message.role.as_str() {
            "system" => {
                prompt.push_str("<|im_start|>system\n");
                prompt.push_str(&content);
                if index == 0 && !tools_prompt.is_empty() {
                    if !content.is_empty() {
                        prompt.push_str("\n\n");
                    }
                    prompt.push_str(tools_prompt);
                }
                prompt.push_str("<|im_end|>\n");
                index += 1;
            }
            "user" => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(&content);
                prompt.push_str("<|im_end|>\n");
                index += 1;
            }
            "assistant" => {
                prompt.push_str("<|im_start|>assistant\n");
                if let Some(reasoning) = message.reasoning_content.as_deref()
                    && !reasoning.is_empty()
                {
                    prompt.push_str("<think>\n");
                    prompt.push_str(reasoning);
                    prompt.push_str("\n</think>\n\n");
                }
                prompt.push_str(&content);
                if let Some(raw_calls) = &message.tool_calls {
                    let rendered_calls = render_chatml_tool_calls(raw_calls)?;
                    if !rendered_calls.is_empty() {
                        if !content.is_empty() {
                            prompt.push('\n');
                        }
                        prompt.push_str(&rendered_calls);
                    }
                }
                let is_last = index + 1 == messages.len();
                if !(is_last && message.wo_eos) {
                    prompt.push_str("<|im_end|>\n");
                }
                index += 1;
            }
            "tool" => {
                prompt.push_str("<|im_start|>user\n");
                let mut first = true;
                while index < messages.len() && messages[index].role == "tool" {
                    let tool_content = messages[index].resolved_content()?;
                    if !first {
                        prompt.push('\n');
                    }
                    first = false;
                    prompt.push_str("<tool_response>\n");
                    prompt.push_str(&tool_content);
                    prompt.push_str("\n</tool_response>");
                    index += 1;
                }
                prompt.push_str("<|im_end|>\n");
            }
            other => {
                return Err(TokenizerError::Invalid(format!("unknown role `{other}`")));
            }
        }
    }
    let needs_generation_prompt = messages
        .last()
        .is_some_and(|last| !(last.role == "assistant" && last.wo_eos));
    if needs_generation_prompt {
        prompt.push_str("<|im_start|>assistant\n");
        if options.thinking_mode == ThinkingMode::Thinking {
            prompt.push_str("<think>\n");
        }
    }
    Ok(prompt)
}

fn note_single_tool(prompt: &mut String, parallel: bool) {
    if !parallel && !prompt.is_empty() {
        prompt.push_str("\nInvoke at most one tool.");
    }
}

fn strip_leading_think(text: &mut String) {
    let Some(rest) = text.strip_prefix(THINK_START_TOKEN) else {
        return;
    };
    let rest = rest.strip_prefix('\n').unwrap_or(rest);
    *text = rest.to_owned();
}

/// Normalize Qwen4 `enable_thinking` + `reasoning_effort` into `"xhigh" | "high" | "low" | "off"`,
/// strictly rejecting contradictory settings (`enable_thinking=false` with active effort, or
/// `enable_thinking=true` with `"off"`/`"none"`).
pub fn normalize_qwen4_thinking(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    fallback_mode: ThinkingMode,
) -> Result<&'static str> {
    let parsed_effort = match reasoning_effort {
        None => None,
        Some(raw) => {
            let trimmed = raw.trim();
            let lower = trimmed.to_ascii_lowercase();
            let mapped = match lower.as_str() {
                "xhigh" | "max" | "ultra" => "xhigh",
                "high" | "medium" => "high",
                "low" | "minimal" => "low",
                "off" | "none" => "off",
                _ => {
                    if let Ok(num) = trimmed.parse::<f64>()
                        && num.is_finite()
                        && (0.0..=0.99).contains(&num)
                    {
                        if num == 0.0 {
                            "off"
                        } else if num < (1.0 / 3.0) {
                            "low"
                        } else if num < (2.0 / 3.0) {
                            "high"
                        } else {
                            "xhigh"
                        }
                    } else {
                        return Err(TokenizerError::Invalid(format!(
                            "invalid Qwen4 reasoning_effort `{raw}`: expected xhigh/high/low/off (or max/ultra/medium/minimal/none or float in [0, 0.99])"
                        )));
                    }
                }
            };
            Some(mapped)
        }
    };

    match (enable_thinking, parsed_effort) {
        (Some(false), Some(eff)) if eff != "off" => Err(TokenizerError::Invalid(format!(
            "conflicting thinking settings for Qwen4: enable_thinking=false with reasoning_effort={eff:?}"
        ))),
        (Some(true), Some("off")) => Err(TokenizerError::Invalid(
            "conflicting thinking settings for Qwen4: enable_thinking=true with reasoning_effort='off'"
                .to_owned(),
        )),
        (Some(false), _) => Ok("off"),
        (Some(true), Some(eff)) => Ok(eff),
        (Some(true), None) => Ok("high"),
        (None, Some(eff)) => Ok(eff),
        (None, None) => {
            if fallback_mode == ThinkingMode::Chat {
                Ok("off")
            } else {
                Ok("high")
            }
        }
    }
}

/// Build token-space `EncodeSegment`s for `ChatTemplateFormat::Qwen4`, matching `encoding_qwen4.py`.
pub fn render_qwen4_segments(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
) -> Result<Vec<EncodeSegment>> {
    render_qwen4_segments_with_mm(messages, options, None)
}

fn push_qwen4_pieces(segs: &mut Vec<EncodeSegment>, pieces: Vec<ContentPiece>, trim: bool) {
    let total = pieces.len();
    for (idx, piece) in pieces.into_iter().enumerate() {
        match piece {
            ContentPiece::Text(t) => {
                let s = if trim && total == 1 {
                    t.trim().to_owned()
                } else if trim && idx == 0 {
                    t.trim_start().to_owned()
                } else if trim && idx + 1 == total {
                    t.trim_end().to_owned()
                } else {
                    t
                };
                if !s.is_empty() {
                    segs.push(EncodeSegment::data(s));
                }
            }
            ContentPiece::Image { url } => {
                let placeholder = format!(
                    "{QWEN_VISION_START_TOKEN}{QWEN_IMAGE_PAD_TOKEN}{QWEN_VISION_END_TOKEN}"
                );
                segs.push(EncodeSegment::media_image(url, &placeholder));
            }
            ContentPiece::Video { frame_urls, fps } => {
                let placeholder = format!(
                    "{QWEN_VISION_START_TOKEN}{QWEN_VIDEO_PAD_TOKEN}{QWEN_VISION_END_TOKEN}"
                );
                segs.push(EncodeSegment::media_video(frame_urls, fps, &placeholder));
            }
        }
    }
}

/// Build token-space `EncodeSegment`s for `ChatTemplateFormat::Qwen4` with optional multimodal support.
pub fn render_qwen4_segments_with_mm(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Vec<EncodeSegment>> {
    if messages.is_empty() {
        return Err(TokenizerError::Invalid(
            "messages must contain at least one entry".to_owned(),
        ));
    }
    for message in messages {
        message.validate_supported_with_mm(mm_cfg)?;
    }
    let resolved_choice =
        validate_tools_and_choice(options.tools.as_deref(), options.tool_choice.as_ref())?;
    let tools_slice = options.tools.as_deref().unwrap_or(&[]);
    let effort = normalize_qwen4_thinking(
        options.enable_thinking,
        options.reasoning_effort.as_deref(),
        options.thinking_mode,
    )?;
    let preserve_thinking = options.preserve_thinking.unwrap_or(true);

    // Normalize `"developer"` -> `"system"` and reorder consecutive tool responses.
    let mut normalized: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    for msg in messages {
        let mut copy = msg.clone();
        if copy.role == "developer" {
            copy.role = "system".to_owned();
        }
        normalized.push(copy);
    }
    let effective = reorder_qwen4_tool_results(&normalized);
    let last_user_idx = effective
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| m.role == "user")
        .map(|(i, _)| i);

    let mut segs: Vec<EncodeSegment> = Vec::with_capacity(effective.len() * 6 + 8);

    // Turn 0: Synthetic system frame with reasoning effort + optional active `# Tools`.
    segs.push(EncodeSegment::special("<|im_start|>system\n"));
    segs.push(EncodeSegment::data(format!(
        "Reasoning effort is set to {effort}."
    )));
    let tool_segs = render_qwen4_tools_segments(tools_slice, &resolved_choice);
    segs.extend(tool_segs);
    segs.push(EncodeSegment::special("<|im_end|>\n"));

    for (idx, msg) in effective.iter().enumerate() {
        let pieces = msg.resolved_pieces(mm_cfg)?;
        match msg.role.as_str() {
            "system" => {
                segs.push(EncodeSegment::special("<|im_start|>system\n"));
                push_qwen4_pieces(&mut segs, pieces, false);
                segs.push(EncodeSegment::special("<|im_end|>\n"));
            }
            "user" => {
                segs.push(EncodeSegment::special("<|im_start|>user\n"));
                push_qwen4_pieces(&mut segs, pieces, false);
                segs.push(EncodeSegment::special("<|im_end|>\n"));
            }
            "assistant" => {
                segs.push(EncodeSegment::special("<|im_start|>assistant\n"));
                let keep_hist_reasoning =
                    preserve_thinking || last_user_idx.is_none_or(|lu| idx > lu);
                let raw_reasoning = if keep_hist_reasoning {
                    msg.resolved_reasoning()?.unwrap_or_default()
                } else {
                    String::new()
                };
                let trimmed_reasoning = raw_reasoning.trim();
                segs.push(EncodeSegment::special("<think>"));
                if !trimmed_reasoning.is_empty() {
                    segs.push(EncodeSegment::data(trimmed_reasoning.to_owned()));
                }
                segs.push(EncodeSegment::special("</think>"));

                push_qwen4_pieces(&mut segs, pieces, true);
                if let Some(raw_calls) = &msg.tool_calls {
                    segs.extend(render_qwen4_assistant_tool_calls(raw_calls)?);
                }
                let is_last = idx + 1 == effective.len();
                if !(is_last && msg.wo_eos) {
                    segs.push(EncodeSegment::special("<|im_end|>\n"));
                }
            }
            "tool" => {
                segs.push(EncodeSegment::special("<|im_start|>tool\n"));
                push_qwen4_pieces(&mut segs, pieces, false);
                segs.push(EncodeSegment::special("\n<|im_end|>\n"));
            }
            other => {
                return Err(TokenizerError::Invalid(format!("unknown role `{other}`")));
            }
        }
    }

    let needs_generation_prompt = effective
        .last()
        .is_some_and(|last| !(last.role == "assistant" && last.wo_eos));
    if needs_generation_prompt {
        segs.push(EncodeSegment::special("<|im_start|>assistant\n"));
        segs.push(EncodeSegment::special("<think>"));
        if effort == "off" {
            segs.push(EncodeSegment::special("</think>"));
        }
    }
    Ok(segs)
}

/// Normalize HY-V4-Flash `enable_thinking` + `reasoning_effort` into `"high" | "no_think"`,
/// matching `chat_template.jinja` while accepting standard OpenAI aliases (`"off"`, `"none"`, `"low"`, `"medium"`).
pub fn normalize_hy4_thinking(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    fallback_mode: ThinkingMode,
) -> Result<&'static str> {
    let parsed_effort = match reasoning_effort {
        None => None,
        Some(raw) => {
            let lower = raw.trim().to_ascii_lowercase();
            let mapped = match lower.as_str() {
                "no_think" | "off" | "none" => "no_think",
                "high" | "medium" | "low" | "minimal" | "xhigh" | "max" => "high",
                _ => {
                    return Err(TokenizerError::Invalid(format!(
                        "invalid HY-V4-Flash reasoning_effort `{raw}`: expected no_think/high (or off/none/low/medium/max)"
                    )));
                }
            };
            Some(mapped)
        }
    };

    match (enable_thinking, parsed_effort) {
        (Some(false), Some("high")) => Err(TokenizerError::Invalid(
            "conflicting thinking settings for HY-V4-Flash: enable_thinking=false with reasoning_effort='high'"
                .to_owned(),
        )),
        (Some(true), Some("no_think")) => Err(TokenizerError::Invalid(
            "conflicting thinking settings for HY-V4-Flash: enable_thinking=true with reasoning_effort='no_think'"
                .to_owned(),
        )),
        (Some(false), _) => Ok("no_think"),
        (Some(true), _) => Ok("high"),
        (None, Some(eff)) => Ok(eff),
        (None, None) => {
            if fallback_mode == ThinkingMode::Chat {
                Ok("no_think")
            } else {
                Ok("high")
            }
        }
    }
}

fn render_hy4_tool_json(tool: &ToolDefinition) -> String {
    let mut parts = Vec::new();
    parts.push(format!(
        "\"name\": {}",
        serde_json::to_string(&tool.function.name).unwrap_or_else(|_| "\"\"".to_owned())
    ));
    if let Some(desc) = &tool.function.description {
        parts.push(format!(
            "\"description\": {}",
            serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".to_owned())
        ));
    }
    if let Some(params) = &tool.function.parameters {
        parts.push(format!(
            "\"parameters\": {}",
            serde_json::to_string(params).unwrap_or_else(|_| "{}".to_owned())
        ));
    }
    format!("{{{}}}", parts.join(", "))
}

fn render_hy4_tools_prompt(tools: &[ToolDefinition], choice: &ResolvedToolChoice) -> String {
    let active: Vec<&ToolDefinition> = match choice {
        ResolvedToolChoice::None => return String::new(),
        ResolvedToolChoice::Function(target) => tools
            .iter()
            .filter(|t| t.function.name == *target)
            .collect(),
        ResolvedToolChoice::Auto | ResolvedToolChoice::Required => tools.iter().collect(),
    };
    if active.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for (idx, tool) in active.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&render_hy4_tool_json(tool));
    }
    out.push_str("\n</tools>\n\nFor function call returns, you should first print ");
    out.push_str(HY_TOOLCALLS_BEGIN_TOKEN);
    out.push_str("\nFor each function call, you should return object like:\n");
    out.push_str(HY_TOOLCALL_BEGIN_TOKEN);
    out.push_str("{function-name}");
    out.push_str(HY_ARGKEY_BEGIN_TOKEN);
    out.push_str("{arg-key-1}");
    out.push_str(HY_ARGKEY_END_TOKEN);
    out.push_str(HY_ARGVALUE_BEGIN_TOKEN);
    out.push_str("{arg-value-1}");
    out.push_str(HY_ARGVALUE_END_TOKEN);
    out.push_str(HY_ARGKEY_BEGIN_TOKEN);
    out.push_str("{arg-key-2}");
    out.push_str(HY_ARGKEY_END_TOKEN);
    out.push_str(HY_ARGVALUE_BEGIN_TOKEN);
    out.push_str("{arg-value-2}");
    out.push_str(HY_ARGVALUE_END_TOKEN);
    out.push_str("...");
    out.push_str(HY_TOOLCALL_END_TOKEN);
    out.push_str("\nAt the end of function call returns, you should print ");
    out.push_str(HY_TOOLCALLS_END_TOKEN);
    out
}

fn render_hy4_assistant_tool_calls(raw_calls: &serde_json::Value) -> Result<(String, Vec<String>)> {
    let Some(arr) = raw_calls.as_array() else {
        return Err(TokenizerError::Invalid(
            "assistant `tool_calls` must be a JSON array".to_owned(),
        ));
    };
    if arr.is_empty() {
        return Ok((String::new(), Vec::new()));
    }
    let mut ids = Vec::with_capacity(arr.len());
    let mut ids_complete = true;
    let mut out = String::from(HY_TOOLCALLS_BEGIN_TOKEN);
    for item in arr {
        let id_opt = item
            .get("id")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                item.get("tool_call_id")
                    .and_then(serde_json::Value::as_str)
                    .filter(|s| !s.is_empty())
            });
        if let Some(id_val) = id_opt {
            ids.push(id_val.to_owned());
        } else {
            ids_complete = false;
        }
        let func = item.get("function").unwrap_or(item);
        let name = func
            .get("name")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                TokenizerError::Invalid("tool_call missing non-empty function `name`".to_owned())
            })?;
        let args_val = func.get("arguments").ok_or_else(|| {
            TokenizerError::Invalid("tool_call missing function `arguments`".to_owned())
        })?;
        let args_obj = match args_val {
            serde_json::Value::Object(map) => map.clone(),
            serde_json::Value::String(raw_str) => {
                if raw_str.trim().is_empty() {
                    serde_json::Map::new()
                } else {
                    serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(raw_str)
                        .map_err(|err| {
                            TokenizerError::Invalid(format!(
                                "tool_call `arguments` must be valid JSON object: {err}"
                            ))
                        })?
                }
            }
            _ => {
                return Err(TokenizerError::Invalid(
                    "tool_call `arguments` must be a JSON object or JSON string".to_owned(),
                ));
            }
        };
        out.push_str(HY_TOOLCALL_BEGIN_TOKEN);
        out.push_str(name);
        for (k, v) in &args_obj {
            out.push_str(HY_ARGKEY_BEGIN_TOKEN);
            out.push_str(k);
            out.push_str(HY_ARGKEY_END_TOKEN);
            out.push_str(HY_ARGVALUE_BEGIN_TOKEN);
            if let Some(s) = v.as_str() {
                out.push_str(s);
            } else {
                out.push_str(&serde_json::to_string(v).unwrap_or_default());
            }
            out.push_str(HY_ARGVALUE_END_TOKEN);
        }
        out.push_str(HY_TOOLCALL_END_TOKEN);
    }
    out.push_str(HY_TOOLCALLS_END_TOKEN);
    Ok((out, if ids_complete { ids } else { Vec::new() }))
}

fn render_hy4_flash(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
    resolved_choice: &ResolvedToolChoice,
) -> Result<String> {
    let tools_slice = options.tools.as_deref().unwrap_or(&[]);
    let effort = normalize_hy4_thinking(
        options.enable_thinking,
        options.reasoning_effort.as_deref(),
        options.thinking_mode,
    )?;
    let mut tools_prompt = render_hy4_tools_prompt(tools_slice, resolved_choice);
    note_single_tool(&mut tools_prompt, options.parallel_tool_calls);
    let preserved_thinking = options
        .preserve_thinking
        .unwrap_or(!tools_prompt.is_empty());

    enum NormedTurn<'a> {
        Single(&'a ChatMessage),
        ToolCluster(Vec<&'a ChatMessage>),
    }

    let mut normed: Vec<NormedTurn<'_>> = Vec::with_capacity(messages.len());
    let mut idx = 0usize;
    while idx < messages.len() {
        if messages[idx].role == "tool" {
            let mut cluster = Vec::new();
            while idx < messages.len() && messages[idx].role == "tool" {
                cluster.push(&messages[idx]);
                idx += 1;
            }
            normed.push(NormedTurn::ToolCluster(cluster));
        } else {
            normed.push(NormedTurn::Single(&messages[idx]));
            idx += 1;
        }
    }

    let has_leading_system = matches!(
        normed.first(),
        Some(NormedTurn::Single(msg)) if msg.role == "system"
    );
    let last_user_index: Option<usize> = normed
        .iter()
        .enumerate()
        .rev()
        .find(|(_, turn)| matches!(turn, NormedTurn::Single(msg) if msg.role == "user"))
        .map(|(i, _)| i);

    let mut out = String::new();
    if !has_leading_system {
        out.push_str(HY_START_TOKEN);
        out.push_str("system");
        out.push_str(HY_MIDDLE_TOKEN);
        if !tools_prompt.is_empty() {
            out.push_str(&tools_prompt);
        }
        out.push_str(HY_REASONING_MODE_TOKEN);
        out.push_str("reasoning_effort:");
        out.push_str(effort);
        out.push_str(HY_END_TOKEN);
    }

    let mut last_is_assistant = false;
    let mut prev_tool_call_ids: Vec<String> = Vec::new();
    let total_turns = normed.len();

    for (turn_idx, turn) in normed.into_iter().enumerate() {
        let is_last = turn_idx + 1 == total_turns;
        match turn {
            NormedTurn::Single(msg) => {
                let content = msg.resolved_content()?;
                match msg.role.as_str() {
                    "system" => {
                        out.push_str(HY_START_TOKEN);
                        out.push_str("system");
                        out.push_str(HY_MIDDLE_TOKEN);
                        if turn_idx == 0 {
                            if !tools_prompt.is_empty() {
                                out.push_str(&tools_prompt);
                                if !content.is_empty() {
                                    out.push_str("\n\n");
                                }
                            }
                            out.push_str(&content);
                            out.push_str(HY_REASONING_MODE_TOKEN);
                            out.push_str("reasoning_effort:");
                            out.push_str(effort);
                        } else {
                            out.push_str(&content);
                        }
                        out.push_str(HY_END_TOKEN);
                        prev_tool_call_ids.clear();
                    }
                    "user" => {
                        out.push_str(HY_START_TOKEN);
                        out.push_str("user");
                        out.push_str(HY_MIDDLE_TOKEN);
                        out.push_str(&content);
                        out.push_str(HY_END_TOKEN);
                        prev_tool_call_ids.clear();
                    }
                    "assistant" => {
                        let reasoning_text = if let Some(r) = &msg.reasoning {
                            let resolved = r.resolve_text()?;
                            if !resolved.is_empty() {
                                resolved
                            } else {
                                msg.reasoning_content.clone().unwrap_or_default()
                            }
                        } else {
                            msg.reasoning_content.clone().unwrap_or_default()
                        };
                        let after_last_user = last_user_index.is_none_or(|lu| turn_idx > lu);
                        let keep_reasoning = effort != "no_think"
                            && (preserved_thinking || after_last_user)
                            && !reasoning_text.is_empty();

                        out.push_str(HY_START_TOKEN);
                        out.push_str("assistant");
                        out.push_str(HY_MIDDLE_TOKEN);
                        out.push_str(HY_THINK_BEGIN_TOKEN);
                        if keep_reasoning {
                            out.push_str(&reasoning_text);
                        }
                        out.push_str(HY_THINK_END_TOKEN);
                        out.push_str(&content);

                        if let Some(raw_calls) = &msg.tool_calls {
                            let (rendered_calls, call_ids) =
                                render_hy4_assistant_tool_calls(raw_calls)?;
                            if !rendered_calls.is_empty() {
                                out.push_str(&rendered_calls);
                                prev_tool_call_ids = call_ids;
                            } else {
                                prev_tool_call_ids.clear();
                            }
                        } else {
                            prev_tool_call_ids.clear();
                        }

                        if !(is_last && msg.wo_eos) {
                            out.push_str(HY_END_TOKEN);
                        }
                        if is_last {
                            last_is_assistant = true;
                        }
                    }
                    other => {
                        return Err(TokenizerError::Invalid(format!("unknown role `{other}`")));
                    }
                }
            }
            NormedTurn::ToolCluster(cluster) => {
                out.push_str(HY_START_TOKEN);
                out.push_str("tool");
                out.push_str(HY_MIDDLE_TOKEN);
                let mut ordered: Vec<&ChatMessage> = Vec::with_capacity(cluster.len());
                let mut matched =
                    !prev_tool_call_ids.is_empty() && prev_tool_call_ids.len() == cluster.len();
                if matched {
                    for target_id in &prev_tool_call_ids {
                        let hits: Vec<&ChatMessage> = cluster
                            .iter()
                            .copied()
                            .filter(|m| m.tool_call_id.as_deref() == Some(target_id.as_str()))
                            .collect();
                        if hits.len() == 1 {
                            ordered.push(hits[0]);
                        } else {
                            matched = false;
                            break;
                        }
                    }
                }
                let effective_cluster = if matched { ordered } else { cluster };
                for tool_msg in effective_cluster {
                    out.push_str(HY_TOOLRESPONSE_BEGIN_TOKEN);
                    out.push_str(&tool_msg.resolved_content()?);
                    out.push_str(HY_TOOLRESPONSE_END_TOKEN);
                }
                out.push_str(HY_END_TOKEN);
                prev_tool_call_ids.clear();
            }
        }
    }

    if !last_is_assistant {
        out.push_str(HY_START_TOKEN);
        out.push_str("assistant");
        out.push_str(HY_MIDDLE_TOKEN);
        out.push_str(HY_THINK_BEGIN_TOKEN);
        if effort == "no_think" {
            out.push_str(HY_THINK_END_TOKEN);
        }
    }
    Ok(out)
}

/// Split a thinking-mode completion according to `format` (`Qwen4` & `HyV4Flash` preserve exact whitespace).
pub fn split_reasoning_content_for_format(
    format: ChatTemplateFormat,
    text: &str,
    thinking: bool,
) -> (Option<String>, String) {
    if !matches!(
        format,
        ChatTemplateFormat::Qwen4 | ChatTemplateFormat::HyV4Flash
    ) {
        return split_reasoning_content(text, thinking);
    }
    if !thinking {
        return (None, text.to_owned());
    }
    let (open_tag, close_tag) = if format == ChatTemplateFormat::HyV4Flash {
        (HY_THINK_BEGIN_TOKEN, HY_THINK_END_TOKEN)
    } else {
        (THINK_START_TOKEN, THINK_END_TOKEN)
    };
    let body = text.strip_prefix(open_tag).unwrap_or(text);
    if let Some(end) = body.find(close_tag) {
        let reasoning = body[..end].to_owned();
        let content = body[end + close_tag.len()..].to_owned();
        (Some(reasoning), content)
    } else {
        (Some(body.to_owned()), String::new())
    }
}

/// Split a thinking-mode completion on `</think>`.
///
/// The opening `<think>` is part of the prompt, so the generation is
/// `{reasoning}</think>{answer}`. Chat mode returns the text unchanged.
/// A thinking-mode generation truncated before `</think>` (e.g. `max_tokens` hit)
/// keeps the partial chain-of-thought in `reasoning_content` with empty `content`.
pub fn split_reasoning_content(text: &str, thinking: bool) -> (Option<String>, String) {
    if !thinking {
        return (None, text.to_owned());
    }
    let Some(end) = text.find(THINK_END_TOKEN) else {
        let mut reasoning = text.to_owned();
        strip_leading_think(&mut reasoning);
        let reasoning = reasoning.trim().to_owned();
        return if reasoning.is_empty() {
            (None, String::new())
        } else {
            (Some(reasoning), String::new())
        };
    };
    let mut reasoning = text[..end].to_owned();
    strip_leading_think(&mut reasoning);
    let reasoning = reasoning.trim().to_owned();
    let mut content = text[end + THINK_END_TOKEN.len()..].to_owned();
    if let Some(stripped) = content.strip_prefix('\n') {
        content = stripped.to_owned();
    }
    (Some(reasoning), content)
}

/// One piece of a thinking-mode stream.
///
/// Reasoning text is streamed incrementally as soon as bytes cannot be part of a
/// split `</think>` closing tag (at most 7 bytes held back at the tail).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReasoningPiece {
    Reasoning(String),
    Content(String),
}

/// Longest trailing suffix length of `text` that is a non-empty prefix of `needle`.
fn pending_tag_suffix_len(text: &str, needle: &str) -> usize {
    let max_len = text.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = text.len() - len;
        if text.is_char_boundary(start) && needle.starts_with(&text[start..]) {
            return len;
        }
    }
    0
}

#[derive(Debug)]
pub struct ReasoningSplitter {
    format: ChatTemplateFormat,
    enabled: bool,
    pending: String,
    closed: bool,
    emitted_reasoning: bool,
    at_output_start: bool,
    strip_leading_content_nl: bool,
}

impl ReasoningSplitter {
    pub fn new(enabled: bool) -> Self {
        Self::for_format(ChatTemplateFormat::DeepSeekV41, enabled)
    }

    pub fn for_format(format: ChatTemplateFormat, enabled: bool) -> Self {
        Self {
            format,
            enabled,
            pending: String::new(),
            closed: !enabled,
            emitted_reasoning: false,
            at_output_start: true,
            strip_leading_content_nl: false,
        }
    }

    /// Returns `true` while the splitter is still inside the thinking segment (before `</think>`).
    pub fn is_in_reasoning(&self) -> bool {
        self.enabled && !self.closed
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ReasoningPiece> {
        if chunk.is_empty() {
            return Vec::new();
        }
        if !self.enabled {
            return vec![ReasoningPiece::Content(chunk.to_owned())];
        }
        if matches!(
            self.format,
            ChatTemplateFormat::Qwen4 | ChatTemplateFormat::HyV4Flash
        ) {
            return self.push_exact_tags(chunk);
        }
        if self.closed {
            let mut text = chunk.to_owned();
            if self.strip_leading_content_nl {
                self.strip_leading_content_nl = false;
                if let Some(stripped) = text.strip_prefix('\n') {
                    text = stripped.to_owned();
                }
            }
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![ReasoningPiece::Content(text)]
            };
        }

        self.pending.push_str(chunk);

        // Strip optional echoed leading `<think>` (and one following `\n`) before emitting reasoning.
        if !self.emitted_reasoning {
            if let Some(rest) = self.pending.strip_prefix(THINK_START_TOKEN) {
                let mut trimmed = rest.to_owned();
                if let Some(after_nl) = trimmed.strip_prefix('\n') {
                    trimmed = after_nl.to_owned();
                } else if trimmed.is_empty() {
                    self.pending.clear();
                    self.emitted_reasoning = true;
                    return Vec::new();
                }
                self.pending = trimmed;
                self.emitted_reasoning = true;
            } else if THINK_START_TOKEN.starts_with(&self.pending) {
                return Vec::new();
            }
        }

        if let Some(end) = self.pending.find(THINK_END_TOKEN) {
            let reasoning = self.pending[..end].to_owned();
            let mut content = self.pending[end + THINK_END_TOKEN.len()..].to_owned();
            self.pending.clear();
            self.closed = true;
            let mut out = Vec::new();
            if !reasoning.is_empty() {
                self.emitted_reasoning = true;
                out.push(ReasoningPiece::Reasoning(reasoning));
            }
            if content.is_empty() {
                self.strip_leading_content_nl = true;
            } else {
                if let Some(stripped) = content.strip_prefix('\n') {
                    content = stripped.to_owned();
                }
                if !content.is_empty() {
                    out.push(ReasoningPiece::Content(content));
                }
            }
            return out;
        }

        // Stream all reasoning text except a possible partial `</think>` prefix at the tail.
        let keep = pending_tag_suffix_len(&self.pending, THINK_END_TOKEN);
        let emit_end = self.pending.len() - keep;
        if emit_end == 0 {
            return Vec::new();
        }
        let emit = self.pending[..emit_end].to_owned();
        self.pending.drain(..emit_end);
        self.emitted_reasoning = true;
        vec![ReasoningPiece::Reasoning(emit)]
    }

    fn push_exact_tags(&mut self, chunk: &str) -> Vec<ReasoningPiece> {
        if self.closed {
            return vec![ReasoningPiece::Content(chunk.to_owned())];
        }
        let (open_tag, close_tag) = if self.format == ChatTemplateFormat::HyV4Flash {
            (HY_THINK_BEGIN_TOKEN, HY_THINK_END_TOKEN)
        } else {
            (THINK_START_TOKEN, THINK_END_TOKEN)
        };
        self.pending.push_str(chunk);

        if self.at_output_start {
            if let Some(rest) = self.pending.strip_prefix(open_tag) {
                self.pending = rest.to_owned();
                self.at_output_start = false;
                if self.pending.is_empty() {
                    return Vec::new();
                }
            } else if open_tag.starts_with(&self.pending) {
                return Vec::new();
            } else {
                self.at_output_start = false;
            }
        }

        if let Some(end) = self.pending.find(close_tag) {
            let reasoning = self.pending[..end].to_owned();
            let content = self.pending[end + close_tag.len()..].to_owned();
            self.pending.clear();
            self.closed = true;
            let mut out = Vec::new();
            if !reasoning.is_empty() {
                self.emitted_reasoning = true;
                out.push(ReasoningPiece::Reasoning(reasoning));
            }
            if !content.is_empty() {
                out.push(ReasoningPiece::Content(content));
            }
            return out;
        }

        let keep = pending_tag_suffix_len(&self.pending, close_tag);
        let emit_end = self.pending.len() - keep;
        if emit_end == 0 {
            return Vec::new();
        }
        let emit = self.pending[..emit_end].to_owned();
        self.pending.drain(..emit_end);
        self.emitted_reasoning = true;
        vec![ReasoningPiece::Reasoning(emit)]
    }

    /// Flush remaining buffered text on stream completion.
    ///
    /// If thinking mode was active and `</think>` was never emitted (e.g. `max_tokens` hit),
    /// the remaining buffered tail stays in `Reasoning` rather than leaking into `Content`.
    pub fn finish(&mut self) -> Vec<ReasoningPiece> {
        if self.pending.is_empty() {
            self.closed = true;
            return Vec::new();
        }
        let mut rest = std::mem::take(&mut self.pending);
        if self.enabled && !self.closed {
            self.closed = true;
            if matches!(
                self.format,
                ChatTemplateFormat::Qwen4 | ChatTemplateFormat::HyV4Flash
            ) {
                let open_tag = if self.format == ChatTemplateFormat::HyV4Flash {
                    HY_THINK_BEGIN_TOKEN
                } else {
                    THINK_START_TOKEN
                };
                if self.at_output_start
                    && let Some(stripped) = rest.strip_prefix(open_tag)
                {
                    rest = stripped.to_owned();
                }
                self.at_output_start = false;
            } else if !self.emitted_reasoning {
                strip_leading_think(&mut rest);
            }
            if rest.is_empty() {
                Vec::new()
            } else {
                vec![ReasoningPiece::Reasoning(rest)]
            }
        } else {
            self.closed = true;
            vec![ReasoningPiece::Content(rest)]
        }
    }
}

fn push_deepseek_plain_pieces(
    segs: &mut Vec<EncodeSegment>,
    pieces: &[ContentPiece],
    preserve_assistant_grounding: bool,
) -> Result<()> {
    for (idx, piece) in pieces.iter().enumerate() {
        if idx > 0 {
            segs.push(EncodeSegment::data("\n\n"));
        }
        match piece {
            ContentPiece::Text(t) => {
                if preserve_assistant_grounding {
                    push_deepseek_assistant_text(segs, t);
                } else {
                    segs.push(EncodeSegment::data(t));
                }
            }
            ContentPiece::Image { url } => {
                segs.push(EncodeSegment::media_image(url, DEEPSEEK_IMAGE_TOKEN));
            }
            ContentPiece::Video { .. } => {
                return Err(TokenizerError::Unsupported(
                    "multimodal content part type `video_url` is not supported for DeepSeek-V4.1"
                        .to_owned(),
                ));
            }
        }
    }
    Ok(())
}

/// Build token-space `EncodeSegment`s for `ChatTemplateFormat::DeepSeekV41` (`1214` official parity)
/// with optional multimodal support and literal/control-token boundary isolation.
pub fn render_deepseek_segments_with_mm(
    messages: &[ChatMessage],
    options: &ChatTemplateOptions,
    mm_cfg: Option<&MultimodalConfig>,
) -> Result<Vec<EncodeSegment>> {
    if messages.is_empty() {
        return Err(TokenizerError::Invalid(
            "messages must contain at least one entry".to_owned(),
        ));
    }
    let turns = preprocess_deepseek_turns(messages, mm_cfg)?;
    if turns.is_empty() {
        return Err(TokenizerError::Invalid(
            "no messages left to render".to_owned(),
        ));
    }
    let resolved_choice =
        validate_tools_and_choice(options.tools.as_deref(), options.tool_choice.as_ref())?;
    let tools_slice = options.tools.as_deref().unwrap_or(&[]);
    let has_tools = !tools_slice.is_empty() && !matches!(resolved_choice, ResolvedToolChoice::None);

    // Keep the tool schema prefix identical across required and auto turns.
    // The mandatory instruction stays in a system segment, outside user data.
    let suffix_required = options.deepseek_tool_suffix
        && matches!(resolved_choice, ResolvedToolChoice::Required)
        && matches!(turns.last(), Some(DeepSeekTurn::User { .. }));
    let schema_choice = if suffix_required {
        &ResolvedToolChoice::Auto
    } else {
        &resolved_choice
    };

    // DeepSeek-V4.1-1214 rule: tools present anywhere disable `drop_thinking` unless
    // `preserve_thinking` was explicitly set by the caller.
    let effective_drop = match options.preserve_thinking {
        Some(preserve) => !preserve,
        None => options.drop_thinking && !has_tools,
    };
    let keep_thinking = !effective_drop;
    let last_user_index = find_last_deepseek_user_turn(&turns);
    let thinking = options.thinking_mode == ThinkingMode::Thinking;

    let mut segs: Vec<EncodeSegment> = Vec::with_capacity(turns.len() * 6 + 4);
    if options.add_bos {
        segs.push(EncodeSegment::special(BOS_TOKEN));
    }

    for (index, turn) in turns.iter().enumerate() {
        let effort_prompt = render_reasoning_effort(
            index,
            options.thinking_mode,
            options.reasoning_effort.as_deref(),
        )?;
        let inject_tools = index == 0 && has_tools;
        if index == 0
            && (!effort_prompt.is_empty()
                || inject_tools
                || matches!(turn, DeepSeekTurn::System { .. }))
        {
            segs.push(EncodeSegment::special(SYSTEM_TOKEN));
        }
        if !effort_prompt.is_empty() {
            segs.push(EncodeSegment::data(effort_prompt));
        }

        match turn {
            DeepSeekTurn::System { pieces } => {
                if index > 0 {
                    segs.push(EncodeSegment::special(SYSTEM_TOKEN));
                }
                push_deepseek_plain_pieces(&mut segs, pieces, false)?;
                if inject_tools {
                    if !pieces.is_empty() {
                        segs.push(EncodeSegment::data("\n\n"));
                    }
                    push_deepseek_tools_prompt_segments(
                        &mut segs,
                        tools_slice,
                        schema_choice,
                        options.parallel_tool_calls,
                    )?;
                }
            }
            DeepSeekTurn::User { blocks } => {
                if inject_tools {
                    push_deepseek_tools_prompt_segments(
                        &mut segs,
                        tools_slice,
                        schema_choice,
                        options.parallel_tool_calls,
                    )?;
                }
                segs.push(EncodeSegment::special(USER_TOKEN));
                for (b_idx, block) in blocks.iter().enumerate() {
                    if b_idx > 0 {
                        segs.push(EncodeSegment::data("\n\n"));
                    }
                    match block {
                        DeepSeekUserBlock::Piece(piece) => {
                            push_deepseek_plain_pieces(
                                &mut segs,
                                std::slice::from_ref(piece),
                                false,
                            )?;
                        }
                        DeepSeekUserBlock::ToolResult { pieces, .. } => {
                            segs.push(EncodeSegment::data(DEEPSEEK_TOOL_RESULT_START));
                            push_deepseek_plain_pieces(&mut segs, pieces, false)?;
                            segs.push(EncodeSegment::data(DEEPSEEK_TOOL_RESULT_END));
                        }
                    }
                }
            }
            DeepSeekTurn::LatestReminder { pieces } => {
                if inject_tools {
                    push_deepseek_tools_prompt_segments(
                        &mut segs,
                        tools_slice,
                        schema_choice,
                        options.parallel_tool_calls,
                    )?;
                }
                segs.push(EncodeSegment::special(LATEST_REMINDER_TOKEN));
                push_deepseek_plain_pieces(&mut segs, pieces, false)?;
            }
            DeepSeekTurn::Assistant {
                pieces,
                reasoning,
                tool_calls,
                wo_eos,
            } => {
                if inject_tools {
                    push_deepseek_tools_prompt_segments(
                        &mut segs,
                        tools_slice,
                        schema_choice,
                        options.parallel_tool_calls,
                    )?;
                }
                if thinking && (keep_thinking || last_user_index.is_none_or(|last| index > last)) {
                    if let Some(rc) = reasoning.as_deref()
                        && !rc.is_empty()
                    {
                        push_deepseek_assistant_text(&mut segs, rc);
                    }
                    segs.push(EncodeSegment::special(THINK_END_TOKEN));
                }
                push_deepseek_plain_pieces(&mut segs, pieces, true)?;
                if let Some(raw_calls) = tool_calls {
                    push_deepseek_tool_calls_segments(&mut segs, raw_calls, true)?;
                }
                if !wo_eos {
                    segs.push(EncodeSegment::special(EOS_TOKEN));
                }
            }
        }

        if index + 1 < turns.len() && !turns[index + 1].is_assistant_or_reminder() {
            continue;
        }
        if matches!(turn, DeepSeekTurn::User { .. })
            || (matches!(turn, DeepSeekTurn::System { .. }) && index > 0)
        {
            if suffix_required && index + 1 == turns.len() {
                segs.push(EncodeSegment::special(SYSTEM_TOKEN));
                segs.push(EncodeSegment::data(
                    crate::tools::DEEPSEEK_REQUIRED_DIRECTIVE,
                ));
            }
            segs.push(EncodeSegment::special(ASSISTANT_TOKEN));
            if thinking && (keep_thinking || last_user_index.is_none_or(|last| index >= last)) {
                segs.push(EncodeSegment::special(THINK_START_TOKEN));
            } else {
                segs.push(EncodeSegment::special(THINK_END_TOKEN));
            }
        }
    }
    Ok(segs)
}

/// Render a prompt string from OpenAI-style messages according to `options.format`.
pub fn render_chat(messages: &[ChatMessage], options: &ChatTemplateOptions) -> Result<String> {
    if messages.is_empty() {
        return Err(TokenizerError::Invalid(
            "messages must contain at least one entry".to_owned(),
        ));
    }

    if options.format == ChatTemplateFormat::DeepSeekV41 {
        let segs = render_deepseek_segments_with_mm(messages, options, None)?;
        let mut out = String::new();
        for seg in segs {
            out.push_str(&seg.text);
        }
        return Ok(out);
    }

    for message in messages {
        message.validate_supported()?;
    }
    let resolved_choice =
        validate_tools_and_choice(options.tools.as_deref(), options.tool_choice.as_ref())?;
    let tools_slice = options.tools.as_deref().unwrap_or(&[]);

    if options.format == ChatTemplateFormat::Qwen4 {
        let segs = render_qwen4_segments(messages, options)?;
        let mut out = String::new();
        for seg in segs {
            out.push_str(&seg.text);
        }
        return Ok(out);
    }

    if options.format == ChatTemplateFormat::HyV4Flash {
        return render_hy4_flash(messages, options, &resolved_choice);
    }

    let mut tools_prompt = if matches!(resolved_choice, ResolvedToolChoice::None) {
        String::new()
    } else {
        render_chatml_tools_prompt(tools_slice, &resolved_choice)
    };
    note_single_tool(&mut tools_prompt, options.parallel_tool_calls);
    render_chatml(messages, options, &tools_prompt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepseek_required_suffix_preserves_tool_schema_and_instruction() -> Result<()> {
        let mut opts = ChatTemplateOptions {
            format: ChatTemplateFormat::DeepSeekV41,
            tool_choice: Some(ToolChoice::Mode("required".into())),
            tools: Some(serde_json::from_str(r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]"#).expect("valid tool schema")),
            parallel_tool_calls: false,
            ..Default::default()
        };
        let directive = crate::tools::DEEPSEEK_REQUIRED_DIRECTIVE;
        for messages in [
            vec![ChatMessage::user("trace")],
            vec![ChatMessage::system("policy"), ChatMessage::user("trace")],
        ] {
            let original = render_chat(&messages, &opts)?;
            assert!(
                original
                    .split_once(USER_TOKEN)
                    .expect("user")
                    .0
                    .contains(directive)
            );
            opts.deepseek_tool_suffix = true;
            let suffix = render_chat(&messages, &opts)?;
            assert_eq!(suffix.matches(directive).count(), 1);
            assert!(suffix.contains(&format!("trace{SYSTEM_TOKEN}{directive}{ASSISTANT_TOKEN}")));
            opts.tool_choice = Some(ToolChoice::Mode("auto".into()));
            let auto = render_chat(&messages, &opts)?;
            assert_eq!(
                suffix.replace(&format!("{SYSTEM_TOKEN}{directive}"), ""),
                auto
            );
            opts.deepseek_tool_suffix = false;
            assert_eq!(auto, render_chat(&messages, &opts)?);
            opts.tool_choice = Some(ToolChoice::Mode("required".into()));
        }
        Ok(())
    }

    #[test]
    fn thinking_completion_splits_on_close_tag() {
        let (reasoning, content) = split_reasoning_content("step one\n</think>\nfour", true);
        assert_eq!(reasoning.as_deref(), Some("step one"));
        assert_eq!(content, "four");
        let (reasoning, content) = split_reasoning_content("<think>\nstep\n</think>\nok", true);
        assert_eq!(reasoning.as_deref(), Some("step"));
        assert_eq!(content, "ok");
        let (reasoning, content) = split_reasoning_content("plain", true);
        assert_eq!(reasoning.as_deref(), Some("plain"));
        assert_eq!(content, "");
        let (reasoning, content) = split_reasoning_content("x</think>y", false);
        assert!(reasoning.is_none());
        assert_eq!(content, "x</think>y");
    }

    #[test]
    fn streaming_reasoning_splitter_streams_incrementally_and_handles_split_close_tag() {
        let mut splitter = ReasoningSplitter::new(true);
        assert!(splitter.is_in_reasoning());

        // Streams reasoning immediately without waiting for `</think>`
        assert_eq!(
            splitter.push("step one "),
            vec![ReasoningPiece::Reasoning("step one ".to_owned())]
        );
        assert!(splitter.is_in_reasoning());

        // Partial `</th` is held back while non-tag prefix streams immediately
        assert_eq!(
            splitter.push("done</th"),
            vec![ReasoningPiece::Reasoning("done".to_owned())]
        );
        assert!(splitter.is_in_reasoning());

        // Completing `ink>\nanswer` closes reasoning and emits visible content
        assert_eq!(
            splitter.push("ink>\nanswer"),
            vec![ReasoningPiece::Content("answer".to_owned())]
        );
        assert!(!splitter.is_in_reasoning());
        assert_eq!(
            splitter.push(" more"),
            vec![ReasoningPiece::Content(" more".to_owned())]
        );
        assert!(splitter.finish().is_empty());

        // Truncated thinking without `</think>` stays in Reasoning on finish()
        let mut truncated = ReasoningSplitter::new(true);
        assert_eq!(
            truncated.push("partial</thi"),
            vec![ReasoningPiece::Reasoning("partial".to_owned())]
        );
        assert_eq!(
            truncated.finish(),
            vec![ReasoningPiece::Reasoning("</thi".to_owned())]
        );
    }

    #[test]
    fn parallel_false_adds_single_tool_instruction() {
        let tools = vec![crate::tools::ToolDefinition {
            kind: "function".to_owned(),
            function: crate::tools::FunctionDefinition {
                name: "get_weather".to_owned(),
                description: None,
                parameters: None,
                strict: None,
                namespace: None,
            },
            namespace: None,
        }];
        let mut options = ChatTemplateOptions::chat();
        options.tools = Some(tools);
        options.parallel_tool_calls = false;
        let prompt = render_chat(&[ChatMessage::user("hi")], &options).expect("render");
        assert!(prompt.contains("Invoke at most one tool."));
    }

    #[test]
    fn chat_mode_appends_closed_thinking_tag() {
        let messages = vec![ChatMessage::user("hi")];
        let prompt = render_chat(&messages, &ChatTemplateOptions::chat()).expect("render");
        assert_eq!(
            prompt,
            "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>"
        );
    }

    #[test]
    fn thinking_mode_appends_reasoning_effort_and_open_tag() {
        let messages = vec![ChatMessage::user("1+1=?")];
        let prompt =
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("low"))).expect("render");
        assert!(prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 "));
        assert!(prompt.ends_with("<｜Assistant｜><think>"));
    }

    #[test]
    fn mid_conversation_system_gets_own_frame() {
        let messages = vec![
            ChatMessage::user("a"),
            ChatMessage::assistant("b"),
            ChatMessage::system("late"),
            ChatMessage::user("c"),
        ];
        let prompt = render_chat(&messages, &ChatTemplateOptions::chat()).expect("render");
        assert!(prompt.contains("<｜end▁of▁sentence｜><｜System｜>late<｜User｜>c"));
    }

    #[test]
    fn tools_and_multimodal_content_parts_are_rejected_while_text_parts_work() {
        let mut message = ChatMessage::user("hi");
        message.tools = Some(serde_json::json!([]));
        assert!(matches!(
            render_chat(&[message], &ChatTemplateOptions::chat()),
            Err(TokenizerError::Unsupported(_))
        ));

        let img_msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ]
        }))
        .expect("deserialize multimodal array");
        assert!(matches!(
            render_chat(&[img_msg], &ChatTemplateOptions::chat()),
            Err(TokenizerError::Unsupported(_))
        ));

        let text_parts_msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "world"}
            ]
        }))
        .expect("deserialize text parts");
        let rendered =
            render_chat(&[text_parts_msg], &ChatTemplateOptions::chat()).expect("render text");
        assert!(rendered.contains("Hello world"));
    }

    #[test]
    fn reasoning_effort_supports_standard_levels_and_rejects_invalid() {
        let messages = vec![ChatMessage::user("hi")];
        // DeepSeek-V4.1-1214 official `effort_map`:
        // {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
        let med =
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("medium"))).expect("medium");
        assert!(med.contains("Reasoning Effort: 75 "));
        let min = render_chat(&messages, &ChatTemplateOptions::thinking(Some("minimal")))
            .expect("minimal");
        assert!(min.contains("Reasoning Effort: 50 "));
        let xhigh =
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("xhigh"))).expect("xhigh");
        assert!(xhigh.contains("Reasoning Effort: 75 "));
        let max_p =
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("max"))).expect("max");
        assert!(max_p.contains("Reasoning Effort: 100 "));
        let none_explicit_thinking =
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("none"))).expect("none");
        assert!(none_explicit_thinking.contains("Reasoning Effort: 75 "));
        assert!(matches!(
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("extreme"))),
            Err(TokenizerError::Invalid(_))
        ));
        assert!(matches!(
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("0"))),
            Err(TokenizerError::Invalid(_))
        ));
        assert!(matches!(
            render_chat(&messages, &ChatTemplateOptions::thinking(Some("101"))),
            Err(TokenizerError::Invalid(_))
        ));
    }

    #[test]
    fn drop_thinking_follows_reference_semantics() {
        let mut history = ChatMessage::assistant("history-answer");
        history.reasoning_content = Some("history-thoughts".to_owned());
        let with_history = vec![ChatMessage::user("u1"), history, ChatMessage::user("u2")];
        let dropped =
            render_chat(&with_history, &ChatTemplateOptions::thinking(None)).expect("render");
        assert!(
            !dropped.contains("history-thoughts"),
            "history reasoning must be dropped"
        );
        assert!(dropped.ends_with("<｜Assistant｜><think>"));

        let mut current = ChatMessage::assistant("answer");
        current.reasoning_content = Some("current-thoughts".to_owned());
        let with_current = vec![ChatMessage::user("u1"), current];
        let mut options = ChatTemplateOptions::thinking(None);
        options.drop_thinking = false;
        let kept = render_chat(&with_current, &options).expect("render");
        assert!(
            kept.contains("current-thoughts</think>"),
            "current-turn reasoning must render"
        );
    }

    #[test]
    fn deepseek_tools_and_multiturn_tool_results_render_dsml() {
        let tool: crate::ToolDefinition = serde_json::from_value(serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get city weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }))
        .expect("tool");

        let mut assistant_call = ChatMessage::assistant("");
        assistant_call.tool_calls = Some(serde_json::json!([{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"days\":2}"}
        }]));
        let mut tool_result = ChatMessage {
            role: "tool".to_owned(),
            content: Some(MessageContent::Text("{\"temp\":20}".to_owned())),
            tool_call_id: Some("call_1".to_owned()),
            ..ChatMessage::default()
        };
        let messages = vec![
            ChatMessage::user("weather in Paris?"),
            assistant_call,
            tool_result.clone(),
        ];
        let mut opts = ChatTemplateOptions::chat();
        opts.tools = Some(vec![tool.clone()]);
        let prompt = render_chat(&messages, &opts).expect("render dsml tools");
        assert!(prompt.contains("<｜System｜>## Tools"));
        assert!(prompt.contains("get_weather"));
        assert!(prompt.contains("<｜DSML｜ calls>"));
        assert!(prompt.contains("<｜DSML｜ invoke name=\"get_weather\">"));
        assert!(prompt.contains("string=\"true\">Paris</｜DSML｜ parameter>"));
        assert!(prompt.contains("string=\"false\">2</｜DSML｜ parameter>"));
        assert!(
            prompt.contains("<｜User｜><tool_result>{\"temp\":20}</tool_result>"),
            "expected V4.1-1214 merged user <tool_result> block, got {prompt}"
        );
        assert!(prompt.ends_with("<｜Assistant｜></think>"));

        // ChatML rendering with tools + tool response
        let mut chatml_opts = ChatTemplateOptions::for_format(ChatTemplateFormat::ChatMl);
        chatml_opts.tools = Some(vec![tool]);
        tool_result.content = Some(MessageContent::Text("{\"temp\":20}".to_owned()));
        let chatml = render_chat(&messages, &chatml_opts).expect("render chatml tools");
        assert!(chatml.contains("<|im_start|>system\n# Tools"));
        assert!(chatml.contains("<tools>\n"));
        assert!(chatml.contains("<tool_call>\n"));
        assert!(chatml.contains(
            "<|im_start|>user\n<tool_response>\n{\"temp\":20}\n</tool_response><|im_end|>\n"
        ));
        assert!(chatml.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn qwen4_prompt_wire_format_preserve_thinking_and_reasoning_parser() {
        let mut h1 = ChatMessage::assistant("first answer");
        h1.reasoning_content = Some("first reasoning\n".to_owned());
        let messages = vec![
            ChatMessage::system("Be concise."),
            ChatMessage::user("Q1"),
            h1,
            ChatMessage::user("Q2"),
        ];

        // Default Qwen4: effort="high", preserve_thinking=true
        let opts = ChatTemplateOptions::for_format(ChatTemplateFormat::Qwen4);
        let prompt = render_chat(&messages, &opts).expect("qwen4 default");
        assert!(prompt.starts_with(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe concise.<|im_end|>\n"
        ));
        assert!(prompt.contains(
            "<|im_start|>assistant\n<think>first reasoning</think>first answer<|im_end|>\n"
        ));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));

        // preserve_thinking=false clears reasoning prior to last user turn
        let mut no_preserve = opts.clone();
        no_preserve.preserve_thinking = Some(false);
        let prompt_np = render_chat(&messages, &no_preserve).expect("qwen4 no preserve");
        assert!(
            prompt_np.contains("<|im_start|>assistant\n<think></think>first answer<|im_end|>\n")
        );

        // effort="off" closes <think></think> in generation prompt
        let mut off_opts = opts.clone();
        off_opts.reasoning_effort = Some("off".to_owned());
        let prompt_off = render_chat(&messages, &off_opts).expect("qwen4 off");
        assert!(
            prompt_off
                .starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
        );
        assert!(prompt_off.ends_with("<|im_start|>assistant\n<think></think>"));

        // Contradictory enable_thinking=false + reasoning_effort="high" -> Invalid
        let mut conflict = opts;
        conflict.enable_thinking = Some(false);
        conflict.reasoning_effort = Some("high".to_owned());
        assert!(matches!(
            render_chat(&messages, &conflict),
            Err(TokenizerError::Invalid(_))
        ));

        // Qwen4 reasoning parser keeps exact whitespace and keeps <tool_call> / <think> inside reasoning
        let raw_gen = "I mentioned <tool_call> and <think> here.\n</think>\n\nThe answer is 4.";
        let (rc, c) = split_reasoning_content_for_format(ChatTemplateFormat::Qwen4, raw_gen, true);
        assert_eq!(
            rc.as_deref(),
            Some("I mentioned <tool_call> and <think> here.\n")
        );
        assert_eq!(c, "\n\nThe answer is 4.");

        let mut sp = ReasoningSplitter::for_format(ChatTemplateFormat::Qwen4, true);
        let mut s_rc = String::new();
        let mut s_c = String::new();
        for ch in raw_gen.chars() {
            let mut b = [0u8; 4];
            for p in sp.push(ch.encode_utf8(&mut b)) {
                match p {
                    ReasoningPiece::Reasoning(t) => s_rc.push_str(&t),
                    ReasoningPiece::Content(t) => s_c.push_str(&t),
                }
            }
        }
        for p in sp.finish() {
            match p {
                ReasoningPiece::Reasoning(t) => s_rc.push_str(&t),
                ReasoningPiece::Content(t) => s_c.push_str(&t),
            }
        }
        assert_eq!(s_rc, "I mentioned <tool_call> and <think> here.\n");
        assert_eq!(s_c, "\n\nThe answer is 4.");
    }

    #[test]
    fn hy4_flash_prompt_tools_and_reasoning_parity() {
        let mut h1 = ChatMessage::assistant("42");
        h1.reasoning_content = Some("compute 6*7".to_owned());
        let messages = vec![
            ChatMessage::system("Helpful math bot."),
            ChatMessage::user("6*7?"),
            h1,
            ChatMessage::user("Next?"),
        ];
        let opts = ChatTemplateOptions::for_format(ChatTemplateFormat::HyV4Flash);
        let prompt = render_chat(&messages, &opts).expect("hy4 default");
        assert_eq!(
            prompt,
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>Helpful math bot.<｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>6*7?<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>42<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Next?<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
        );

        let mut no_think = opts.clone();
        no_think.reasoning_effort = Some("no_think".to_owned());
        let prompt_nt = render_chat(&messages, &no_think).expect("hy4 no_think");
        assert!(prompt_nt.contains(
            "<｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜>"
        ));
        assert!(prompt_nt.ends_with("<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>"));

        let raw_gen = "step A\n</think:opensource>Final: 99<tool_calls:opensource><tool_call:opensource>calc<arg_key:opensource>x</arg_key:opensource><arg_value:opensource>99</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let (rc, rest) =
            split_reasoning_content_for_format(ChatTemplateFormat::HyV4Flash, raw_gen, true);
        assert_eq!(rc.as_deref(), Some("step A\n"));
        let parsed = crate::parse_tool_calls(ChatTemplateFormat::HyV4Flash, &rest);
        assert_eq!(parsed.content, "Final: 99");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "calc");
        assert_eq!(parsed.tool_calls[0].function.arguments, "{\"x\":99}");
    }

    #[test]
    fn multiturn_preserve_thinking_keeps_apc_prefix_invariant_for_deepseek_and_qwen4() {
        let mut turn1_assistant = ChatMessage::assistant("The sum is 42.");
        turn1_assistant.reasoning_content = Some("Compute 6*7=42.".to_owned());

        let turn1_msgs = vec![ChatMessage::user("What is 6*7?")];
        let turn2_msgs = vec![
            ChatMessage::user("What is 6*7?"),
            turn1_assistant.clone(),
            ChatMessage::user("Multiply that by 2."),
        ];

        // 1. DeepSeek-V4.1 with preserve_thinking=true must close historical </think> and make
        // turn 2 a strict prefix extension of turn 1 + generated reasoning/answer + EOS.
        let mut ds_opts = ChatTemplateOptions::thinking(None);
        ds_opts.preserve_thinking = Some(true);
        let ds_t1 = render_chat(&turn1_msgs, &ds_opts).expect("ds turn1");
        let ds_t2 = render_chat(&turn2_msgs, &ds_opts).expect("ds turn2");
        assert!(
            ds_t2.starts_with(&ds_t1),
            "DeepSeek preserve_thinking turn2 must strictly extend turn1 for APC prefix reuse"
        );
        assert!(
            ds_t2.contains("Compute 6*7=42.</think>The sum is 42."),
            "DeepSeek preserve_thinking must close historical </think> before content"
        );
        let ds_t2_segs =
            render_deepseek_segments_with_mm(&turn2_msgs, &ds_opts, None).expect("ds segs");
        let ds_t2_joined: String = ds_t2_segs
            .into_iter()
            .filter_map(|s| match s.kind {
                EncodeSegmentKind::Text { text, .. } => Some(text),
                _ => None,
            })
            .collect();
        assert_eq!(ds_t2_joined, ds_t2);

        // 2. Qwen4 defaults to preserve_thinking=true and maintains strict multi-turn APC prefix.
        let q4_opts = ChatTemplateOptions::for_format(ChatTemplateFormat::Qwen4);
        let q4_t1 = render_chat(&turn1_msgs, &q4_opts).expect("q4 turn1");
        let q4_t2 = render_chat(&turn2_msgs, &q4_opts).expect("q4 turn2");
        assert!(
            q4_t2.starts_with(&q4_t1),
            "Qwen4 default preserve_thinking turn2 must strictly extend turn1 for APC prefix reuse"
        );
    }
}
