//! The forward passes: text, images, video and audio in, pooled embeddings, per-token states and
//! token vectors out, one verb per input form, and calibrated choices over text states.
//!
//! Every verb runs the same tower and keeps whichever surfaces its [`Outputs`] name: one pooled
//! embedding per item, one final-norm state or one token-head vector per token left after
//! truncation, or any mix from one forward. All land in the arena the verb takes, written as the
//! config's `outputs_scalar`.
//!
//! Models are tokenizer-free: text arrives as UTF-8 bytes and every byte is a token. Separate items
//! are gathered into one tape before the call, while a `(data, offsets)` pair reaches the library
//! as it is.
//!
//! File: rust/encode.rs
//! Author: Ash Vardanian
//! Date: October 18, 2026

// The C mirror keeps the C spelling of every name.
#![allow(non_camel_case_types)]

use core::borrow::BorrowMut;
use core::fmt;
use core::ops::{BitOr, BitOrAssign};
use core::ptr;

use crate::model::{Deferrable, ModelVerbs, uform_model_t};
use crate::types::{
    Accepts, Arena, Calling, Completion, Deferring, Exported, Gathered, Handles, Progress, Result, Rows, RowsTape,
    Scalar, Status, Tape, TapeView, fail, lower_progress, output_slot, uform_arena_t, uform_completion_t,
    uform_executor_t, uform_outcome_t, uform_progress_t, uform_rows_tape_view_t, uform_rows_view_t, uform_scalar_t,
    uform_tape_view_t,
};

// region: Raw Declarations

pub type uform_text_encode_stats_t = TextEncodeStats;
pub type uform_image_encode_stats_t = ImageEncodeStats;
pub type uform_video_encode_stats_t = VideoEncodeStats;
pub type uform_audio_encode_stats_t = AudioEncodeStats;

#[repr(C)]
pub struct uform_text_encode_t {
    pub model: uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub count: usize,
    pub texts: uform_tape_view_t,
    pub embeddings: *mut uform_rows_view_t,
    pub states: *mut uform_rows_tape_view_t,
    pub token_vectors: *mut uform_rows_tape_view_t,
    pub arena: uform_arena_t,
    pub outputs_scalar: uform_scalar_t,
    pub progress: uform_progress_t,
    pub stats: *mut uform_text_encode_stats_t,
}

#[repr(C)]
pub struct uform_image_encode_t {
    pub model: uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub count: usize,
    pub images: uform_tape_view_t,
    pub embeddings: *mut uform_rows_view_t,
    pub states: *mut uform_rows_tape_view_t,
    pub token_vectors: *mut uform_rows_tape_view_t,
    pub arena: uform_arena_t,
    pub outputs_scalar: uform_scalar_t,
    pub progress: uform_progress_t,
    pub stats: *mut uform_image_encode_stats_t,
}

#[repr(C)]
pub struct uform_image_encode_pixels_t {
    pub model: uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub count: usize,
    pub pixels: uform_tape_view_t,
    pub heights: *const u32,
    pub widths: *const u32,
    pub embeddings: *mut uform_rows_view_t,
    pub states: *mut uform_rows_tape_view_t,
    pub token_vectors: *mut uform_rows_tape_view_t,
    pub arena: uform_arena_t,
    pub outputs_scalar: uform_scalar_t,
    pub progress: uform_progress_t,
    pub stats: *mut uform_image_encode_stats_t,
}

#[repr(C)]
pub struct uform_video_encode_t {
    pub model: uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub count: usize,
    pub videos: uform_tape_view_t,
    pub embeddings: *mut uform_rows_view_t,
    pub states: *mut uform_rows_tape_view_t,
    pub token_vectors: *mut uform_rows_tape_view_t,
    pub arena: uform_arena_t,
    pub outputs_scalar: uform_scalar_t,
    pub progress: uform_progress_t,
    pub stats: *mut uform_video_encode_stats_t,
}

#[repr(C)]
pub struct uform_audio_encode_t {
    pub model: uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub count: usize,
    pub recordings: uform_tape_view_t,
    pub embeddings: *mut uform_rows_view_t,
    pub states: *mut uform_rows_tape_view_t,
    pub token_vectors: *mut uform_rows_tape_view_t,
    pub arena: uform_arena_t,
    pub outputs_scalar: uform_scalar_t,
    pub progress: uform_progress_t,
    pub stats: *mut uform_audio_encode_stats_t,
}

#[repr(C)]
pub struct uform_audio_encode_samples_t {
    pub model: uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub count: usize,
    pub samples: uform_tape_view_t,
    pub sample_rate: u32,
    pub embeddings: *mut uform_rows_view_t,
    pub states: *mut uform_rows_tape_view_t,
    pub token_vectors: *mut uform_rows_tape_view_t,
    pub arena: uform_arena_t,
    pub outputs_scalar: uform_scalar_t,
    pub progress: uform_progress_t,
    pub stats: *mut uform_audio_encode_stats_t,
}

#[repr(C)]
pub struct uform_text_choose_t {
    pub model: uform_model_t,
    pub executor: uform_executor_t,
    pub outcome: *mut uform_outcome_t,
    pub completion: uform_completion_t,
    pub count: usize,
    pub texts: uform_tape_view_t,
    pub choices: uform_tape_view_t,
    pub temperature_groups: *const u32,
    pub probabilities: *mut uform_tape_view_t,
    pub arena: uform_arena_t,
    pub progress: uform_progress_t,
    pub stats: *mut uform_text_encode_stats_t,
}

unsafe extern "C" {
    pub fn uform_text_encode(arguments: *mut uform_text_encode_t);
    pub fn uform_text_choose(arguments: *mut uform_text_choose_t);
    pub fn uform_image_encode(arguments: *mut uform_image_encode_t);
    pub fn uform_image_encode_pixels(arguments: *mut uform_image_encode_pixels_t);
    pub fn uform_video_encode(arguments: *mut uform_video_encode_t);
    pub fn uform_audio_encode(arguments: *mut uform_audio_encode_t);
    pub fn uform_audio_encode_samples(arguments: *mut uform_audio_encode_samples_t);
}

// endregion: Raw Declarations

// region: Outputs

/// The surfaces an encode verb keeps from its one forward, named after the C fields they fill;
/// [`Outputs::default`] keeps the embeddings alone.
///
/// Rust-only; decides which of the C `embeddings`, `states` and `token_vectors` pointers
/// a verb passes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Outputs(u32);

impl Outputs {
    /// One pooled embedding per item, past the attention pool and the projection head.
    pub const EMBEDDINGS: Outputs = Outputs(1);
    /// One final-norm state per token left after truncation.
    pub const STATES: Outputs = Outputs(2);
    /// One unit vector of the token head per token left after truncation, the surface
    /// late-interaction rerankers score; a model without a token head fails the call with
    /// [`Status::Unsupported`].
    pub const TOKEN_VECTORS: Outputs = Outputs(4);

    /// Whether every surface `other` names is kept.
    pub const fn contains(self, other: Outputs) -> bool {
        self.0 & other.0 == other.0
    }
}

impl Default for Outputs {
    fn default() -> Self {
        Outputs::EMBEDDINGS
    }
}

impl BitOr for Outputs {
    type Output = Outputs;
    fn bitor(self, other: Outputs) -> Outputs {
        Outputs(self.0 | other.0)
    }
}

impl BitOrAssign for Outputs {
    fn bitor_assign(&mut self, other: Outputs) {
        self.0 |= other.0
    }
}

impl fmt::Debug for Outputs {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = [
            (Outputs::EMBEDDINGS, "EMBEDDINGS"),
            (Outputs::STATES, "STATES"),
            (Outputs::TOKEN_VECTORS, "TOKEN_VECTORS"),
        ];
        let mut kept = names.iter().filter(|(flag, _)| self.contains(*flag)).map(|(_, name)| *name);
        formatter.write_str(kept.next().unwrap_or("NONE"))?;
        kept.try_for_each(|name| write!(formatter, " | {name}"))
    }
}

/// What an encode verb wrote into its arena: the surfaces its [`Outputs`] named.
///
/// Rust-only.
pub struct Encoded<'arena> {
    /// One pooled embedding of the model's dimensions per item, without normalization.
    pub embeddings: Option<Rows<'arena>>,
    /// One final-norm state per token left after truncation, item by item.
    pub states: Option<RowsTape<'arena>>,
    /// One unit vector of the model's token width per token left after truncation, the prefix
    /// included, item by item.
    pub token_vectors: Option<RowsTape<'arena>>,
}

/// The output views a verb owns and the library fills, and which of them it asked for.
struct Surfaces {
    outputs: Outputs,
    embeddings: Exported<uform_rows_view_t>,
    states: Exported<uform_rows_tape_view_t>,
    token_vectors: Exported<uform_rows_tape_view_t>,
    count: usize,
}

/// The C `embeddings`, `states` and `token_vectors` pointers of one call, null where skipped.
struct SurfacePointers {
    embeddings: *mut uform_rows_view_t,
    states: *mut uform_rows_tape_view_t,
    token_vectors: *mut uform_rows_tape_view_t,
}

impl Surfaces {
    fn of(outputs: Outputs) -> Self {
        Surfaces {
            outputs,
            embeddings: Exported::default(),
            states: Exported::default(),
            token_vectors: Exported::default(),
            count: 0,
        }
    }

    /// The output pointers for a call over `count` items.
    fn pointers(&mut self, count: usize) -> SurfacePointers {
        self.count = count;
        let outputs = self.outputs;
        fn kept<View>(kept: bool, view: &mut View) -> *mut View {
            match kept {
                true => ptr::from_mut(view),
                false => ptr::null_mut(),
            }
        }
        SurfacePointers {
            embeddings: kept(outputs.contains(Outputs::EMBEDDINGS), &mut self.embeddings.0),
            states: kept(outputs.contains(Outputs::STATES), &mut self.states.0),
            token_vectors: kept(outputs.contains(Outputs::TOKEN_VECTORS), &mut self.token_vectors.0),
        }
    }

    fn finish<'arena>(self, arena: &'arena Arena<'arena>) -> Encoded<'arena> {
        Encoded {
            embeddings: self.outputs.contains(Outputs::EMBEDDINGS).then_some(Rows {
                arena,
                view: self.embeddings,
                count: self.count,
            }),
            states: self.outputs.contains(Outputs::STATES).then_some(RowsTape {
                arena,
                view: self.states,
                count: self.count,
            }),
            token_vectors: self.outputs.contains(Outputs::TOKEN_VECTORS).then_some(RowsTape {
                arena,
                view: self.token_vectors,
                count: self.count,
            }),
        }
    }
}

// endregion: Outputs

// region: Configs

/// What a text call reports beside its outputs, overwritten by the call.
///
/// Mirrors `uform_text_encode_stats_t`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
#[non_exhaustive]
pub struct TextEncodeStats {
    /// Items cut at the model's context.
    pub truncated: usize,
    /// Tokens the call encoded, after truncation.
    pub tokens: usize,
}

/// What an image call reports beside its outputs, overwritten by the call.
///
/// Mirrors `uform_image_encode_stats_t`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
#[non_exhaustive]
pub struct ImageEncodeStats {
    /// Items whose patch grid was cut at the model's context.
    pub truncated: usize,
    /// Patches the call encoded, after truncation.
    pub tokens: usize,
}

/// What a video call reports beside its outputs, overwritten by the call.
///
/// Mirrors `uform_video_encode_stats_t`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
#[non_exhaustive]
pub struct VideoEncodeStats {
    /// Items cut at the model's context in tubes.
    pub truncated: usize,
    /// Tubes the call encoded, after truncation.
    pub tokens: usize,
}

/// What an audio call reports beside its outputs, overwritten by the call.
///
/// Mirrors `uform_audio_encode_stats_t`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
#[non_exhaustive]
pub struct AudioEncodeStats {
    /// Items cut at the model's context in frames.
    pub truncated: usize,
    /// Frames the call encoded, after truncation.
    pub tokens: usize,
}

/// The scalar and the knobs of [`EncodeVerbs::text_encode`]; a bare [`Scalar`] is the whole config.
///
/// A blocking call uses the caller's handler and stats only during the call; a deferred one holds
/// its handler for `'static` and owns its stats, which
/// [`Deferred::wait_with_inputs`](crate::Deferred::wait_with_inputs) hands back.
///
/// Mirrors `uform_text_encode_t`.
pub struct TextEncodeConfig<'config, Stats> {
    /// The scalar type every output lands as.
    pub outputs_scalar: Scalar,
    /// Reports the items encoded and stops wherever it says to; a stopped call reports
    /// [`Status::Cancelled`] and leaves no outputs.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the truncation report lands, overwritten by the call.
    pub stats: Option<Stats>,
}

impl<'config> From<Scalar> for TextEncodeConfig<'config, &'config mut TextEncodeStats> {
    fn from(outputs_scalar: Scalar) -> Self {
        TextEncodeConfig { outputs_scalar, progress: None, progress_steps: 0, stats: None }
    }
}

/// The scalar and the knobs of [`EncodeVerbs::image_encode`]; a bare [`Scalar`] is
/// the whole config.
///
/// A blocking call uses the caller's handler and stats only during the call; a deferred one holds
/// its handler for `'static` and owns its stats, which
/// [`Deferred::wait_with_inputs`](crate::Deferred::wait_with_inputs) hands back.
///
/// Mirrors `uform_image_encode_t`.
pub struct ImageEncodeConfig<'config, Stats> {
    /// The scalar type every output lands as.
    pub outputs_scalar: Scalar,
    /// Reports the items encoded and stops wherever it says to.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the truncation report lands, overwritten by the call.
    pub stats: Option<Stats>,
}

impl<'config> From<Scalar> for ImageEncodeConfig<'config, &'config mut ImageEncodeStats> {
    fn from(outputs_scalar: Scalar) -> Self {
        ImageEncodeConfig { outputs_scalar, progress: None, progress_steps: 0, stats: None }
    }
}

/// The scalar and the knobs of [`EncodeVerbs::image_encode_pixels`]; a bare [`Scalar`] is
/// the whole config.
///
/// A blocking call uses the caller's handler and stats only during the call; a deferred one holds
/// its handler for `'static` and owns its stats, which
/// [`Deferred::wait_with_inputs`](crate::Deferred::wait_with_inputs) hands back.
///
/// Mirrors `uform_image_encode_pixels_t`.
pub struct ImageEncodePixelsConfig<'config, Stats> {
    /// The scalar type every output lands as.
    pub outputs_scalar: Scalar,
    /// Reports the items encoded and stops wherever it says to.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the truncation report lands, overwritten by the call.
    pub stats: Option<Stats>,
}

impl<'config> From<Scalar> for ImageEncodePixelsConfig<'config, &'config mut ImageEncodeStats> {
    fn from(outputs_scalar: Scalar) -> Self {
        ImageEncodePixelsConfig { outputs_scalar, progress: None, progress_steps: 0, stats: None }
    }
}

/// The scalar and the knobs of [`EncodeVerbs::video_encode`]; a bare [`Scalar`] is
/// the whole config.
///
/// A blocking call uses the caller's handler and stats only during the call; a deferred one holds
/// its handler for `'static` and owns its stats, which
/// [`Deferred::wait_with_inputs`](crate::Deferred::wait_with_inputs) hands back.
///
/// Mirrors `uform_video_encode_t`.
pub struct VideoEncodeConfig<'config, Stats> {
    /// The scalar type every output lands as.
    pub outputs_scalar: Scalar,
    /// Reports the items encoded and stops wherever it says to.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the truncation report lands, overwritten by the call.
    pub stats: Option<Stats>,
}

impl<'config> From<Scalar> for VideoEncodeConfig<'config, &'config mut VideoEncodeStats> {
    fn from(outputs_scalar: Scalar) -> Self {
        VideoEncodeConfig { outputs_scalar, progress: None, progress_steps: 0, stats: None }
    }
}

/// The scalar and the knobs of [`EncodeVerbs::audio_encode`]; a bare [`Scalar`] is
/// the whole config.
///
/// A blocking call uses the caller's handler and stats only during the call; a deferred one holds
/// its handler for `'static` and owns its stats, which
/// [`Deferred::wait_with_inputs`](crate::Deferred::wait_with_inputs) hands back.
///
/// Mirrors `uform_audio_encode_t`.
pub struct AudioEncodeConfig<'config, Stats> {
    /// The scalar type every output lands as.
    pub outputs_scalar: Scalar,
    /// Reports the items encoded and stops wherever it says to.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the truncation report lands, overwritten by the call.
    pub stats: Option<Stats>,
}

impl<'config> From<Scalar> for AudioEncodeConfig<'config, &'config mut AudioEncodeStats> {
    fn from(outputs_scalar: Scalar) -> Self {
        AudioEncodeConfig { outputs_scalar, progress: None, progress_steps: 0, stats: None }
    }
}

/// The scalar and the knobs of [`EncodeVerbs::audio_encode_samples`]; a bare [`Scalar`] is
/// the whole config.
///
/// A blocking call uses the caller's handler and stats only during the call; a deferred one holds
/// its handler for `'static` and owns its stats, which
/// [`Deferred::wait_with_inputs`](crate::Deferred::wait_with_inputs) hands back.
///
/// Mirrors `uform_audio_encode_samples_t`.
pub struct AudioEncodeSamplesConfig<'config, Stats> {
    /// The scalar type every output lands as.
    pub outputs_scalar: Scalar,
    /// Reports the items encoded and stops wherever it says to.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the truncation report lands, overwritten by the call.
    pub stats: Option<Stats>,
}

impl<'config> From<Scalar> for AudioEncodeSamplesConfig<'config, &'config mut AudioEncodeStats> {
    fn from(outputs_scalar: Scalar) -> Self {
        AudioEncodeSamplesConfig { outputs_scalar, progress: None, progress_steps: 0, stats: None }
    }
}

/// The question types and the knobs of [`EncodeVerbs::text_choose`]; [`TextChooseConfig::default`]
/// puts every item in group zero.
///
/// A blocking call uses the caller's handler and stats only during the call; a deferred one holds
/// its handler for `'static` and owns its stats, which
/// [`Deferred::wait_with_inputs`](crate::Deferred::wait_with_inputs) hands back.
///
/// Mirrors `uform_text_choose_t`.
pub struct TextChooseConfig<'config, Stats = &'config mut TextEncodeStats> {
    /// The question type of each item, below the model's `choice_temperature_groups`; empty puts
    /// every item in group zero.
    pub temperature_groups: &'config [u32],
    /// Reports the items scored and stops wherever it says to; a stopped call reports
    /// [`Status::Cancelled`] and leaves no outputs.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the truncation report lands, overwritten by the call.
    pub stats: Option<Stats>,
}

impl Default for TextChooseConfig<'_> {
    fn default() -> Self {
        TextChooseConfig { temperature_groups: &[], progress: None, progress_steps: 0, stats: None }
    }
}

impl<Stats: 'static> Accepts<TextEncodeConfig<'static, Stats>> for Deferring {}
impl<Stats: 'static> Accepts<TextChooseConfig<'static, Stats>> for Deferring {}
impl<Stats: 'static> Accepts<ImageEncodeConfig<'static, Stats>> for Deferring {}
impl<Stats: 'static> Accepts<ImageEncodePixelsConfig<'static, Stats>> for Deferring {}
impl<Stats: 'static> Accepts<VideoEncodeConfig<'static, Stats>> for Deferring {}
impl<Stats: 'static> Accepts<AudioEncodeConfig<'static, Stats>> for Deferring {}
impl<Stats: 'static> Accepts<AudioEncodeSamplesConfig<'static, Stats>> for Deferring {}

// endregion: Configs

// region: Verbs

/// Every encode verb, written once for every receiver: `&Model` blocks on the calling thread, and
/// the [`On`](crate::On) that [`Model::on`](crate::Model::on) or
/// [`Model::deferred`](crate::Model::deferred) makes runs on an executor.
///
/// Every verb takes its inputs, the [`Outputs`] to keep, a config every bare [`Scalar`]
/// converts into, and last the [`Arena`] its [`Encoded`] result refers to. A blocking receiver
/// answers what the call produced; a deferring one answers a [`Deferred`](crate::Deferred) and
/// takes owned inputs.
///
/// Rust-only; implemented for every receiver of [`ModelVerbs`].
pub trait EncodeVerbs<'model>: ModelVerbs<'model> {
    /// Encodes UTF-8 texts through one forward, a token per byte.
    ///
    /// Calls `uform_text_encode`.
    fn text_encode<'config, 'arena, Texts: TapeView<u8>, Stats: BorrowMut<TextEncodeStats>>(
        self,
        texts: Texts,
        outputs: Outputs,
        config: impl Into<TextEncodeConfig<'config, Stats>>,
        arena: &'arena mut Arena<'_>,
    ) -> Deferrable<'model, Self, TextEncode<'config, 'arena, Texts, Stats>>
    where
        Self::Completion: Accepts<Texts> + Accepts<TextEncodeConfig<'config, Stats>>,
    {
        <Self::Completion as Completion>::answer(TextEncode {
            handles: self.handles(),
            texts,
            gathered: Gathered::default(),
            surfaces: Surfaces::of(outputs),
            config: config.into(),
            arena,
        })
    }

    /// Scores each item's legal choices through one forward: `texts` are UTF-8 states, each ending
    /// where its choice goes, and `choices` holds each item's legal bytes, one choice per byte.
    /// Answers one probability per choice in `choices` order, a softmax over the item's choices
    /// alone at its question type's calibrated inverse temperature.
    ///
    /// A state longer than the model's context loses its head, never its end, and a model without
    /// the byte decoder fails the call with [`Status::Unsupported`].
    ///
    /// Calls `uform_text_choose`.
    fn text_choose<'config, 'arena, Texts: TapeView<u8>, Choices: TapeView<u8>, Stats: BorrowMut<TextEncodeStats>>(
        self,
        texts: Texts,
        choices: Choices,
        config: impl Into<TextChooseConfig<'config, Stats>>,
        arena: &'arena mut Arena<'_>,
    ) -> Deferrable<'model, Self, TextChoose<'config, 'arena, Texts, Choices, Stats>>
    where
        Self::Completion: Accepts<Texts> + Accepts<Choices> + Accepts<TextChooseConfig<'config, Stats>>,
    {
        <Self::Completion as Completion>::answer(TextChoose {
            handles: self.handles(),
            texts,
            choices,
            gathered_texts: Gathered::default(),
            gathered_choices: Gathered::default(),
            probabilities: Exported::default(),
            count: 0,
            config: config.into(),
            arena,
        })
    }

    /// Decodes and encodes JPEG, PNG or WebP files; an undecodable file fails the call with
    /// [`Status::Malformed`].
    ///
    /// Calls `uform_image_encode`.
    fn image_encode<'config, 'arena, Images: TapeView<u8>, Stats: BorrowMut<ImageEncodeStats>>(
        self,
        images: Images,
        outputs: Outputs,
        config: impl Into<ImageEncodeConfig<'config, Stats>>,
        arena: &'arena mut Arena<'_>,
    ) -> Deferrable<'model, Self, ImageEncode<'config, 'arena, Images, Stats>>
    where
        Self::Completion: Accepts<Images> + Accepts<ImageEncodeConfig<'config, Stats>>,
    {
        <Self::Completion as Completion>::answer(ImageEncode {
            handles: self.handles(),
            images,
            gathered: Gathered::default(),
            surfaces: Surfaces::of(outputs),
            config: config.into(),
            arena,
        })
    }

    /// Encodes decoded images of interleaved 8-bit RGB, item `i` holding `heights[i]` rows of
    /// `widths[i]` pixels; an item of another length fails with [`Status::ShapeMismatch`].
    ///
    /// Calls `uform_image_encode_pixels`.
    fn image_encode_pixels<
        'config,
        'arena,
        Pixels: TapeView<u8>,
        Heights: AsRef<[u32]>,
        Widths: AsRef<[u32]>,
        Stats: BorrowMut<ImageEncodeStats>,
    >(
        self,
        pixels: Pixels,
        heights: Heights,
        widths: Widths,
        outputs: Outputs,
        config: impl Into<ImageEncodePixelsConfig<'config, Stats>>,
        arena: &'arena mut Arena<'_>,
    ) -> Deferrable<'model, Self, ImageEncodePixels<'config, 'arena, Pixels, Heights, Widths, Stats>>
    where
        Self::Completion:
            Accepts<Pixels> + Accepts<Heights> + Accepts<Widths> + Accepts<ImageEncodePixelsConfig<'config, Stats>>,
    {
        <Self::Completion as Completion>::answer(ImageEncodePixels {
            handles: self.handles(),
            pixels,
            heights,
            widths,
            gathered: Gathered::default(),
            surfaces: Surfaces::of(outputs),
            config: config.into(),
            arena,
        })
    }

    /// Decodes and encodes MP4 or WebM clips.
    ///
    /// Calls `uform_video_encode`.
    fn video_encode<'config, 'arena, Videos: TapeView<u8>, Stats: BorrowMut<VideoEncodeStats>>(
        self,
        videos: Videos,
        outputs: Outputs,
        config: impl Into<VideoEncodeConfig<'config, Stats>>,
        arena: &'arena mut Arena<'_>,
    ) -> Deferrable<'model, Self, VideoEncode<'config, 'arena, Videos, Stats>>
    where
        Self::Completion: Accepts<Videos> + Accepts<VideoEncodeConfig<'config, Stats>>,
    {
        <Self::Completion as Completion>::answer(VideoEncode {
            handles: self.handles(),
            videos,
            gathered: Gathered::default(),
            surfaces: Surfaces::of(outputs),
            config: config.into(),
            arena,
        })
    }

    /// Decodes and encodes WAV, FLAC, MP3 or Opus recordings, resampled to mono.
    ///
    /// Calls `uform_audio_encode`.
    fn audio_encode<'config, 'arena, Recordings: TapeView<u8>, Stats: BorrowMut<AudioEncodeStats>>(
        self,
        recordings: Recordings,
        outputs: Outputs,
        config: impl Into<AudioEncodeConfig<'config, Stats>>,
        arena: &'arena mut Arena<'_>,
    ) -> Deferrable<'model, Self, AudioEncode<'config, 'arena, Recordings, Stats>>
    where
        Self::Completion: Accepts<Recordings> + Accepts<AudioEncodeConfig<'config, Stats>>,
    {
        <Self::Completion as Completion>::answer(AudioEncode {
            handles: self.handles(),
            recordings,
            gathered: Gathered::default(),
            surfaces: Surfaces::of(outputs),
            config: config.into(),
            arena,
        })
    }

    /// Encodes decoded mono recordings sharing one `sample_rate`, resampled to the model's rate
    /// where it differs.
    ///
    /// Calls `uform_audio_encode_samples`.
    fn audio_encode_samples<'config, 'arena, Samples: TapeView<f32>, Stats: BorrowMut<AudioEncodeStats>>(
        self,
        samples: Samples,
        sample_rate: u32,
        outputs: Outputs,
        config: impl Into<AudioEncodeSamplesConfig<'config, Stats>>,
        arena: &'arena mut Arena<'_>,
    ) -> Deferrable<'model, Self, AudioEncodeSamples<'config, 'arena, Samples, Stats>>
    where
        Self::Completion: Accepts<Samples> + Accepts<AudioEncodeSamplesConfig<'config, Stats>>,
    {
        <Self::Completion as Completion>::answer(AudioEncodeSamples {
            handles: self.handles(),
            samples,
            sample_rate,
            gathered: Gathered::default(),
            surfaces: Surfaces::of(outputs),
            config: config.into(),
            arena,
        })
    }
}

impl<'model, Receiver: ModelVerbs<'model>> EncodeVerbs<'model> for Receiver {}

// endregion: Verbs

// region: Calls

/// A text forward; see [`EncodeVerbs::text_encode`].
///
/// Calls `uform_text_encode`.
pub struct TextEncode<'config, 'arena, Texts, Stats> {
    handles: Handles,
    texts: Texts,
    gathered: Gathered<u8>,
    surfaces: Surfaces,
    config: TextEncodeConfig<'config, Stats>,
    arena: &'arena Arena<'arena>,
}

impl<'config, 'arena, Texts: TapeView<u8>, Stats: BorrowMut<TextEncodeStats>> Calling
    for TextEncode<'config, 'arena, Texts, Stats>
{
    type Arguments = uform_text_encode_t;
    type Output = Encoded<'arena>;
    type Inputs = (Texts, TextEncodeConfig<'config, Stats>);

    fn arguments(&mut self, outcome: *mut uform_outcome_t, completion: uform_completion_t) -> Result<Self::Arguments> {
        let batch = self.texts.tape(&mut self.gathered)?;
        let pointers = self.surfaces.pointers(batch.count);
        let progress = lower_progress(&self.config.progress, self.config.progress_steps);
        Ok(uform_text_encode_t {
            model: self.handles.handle,
            executor: self.handles.executor,
            outcome,
            completion,
            count: batch.count,
            texts: batch.tape,
            embeddings: pointers.embeddings,
            states: pointers.states,
            token_vectors: pointers.token_vectors,
            arena: self.arena.handle,
            outputs_scalar: self.config.outputs_scalar as uform_scalar_t,
            progress,
            stats: output_slot(&mut self.config.stats),
        })
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { uform_text_encode(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Encoded<'arena>>, Self::Inputs) {
        let TextEncode { texts, surfaces, config, arena, .. } = self;
        (status.map(|()| surfaces.finish(arena)), (texts, config))
    }
}

/// A text forward scoring each item's legal choices; see [`EncodeVerbs::text_choose`].
///
/// Calls `uform_text_choose`.
pub struct TextChoose<'config, 'arena, Texts, Choices, Stats> {
    handles: Handles,
    texts: Texts,
    choices: Choices,
    gathered_texts: Gathered<u8>,
    gathered_choices: Gathered<u8>,
    probabilities: Exported<uform_tape_view_t>,
    count: usize,
    config: TextChooseConfig<'config, Stats>,
    arena: &'arena Arena<'arena>,
}

impl<'config, 'arena, Texts: TapeView<u8>, Choices: TapeView<u8>, Stats: BorrowMut<TextEncodeStats>> Calling
    for TextChoose<'config, 'arena, Texts, Choices, Stats>
{
    type Arguments = uform_text_choose_t;
    type Output = Tape<'arena>;
    type Inputs = (Texts, Choices, TextChooseConfig<'config, Stats>);

    fn arguments(&mut self, outcome: *mut uform_outcome_t, completion: uform_completion_t) -> Result<Self::Arguments> {
        let texts = self.texts.tape(&mut self.gathered_texts)?;
        let choices = self.choices.tape(&mut self.gathered_choices)?;
        let groups = self.config.temperature_groups;
        if choices.count != texts.count || (!groups.is_empty() && groups.len() != texts.count) {
            return Err(fail(Status::ShapeMismatch, "every item needs its choices and, if any, one group"));
        }
        self.count = texts.count;
        let progress = lower_progress(&self.config.progress, self.config.progress_steps);
        Ok(uform_text_choose_t {
            model: self.handles.handle,
            executor: self.handles.executor,
            outcome,
            completion,
            count: texts.count,
            texts: texts.tape,
            choices: choices.tape,
            temperature_groups: match groups.is_empty() {
                true => ptr::null(),
                false => groups.as_ptr(),
            },
            probabilities: ptr::from_mut(&mut self.probabilities.0),
            arena: self.arena.handle,
            progress,
            stats: output_slot(&mut self.config.stats),
        })
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { uform_text_choose(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Tape<'arena>>, Self::Inputs) {
        let TextChoose { texts, choices, probabilities, count, config, arena, .. } = self;
        let tape = status.map(|()| Tape { arena, view: probabilities, count });
        (tape, (texts, choices, config))
    }
}

/// An image forward over encoded files; see [`EncodeVerbs::image_encode`].
///
/// Calls `uform_image_encode`.
pub struct ImageEncode<'config, 'arena, Images, Stats> {
    handles: Handles,
    images: Images,
    gathered: Gathered<u8>,
    surfaces: Surfaces,
    config: ImageEncodeConfig<'config, Stats>,
    arena: &'arena Arena<'arena>,
}

impl<'config, 'arena, Images: TapeView<u8>, Stats: BorrowMut<ImageEncodeStats>> Calling
    for ImageEncode<'config, 'arena, Images, Stats>
{
    type Arguments = uform_image_encode_t;
    type Output = Encoded<'arena>;
    type Inputs = (Images, ImageEncodeConfig<'config, Stats>);

    fn arguments(&mut self, outcome: *mut uform_outcome_t, completion: uform_completion_t) -> Result<Self::Arguments> {
        let batch = self.images.tape(&mut self.gathered)?;
        let pointers = self.surfaces.pointers(batch.count);
        let progress = lower_progress(&self.config.progress, self.config.progress_steps);
        Ok(uform_image_encode_t {
            model: self.handles.handle,
            executor: self.handles.executor,
            outcome,
            completion,
            count: batch.count,
            images: batch.tape,
            embeddings: pointers.embeddings,
            states: pointers.states,
            token_vectors: pointers.token_vectors,
            arena: self.arena.handle,
            outputs_scalar: self.config.outputs_scalar as uform_scalar_t,
            progress,
            stats: output_slot(&mut self.config.stats),
        })
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { uform_image_encode(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Encoded<'arena>>, Self::Inputs) {
        let ImageEncode { images, surfaces, config, arena, .. } = self;
        (status.map(|()| surfaces.finish(arena)), (images, config))
    }
}

/// An image forward over decoded pixels; see [`EncodeVerbs::image_encode_pixels`].
///
/// Calls `uform_image_encode_pixels`.
pub struct ImageEncodePixels<'config, 'arena, Pixels, Heights, Widths, Stats> {
    handles: Handles,
    pixels: Pixels,
    heights: Heights,
    widths: Widths,
    gathered: Gathered<u8>,
    surfaces: Surfaces,
    config: ImageEncodePixelsConfig<'config, Stats>,
    arena: &'arena Arena<'arena>,
}

impl<
    'config,
    'arena,
    Pixels: TapeView<u8>,
    Heights: AsRef<[u32]>,
    Widths: AsRef<[u32]>,
    Stats: BorrowMut<ImageEncodeStats>,
> Calling for ImageEncodePixels<'config, 'arena, Pixels, Heights, Widths, Stats>
{
    type Arguments = uform_image_encode_pixels_t;
    type Output = Encoded<'arena>;
    type Inputs = (Pixels, Heights, Widths, ImageEncodePixelsConfig<'config, Stats>);

    fn arguments(&mut self, outcome: *mut uform_outcome_t, completion: uform_completion_t) -> Result<Self::Arguments> {
        let batch = self.pixels.tape(&mut self.gathered)?;
        let (heights, widths) = (self.heights.as_ref(), self.widths.as_ref());
        if heights.len() != batch.count || widths.len() != batch.count {
            return Err(fail(Status::ShapeMismatch, "every item needs one height and one width"));
        }
        let pointers = self.surfaces.pointers(batch.count);
        let progress = lower_progress(&self.config.progress, self.config.progress_steps);
        Ok(uform_image_encode_pixels_t {
            model: self.handles.handle,
            executor: self.handles.executor,
            outcome,
            completion,
            count: batch.count,
            pixels: batch.tape,
            heights: heights.as_ptr(),
            widths: widths.as_ptr(),
            embeddings: pointers.embeddings,
            states: pointers.states,
            token_vectors: pointers.token_vectors,
            arena: self.arena.handle,
            outputs_scalar: self.config.outputs_scalar as uform_scalar_t,
            progress,
            stats: output_slot(&mut self.config.stats),
        })
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { uform_image_encode_pixels(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Encoded<'arena>>, Self::Inputs) {
        let ImageEncodePixels { pixels, heights, widths, surfaces, config, arena, .. } = self;
        (status.map(|()| surfaces.finish(arena)), (pixels, heights, widths, config))
    }
}

/// A video forward over encoded clips; see [`EncodeVerbs::video_encode`].
///
/// Calls `uform_video_encode`.
pub struct VideoEncode<'config, 'arena, Videos, Stats> {
    handles: Handles,
    videos: Videos,
    gathered: Gathered<u8>,
    surfaces: Surfaces,
    config: VideoEncodeConfig<'config, Stats>,
    arena: &'arena Arena<'arena>,
}

impl<'config, 'arena, Videos: TapeView<u8>, Stats: BorrowMut<VideoEncodeStats>> Calling
    for VideoEncode<'config, 'arena, Videos, Stats>
{
    type Arguments = uform_video_encode_t;
    type Output = Encoded<'arena>;
    type Inputs = (Videos, VideoEncodeConfig<'config, Stats>);

    fn arguments(&mut self, outcome: *mut uform_outcome_t, completion: uform_completion_t) -> Result<Self::Arguments> {
        let batch = self.videos.tape(&mut self.gathered)?;
        let pointers = self.surfaces.pointers(batch.count);
        let progress = lower_progress(&self.config.progress, self.config.progress_steps);
        Ok(uform_video_encode_t {
            model: self.handles.handle,
            executor: self.handles.executor,
            outcome,
            completion,
            count: batch.count,
            videos: batch.tape,
            embeddings: pointers.embeddings,
            states: pointers.states,
            token_vectors: pointers.token_vectors,
            arena: self.arena.handle,
            outputs_scalar: self.config.outputs_scalar as uform_scalar_t,
            progress,
            stats: output_slot(&mut self.config.stats),
        })
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { uform_video_encode(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Encoded<'arena>>, Self::Inputs) {
        let VideoEncode { videos, surfaces, config, arena, .. } = self;
        (status.map(|()| surfaces.finish(arena)), (videos, config))
    }
}

/// An audio forward over encoded recordings; see [`EncodeVerbs::audio_encode`].
///
/// Calls `uform_audio_encode`.
pub struct AudioEncode<'config, 'arena, Recordings, Stats> {
    handles: Handles,
    recordings: Recordings,
    gathered: Gathered<u8>,
    surfaces: Surfaces,
    config: AudioEncodeConfig<'config, Stats>,
    arena: &'arena Arena<'arena>,
}

impl<'config, 'arena, Recordings: TapeView<u8>, Stats: BorrowMut<AudioEncodeStats>> Calling
    for AudioEncode<'config, 'arena, Recordings, Stats>
{
    type Arguments = uform_audio_encode_t;
    type Output = Encoded<'arena>;
    type Inputs = (Recordings, AudioEncodeConfig<'config, Stats>);

    fn arguments(&mut self, outcome: *mut uform_outcome_t, completion: uform_completion_t) -> Result<Self::Arguments> {
        let batch = self.recordings.tape(&mut self.gathered)?;
        let pointers = self.surfaces.pointers(batch.count);
        let progress = lower_progress(&self.config.progress, self.config.progress_steps);
        Ok(uform_audio_encode_t {
            model: self.handles.handle,
            executor: self.handles.executor,
            outcome,
            completion,
            count: batch.count,
            recordings: batch.tape,
            embeddings: pointers.embeddings,
            states: pointers.states,
            token_vectors: pointers.token_vectors,
            arena: self.arena.handle,
            outputs_scalar: self.config.outputs_scalar as uform_scalar_t,
            progress,
            stats: output_slot(&mut self.config.stats),
        })
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { uform_audio_encode(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Encoded<'arena>>, Self::Inputs) {
        let AudioEncode { recordings, surfaces, config, arena, .. } = self;
        (status.map(|()| surfaces.finish(arena)), (recordings, config))
    }
}

/// An audio forward over decoded samples; see [`EncodeVerbs::audio_encode_samples`].
///
/// Calls `uform_audio_encode_samples`.
pub struct AudioEncodeSamples<'config, 'arena, Samples, Stats> {
    handles: Handles,
    samples: Samples,
    sample_rate: u32,
    gathered: Gathered<f32>,
    surfaces: Surfaces,
    config: AudioEncodeSamplesConfig<'config, Stats>,
    arena: &'arena Arena<'arena>,
}

impl<'config, 'arena, Samples: TapeView<f32>, Stats: BorrowMut<AudioEncodeStats>> Calling
    for AudioEncodeSamples<'config, 'arena, Samples, Stats>
{
    type Arguments = uform_audio_encode_samples_t;
    type Output = Encoded<'arena>;
    type Inputs = (Samples, AudioEncodeSamplesConfig<'config, Stats>);

    fn arguments(&mut self, outcome: *mut uform_outcome_t, completion: uform_completion_t) -> Result<Self::Arguments> {
        let batch = self.samples.tape(&mut self.gathered)?;
        let pointers = self.surfaces.pointers(batch.count);
        let progress = lower_progress(&self.config.progress, self.config.progress_steps);
        Ok(uform_audio_encode_samples_t {
            model: self.handles.handle,
            executor: self.handles.executor,
            outcome,
            completion,
            count: batch.count,
            samples: batch.tape,
            sample_rate: self.sample_rate,
            embeddings: pointers.embeddings,
            states: pointers.states,
            token_vectors: pointers.token_vectors,
            arena: self.arena.handle,
            outputs_scalar: self.config.outputs_scalar as uform_scalar_t,
            progress,
            stats: output_slot(&mut self.config.stats),
        })
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { uform_audio_encode_samples(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Encoded<'arena>>, Self::Inputs) {
        let AudioEncodeSamples { samples, surfaces, config, arena, .. } = self;
        (status.map(|()| surfaces.finish(arena)), (samples, config))
    }
}

// endregion: Calls

// region: Tests

#[cfg(test)]
mod tests {
    use core::future::Future;
    use core::ops::ControlFlow;
    use core::pin::pin;
    use core::task::{Context, Poll, Waker};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::model::Model;
    use crate::testing;
    use crate::types::{Executor, Mood};

    /// The shared model in BFloat16, or none in a build leaving bf16 out.
    fn model() -> Option<Model> {
        testing::keeps(crate::types::Scalar::BF16).then(|| Model::load_ram_buffer(&testing::checkpoint()).unwrap())
    }

    /// CRC-32 of `bytes`, as PNG chunks store it.
    fn crc32(bytes: &[u8]) -> u32 {
        !bytes.iter().fold(!0u32, |crc, &byte| {
            (0..8).fold(crc ^ u32::from(byte), |crc, _| (crc >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(crc & 1)))
        })
    }

    /// A valid 8 x 8 RGB PNG of a gradient, its pixels in one stored deflate block.
    fn png() -> Vec<u8> {
        let raw: Vec<u8> = (0..8u32)
            .flat_map(|row| core::iter::once(0).chain((0..24u32).map(move |byte| (row * 32 + byte * 8) as u8)))
            .collect();
        let (low, high) = raw.iter().fold((1u32, 0u32), |(low, high), &byte| {
            let low = (low + u32::from(byte)) % 65521;
            (low, (high + low) % 65521)
        });
        let length = raw.len() as u16;
        let stream = [
            &[0x78, 0x01, 0x01][..],
            &length.to_le_bytes(),
            &(!length).to_le_bytes(),
            &raw,
            &((high << 16) | low).to_be_bytes(),
        ]
        .concat();
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        for (kind, data) in
            [(b"IHDR", &[0, 0, 0, 8, 0, 0, 0, 8, 8, 2, 0, 0, 0][..]), (b"IDAT", &stream), (b"IEND", &[])]
        {
            let body = [&kind[..], data].concat();
            png.extend((data.len() as u32).to_be_bytes());
            png.extend(&body);
            png.extend(crc32(&body).to_be_bytes());
        }
        png
    }

    /// A valid 16 kHz mono 16-bit WAV of a sawtooth.
    fn wav() -> Vec<u8> {
        let samples: Vec<u8> =
            (0..1600i32).flat_map(|sample| (((sample % 64) * 512 - 16384) as i16).to_le_bytes()).collect();
        let format = [1u16, 1].map(u16::to_le_bytes).concat();
        let rates = [16_000u32, 32_000].map(u32::to_le_bytes).concat();
        let framing = [2u16, 16].map(u16::to_le_bytes).concat();
        [
            &b"RIFF"[..],
            &(36 + samples.len() as u32).to_le_bytes(),
            b"WAVEfmt ",
            &16u32.to_le_bytes(),
            &format,
            &rates,
            &framing,
            b"data",
            &(samples.len() as u32).to_le_bytes(),
            &samples,
        ]
        .concat()
    }

    /// The rows an embeddings surface holds, copied out of the arena.
    fn embeddings_of(encoded: &Encoded<'_>) -> Vec<f32> {
        let embeddings = encoded.embeddings.as_ref().expect("no embeddings were kept");
        embeddings.values::<f32>().unwrap().to_vec()
    }

    #[test]
    fn outputs_name_the_surfaces_they_keep() {
        let both = Outputs::EMBEDDINGS | Outputs::STATES;
        assert!(both.contains(Outputs::STATES) && both.contains(Outputs::EMBEDDINGS));
        assert!(!Outputs::STATES.contains(Outputs::EMBEDDINGS));
        assert_eq!(Outputs::default(), Outputs::EMBEDDINGS);
        assert_eq!(format!("{both:?}"), "EMBEDDINGS | STATES");
        assert_eq!(format!("{:?}", Outputs::TOKEN_VECTORS), "TOKEN_VECTORS");
    }

    /// One embedding per item, one state per byte, and the same rows from every receiver.
    #[test]
    fn texts_land_one_embedding_per_item_and_one_state_per_byte() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let dimensions = model.describe().unwrap().dimensions;
        let texts = ["a caption", "", "another, longer caption"];
        let mut arena = Arena::new().unwrap();
        let mut stats = TextEncodeStats::default();
        let config = TextEncodeConfig { stats: Some(&mut stats), ..TextEncodeConfig::from(Scalar::F32) };
        let encoded = model.text_encode(&texts, Outputs::EMBEDDINGS | Outputs::STATES, config, &mut arena).unwrap();

        let embeddings = encoded.embeddings.as_ref().expect("no embeddings");
        assert_eq!((embeddings.count(), embeddings.columns()), (texts.len(), dimensions));
        assert_eq!(embeddings.scalar(), Some(Scalar::F32));
        assert_eq!(embeddings.values::<f32>().unwrap().len(), texts.len() * dimensions);
        assert_eq!(embeddings.as_bytes().unwrap().len(), texts.len() * embeddings.stride());
        assert_eq!(embeddings.values::<f64>().unwrap_err().status, Status::InvalidArgument);

        let states = encoded.states.as_ref().expect("no states");
        assert_eq!(states.offsets().unwrap(), [0, 9, 9, 32]);
        assert_eq!(states.rows().unwrap().count(), 32);
        assert_eq!(states.item(1).unwrap().count(), 0);
        assert_eq!(
            states.item(2).unwrap().values::<f32>().unwrap(),
            &states.rows().unwrap().values::<f32>().unwrap()[9 * dimensions..]
        );
        assert_eq!(states.item(3).err().map(|error| error.status), Some(Status::InvalidArgument));
        let local = embeddings_of(&encoded);
        assert_eq!((stats.truncated, stats.tokens), (0, 32));

        let executor = testing::executor();
        let blocking = model.on(&executor).text_encode(texts, Outputs::EMBEDDINGS, Scalar::F32, &mut arena).unwrap();
        assert_eq!(embeddings_of(&blocking), local);
        let texts: Vec<String> = texts.iter().map(|text| text.to_string()).collect();
        let deferred =
            model.deferred(&executor).text_encode(texts, Outputs::EMBEDDINGS, Scalar::F32, &mut arena).unwrap();
        assert_eq!(embeddings_of(&deferred.wait().unwrap()), local);
    }

    /// Token vectors share the states' offsets and have unit length, or a model without a token
    /// head refuses them.
    #[test]
    fn token_vectors_follow_the_states_or_are_refused() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let token_width = model.describe().unwrap().token_width;
        let mut arena = Arena::new().unwrap();
        let encoded = model.text_encode(
            &["query: uform", "a"],
            Outputs::STATES | Outputs::TOKEN_VECTORS,
            Scalar::F32,
            &mut arena,
        );
        if token_width == 0 {
            assert_eq!(encoded.err().map(|error| error.status), Some(Status::Unsupported));
            return testing::skipped("needs a checkpoint with a token head");
        }
        let encoded = encoded.unwrap();
        let states = encoded.states.expect("no states");
        let vectors = encoded.token_vectors.expect("no token vectors");
        assert_eq!(vectors.offsets().unwrap(), states.offsets().unwrap());
        let rows = vectors.rows().unwrap();
        assert_eq!(rows.columns(), token_width);
        for vector in rows.values::<f32>().unwrap().chunks(token_width) {
            let squares: f32 = vector.iter().map(|value| value * value).sum();
            assert!((0.98..1.02).contains(&squares), "every token vector has unit length");
        }
    }

    /// Each item's probabilities pair with its choices and sum to one, or a model without the byte
    /// decoder refuses them.
    #[test]
    fn choices_sum_to_one_or_are_refused() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let groups = model.describe().unwrap().choice_temperature_groups;
        let mut arena = Arena::new().unwrap();
        let texts = ["keep this candidate?", "expand which neighbour?"];
        let choices = ["yn", "ABCD"];
        let probabilities = model.text_choose(&texts, &choices, TextChooseConfig::default(), &mut arena);
        if groups == 0 {
            assert_eq!(probabilities.err().map(|error| error.status), Some(Status::Unsupported));
            return testing::skipped("needs a checkpoint with a byte decoder");
        }
        let probabilities = probabilities.unwrap();
        assert_eq!(probabilities.offsets().unwrap(), [0, 2, 6]);
        for item in 0..texts.len() {
            let sum: f32 = probabilities.item::<f32>(item).unwrap().iter().sum();
            assert!((0.999..1.001).contains(&sum), "each item's probabilities sum to one");
        }
        let past = TextChooseConfig { temperature_groups: &[0, groups as u32], ..TextChooseConfig::default() };
        let refused = model.text_choose(&texts, &choices, past, &mut arena);
        assert_eq!(refused.err().map(|error| error.status), Some(Status::InvalidArgument));
    }

    #[test]
    fn states_alone_skip_the_embeddings() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let mut arena = Arena::new().unwrap();
        let encoded = model.text_encode(&["uform"], Outputs::STATES, Scalar::BF16, &mut arena).unwrap();
        assert!(encoded.embeddings.is_none());
        let states = encoded.states.expect("no states");
        assert_eq!(states.rows().unwrap().scalar(), Some(Scalar::BF16));
        assert_eq!(states.offsets().unwrap(), [0, 5]);
    }

    /// A `(data, offsets)` tape reaches the library as it is, and lands what the same items
    /// gathered land.
    #[test]
    fn uncopied_tapes_match_gathered_items() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let (mut gathered, mut uncopied) = (Arena::new().unwrap(), Arena::new().unwrap());
        let image = png();
        let items = vec![image.clone(), image.clone()];
        let joined = items.concat();
        let tape = (joined.as_slice(), [0usize, image.len(), 2 * image.len()]);
        let from_items = model.image_encode(&items, Outputs::EMBEDDINGS, Scalar::F32, &mut gathered).unwrap();
        let from_tape = model.image_encode(tape, Outputs::EMBEDDINGS, Scalar::F32, &mut uncopied).unwrap();
        assert_eq!(embeddings_of(&from_items), embeddings_of(&from_tape));

        let past_the_end = (b"first".as_slice(), [0usize, 6]);
        let refusal = model.video_encode(past_the_end, Outputs::EMBEDDINGS, Scalar::F32, &mut uncopied);
        assert_eq!(refusal.err().map(|error| error.status), Some(Status::ShapeMismatch));
    }

    #[test]
    fn texts_past_the_context_are_truncated() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let context = model.describe().unwrap().context;
        let mut stats = TextEncodeStats::default();
        let config = TextEncodeConfig { stats: Some(&mut stats), ..TextEncodeConfig::from(Scalar::F32) };
        let long = "u".repeat(context + 7);
        let mut arena = Arena::new().unwrap();
        let encoded = model.text_encode(&[long.as_str(), "short"], Outputs::STATES, config, &mut arena).unwrap();
        let offsets = encoded.states.expect("no states").offsets().unwrap().to_vec();
        assert_eq!(offsets, [0, context, context + 5]);
        assert_eq!((stats.truncated, stats.tokens), (1, context + 5));
    }

    #[test]
    fn pixels_need_one_height_and_width_per_item() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let mut arena = Arena::new().unwrap();
        let image = vec![0u8; 16 * 8 * 3];
        let encoded = model
            .image_encode_pixels([image.as_slice()], [16u32], [8u32], Outputs::EMBEDDINGS, Scalar::F16, &mut arena)
            .unwrap();
        assert_eq!(encoded.embeddings.map(|rows| rows.count()), Some(1));

        let unpaired =
            model.image_encode_pixels([&image], [16u32, 16], [8u32], Outputs::EMBEDDINGS, Scalar::F16, &mut arena);
        assert_eq!(unpaired.err().map(|error| error.status), Some(Status::ShapeMismatch));
        let misshapen =
            model.image_encode_pixels([&image], [16u32], [9u32], Outputs::EMBEDDINGS, Scalar::F16, &mut arena);
        assert_eq!(misshapen.err().map(|error| error.status), Some(Status::ShapeMismatch));
    }

    #[test]
    fn samples_and_recordings_encode_through_their_own_verbs() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let mut arena = Arena::new().unwrap();
        let samples = vec![vec![0.25f32; 1000], vec![-0.5f32; 10]];
        let mut stats = AudioEncodeStats::default();
        let config =
            AudioEncodeSamplesConfig { stats: Some(&mut stats), ..AudioEncodeSamplesConfig::from(Scalar::F32) };
        let encoded = model.audio_encode_samples(&samples, 16_000, Outputs::EMBEDDINGS, config, &mut arena).unwrap();
        assert_eq!(encoded.embeddings.map(|rows| rows.count()), Some(2));
        assert!(stats.tokens >= 2, "every recording spans a frame");

        let recording = wav();
        let recordings = [recording.as_slice()];
        let encoded = model.audio_encode(recordings, Outputs::EMBEDDINGS, Scalar::F32, &mut arena).unwrap();
        assert_eq!(encoded.embeddings.map(|rows| rows.count()), Some(1));
    }

    #[test]
    fn a_stopping_handler_cancels_the_call() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let mut arena = Arena::new().unwrap();
        let mut stop = |_, _| ControlFlow::Break(());
        let config =
            TextEncodeConfig { progress: Some(Progress::new(&mut stop)), ..TextEncodeConfig::from(Scalar::F32) };
        let stopped = model.text_encode(&["a", "b"], Outputs::EMBEDDINGS, config, &mut arena);
        assert_eq!(stopped.err().map(|error| error.status), Some(Status::Cancelled));
    }

    /// An awaited call stays pending until a poll sees it final, then answers what a blocking one
    /// does, and a poll past that refuses rather than answering twice.
    #[test]
    fn an_awaited_call_answers_once_final() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let executor = testing::executor();
        let mut arena = Arena::new_in(&executor).unwrap();
        let call =
            model.deferred(&executor).text_encode(vec!["uform"], Outputs::EMBEDDINGS, Scalar::F32, &mut arena).unwrap();
        let mut awaited = pin!(call);
        let encoded = testing::block_on(awaited.as_mut());
        let blocking = embeddings_of(
            &model.text_encode(&["uform"], Outputs::EMBEDDINGS, Scalar::F32, &mut Arena::new().unwrap()).unwrap(),
        );
        assert_eq!(embeddings_of(&encoded.unwrap()), blocking);
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(awaited.as_mut().poll(&mut context), Poll::Ready(Err(_))));
    }

    /// While a deferred call holds its executor at a gate in its handler, a blocking call there
    /// fails `Contended` without running. Where the call ran at its first poll, it is final then.
    #[test]
    fn a_held_executor_refuses_other_calls() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let executor = testing::executor();
        let mut arena = Arena::new_in(&executor).unwrap();
        let (reached, opened) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let submitter = std::thread::current().id();
        // A deferred call refers to its handler for as long as it may run, so the gate is leaked.
        let gate = Box::leak(Box::new({
            let (reached, opened) = (reached.clone(), opened.clone());
            move |_: usize, _: usize| {
                // A call run at submission is on the submitter, which could never open it.
                if std::thread::current().id() != submitter {
                    reached.store(true, Ordering::Release);
                    while !opened.load(Ordering::Acquire) {}
                }
                ControlFlow::Continue(())
            }
        }));
        let config = TextEncodeConfig {
            outputs_scalar: Scalar::F32,
            progress: Some(Progress::new(gate)),
            progress_steps: 0,
            stats: None::<TextEncodeStats>,
        };
        let call =
            model.deferred(&executor).text_encode(vec!["uform"], Outputs::EMBEDDINGS, config, &mut arena).unwrap();
        let mut call = pin!(call);
        let mut context = Context::from_waker(Waker::noop());
        let polled = call.as_mut().poll(&mut context);
        if polled.is_pending() {
            while !reached.load(Ordering::Acquire) {}
            let refused = model.on(&executor).describe();
            assert_eq!(refused.err().map(|error| error.status), Some(Status::Contended));
            opened.store(true, Ordering::Release);
            assert!(testing::block_on(call.as_mut()).is_ok());
        } else {
            assert!(matches!(polled, Poll::Ready(Ok(_))));
        }
        assert!(model.on(&executor).describe().is_ok(), "a final call gives its executor back");
    }

    /// A deferred call owns its stats and hands them back once final, beside the progress it took.
    #[test]
    fn a_waited_call_hands_its_inputs_back() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let executor = testing::executor();
        let mut arena = Arena::new_in(&executor).unwrap();
        let config = TextEncodeConfig {
            outputs_scalar: Scalar::F32,
            progress: Some(Progress::new(Box::leak(Box::new(|_: usize, _: usize| ControlFlow::Continue(()))))),
            progress_steps: 0,
            stats: Some(TextEncodeStats::default()),
        };
        let call =
            model.deferred(&executor).text_encode(vec!["uform"], Outputs::EMBEDDINGS, config, &mut arena).unwrap();
        let (encoded, (_, config)) = call.wait_with_inputs();
        assert!(encoded.is_ok());
        assert!(config.progress.is_some(), "the call hands its progress back");
        assert_eq!(config.stats.map(|stats| stats.tokens), Some(5));
    }

    /// A refusal the binding catches arrives on creation, before anything is submitted.
    #[test]
    fn a_deferred_refusal_arrives_on_creation() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let executor = testing::executor();
        let mut arena = Arena::new_in(&executor).unwrap();
        let tape = (b"ab".to_vec(), vec![0usize, 3]);
        let refused = model.deferred(&executor).text_encode(tape, Outputs::EMBEDDINGS, Scalar::F32, &mut arena);
        assert_eq!(refused.err().map(|error| error.status), Some(Status::ShapeMismatch));
    }

    /// Dropping a submitted call waits for it, and a leaked one still ends on the executor's own
    /// thread, giving its arena back once a drain sees the executor free.
    #[test]
    fn unfinished_calls_drop_by_waiting_and_leaked_ones_keep_their_arena() {
        let Some(model) = model() else { return testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES") };
        let executor = testing::executor();
        let mut arena = Arena::new_in(&executor).unwrap();
        let mut context = Context::from_waker(Waker::noop());
        let call =
            model.deferred(&executor).text_encode(vec!["a"], Outputs::EMBEDDINGS, Scalar::F32, &mut arena).unwrap();
        let mut call = Box::pin(call);
        let _ = call.as_mut().poll(&mut context);
        drop(call);
        assert!(model.text_encode(&["b"], Outputs::EMBEDDINGS, Scalar::F32, &mut arena).is_ok());

        let leaked =
            model.deferred(&executor).text_encode(vec!["c"], Outputs::EMBEDDINGS, Scalar::F32, &mut arena).unwrap();
        let mut leaked = Box::pin(leaked);
        let _ = leaked.as_mut().poll(&mut context);
        core::mem::forget(leaked);
        executor.drain(Mood::Parked).unwrap();
        assert!(model.text_encode(&["d"], Outputs::EMBEDDINGS, Scalar::F32, &mut arena).is_ok());
    }

    /// The Quickstart of `rust/README.md`, line for line, but loading the suite's checkpoint
    /// bytes and photo in place of `model.safetensors` and `cat.png`, and checking the caption
    /// it prints.
    #[test]
    fn readme_quickstart() -> core::result::Result<(), Box<dyn std::error::Error>> {
        let executor = Executor::for_ram(&[], None, 0, 0)?;
        let mut texts_arena = Arena::new_in(&executor)?;
        let mut images_arena = Arena::new_in(&executor)?;
        let Some(model) = model() else {
            return Ok(testing::skipped("needs bf16 in UFORM_ENCODER_DTYPES"));
        };

        let captions = ["a cat on a mat", "a sunrise over the bay"];
        let photo = png();
        let texts = model.on(&executor).text_encode(&captions, Outputs::EMBEDDINGS, Scalar::F32, &mut texts_arena)?;
        let images = model.on(&executor).image_encode(&[photo], Outputs::EMBEDDINGS, Scalar::F32, &mut images_arena)?;
        let (texts, images) = (texts.embeddings.expect("asked for"), images.embeddings.expect("asked for"));

        let image: &[f32] = images.values()?;
        let cosine = |text: &[f32]| {
            let dot: f32 = text.iter().zip(image).map(|(t, i)| t * i).sum();
            dot / (text.iter().map(|t| t * t).sum::<f32>() * image.iter().map(|i| i * i).sum::<f32>()).sqrt()
        };
        let rows: Vec<&[f32]> = texts.values::<f32>()?.chunks(texts.columns()).collect();
        let best = usize::from(cosine(rows[1]) > cosine(rows[0]));
        assert!(captions[best].starts_with('a') && !cosine(rows[best]).is_nan());
        Ok(())
    }
}

// endregion: Tests
