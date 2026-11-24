//! The seam between game logic and whatever actually produces text.
//!
//! Game logic should depend only on `StoryGenerator`, never on a concrete
//! backend - that's what lets you unit-test with `MockGenerator` and only
//! pull in a real model at the edges (the example binary, a future CLI/UI).

use encoding_rs::Decoder;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::vocab::LlamaVocab;
use crate::changes::StateDelta;
use crate::checks::{ActionCheck, CheckOutcome};
use crate::domain::GameState;
use crate::error::{Result, StoryError};
use crate::prompt::{ChatMessage, HISTORY_WINDOW};
use crate::world::Journey;

/// Anything that can turn the current game state + a player's input into
/// the next beat of narration.
pub trait StoryGenerator {
    /// Produce the next beat of narration. `check` is the game's ruling on
    /// the player's attempt (see `assess_action`), if there was one -
    /// generators must narrate it as given: a failed attempt can't succeed
    /// in the story.
    fn generate(
        &mut self,
        state: &GameState,
        player_input: &str,
        check: Option<&CheckOutcome>,
    ) -> Result<String>;

    /// Like `generate`, but also told where the player is headed: either
    /// somewhere out of reach (they must not arrive) or somewhere reachable
    /// that some characters are not coming to. The narration must respect
    /// it (see `GameState::plan_journey`). The default ignores the journey,
    /// so generators that don't narrate for real (like `MockGenerator`) need
    /// not implement it; the session always calls this method rather than
    /// `generate`.
    fn generate_with_rulings(
        &mut self,
        state: &GameState,
        player_input: &str,
        check: Option<&CheckOutcome>,
        _journey: Option<&Journey>,
    ) -> Result<String> {
        self.generate(state, player_input, check)
    }

    /// Referee the player's action *before* it is narrated: which of the
    /// character's stats does it depend on, and how hard is it? The default
    /// proposes no check, so generators that don't referee (like
    /// `MockGenerator`) need not implement it. The result is only a
    /// proposal - `ActionCheck::resolve` compares it to the real stats and
    /// decides the outcome.
    fn assess_action(&mut self, _state: &GameState, _player_input: &str) -> Result<ActionCheck> {
        Ok(ActionCheck::default())
    }

    /// Report which items changed hands (and which objects entered or left
    /// the scene) as a result of a turn, given the player's input and the
    /// narration `generate` just produced. The default reports no changes,
    /// so generators that don't track items (like `MockGenerator`) need not
    /// implement it. The result is only a *proposal* - `StateDelta::apply_to`
    /// validates it against the real game state.
    fn extract_changes(
        &mut self,
        _state: &GameState,
        _player_input: &str,
        _narration: &str,
    ) -> Result<StateDelta> {
        Ok(StateDelta::default())
    }
}

impl<T: StoryGenerator + ?Sized> StoryGenerator for Box<T> {
    fn generate(
        &mut self,
        state: &GameState,
        player_input: &str,
        check: Option<&CheckOutcome>,
    ) -> Result<String> {
        (**self).generate(state, player_input, check)
    }

    fn generate_with_rulings(
        &mut self,
        state: &GameState,
        player_input: &str,
        check: Option<&CheckOutcome>,
        journey: Option<&Journey>,
    ) -> Result<String> {
        (**self).generate_with_rulings(state, player_input, check, journey)
    }

    // Must be forwarded explicitly: without these, a boxed generator would
    // silently fall back to the trait's no-op defaults.
    fn assess_action(&mut self, state: &GameState, player_input: &str) -> Result<ActionCheck> {
        (**self).assess_action(state, player_input)
    }

    fn extract_changes(
        &mut self,
        state: &GameState,
        player_input: &str,
        narration: &str,
    ) -> Result<StateDelta> {
        (**self).extract_changes(state, player_input, narration)
    }
}

/// Two models in one session: a big `narrator` that writes the story, and a
/// smaller, faster `helper` for the structured passes that answer in small
/// JSON objects. Extraction (what changed after the turn) always goes to the
/// helper; the referee (stat checks and where the player is headed) goes to
/// it only if `helper_referees` is set, since that pass steers the narration.
pub struct SplitGenerator<N, H> {
    pub narrator: N,
    pub helper: H,
    pub helper_referees: bool,
}

impl<N: StoryGenerator, H: StoryGenerator> StoryGenerator for SplitGenerator<N, H> {
    fn generate(
        &mut self,
        state: &GameState,
        player_input: &str,
        check: Option<&CheckOutcome>,
    ) -> Result<String> {
        self.narrator.generate(state, player_input, check)
    }

    fn generate_with_rulings(
        &mut self,
        state: &GameState,
        player_input: &str,
        check: Option<&CheckOutcome>,
        journey: Option<&Journey>,
    ) -> Result<String> {
        self.narrator
            .generate_with_rulings(state, player_input, check, journey)
    }

    fn assess_action(&mut self, state: &GameState, player_input: &str) -> Result<ActionCheck> {
        if self.helper_referees {
            self.helper.assess_action(state, player_input)
        } else {
            self.narrator.assess_action(state, player_input)
        }
    }

    fn extract_changes(
        &mut self,
        state: &GameState,
        player_input: &str,
        narration: &str,
    ) -> Result<StateDelta> {
        self.helper.extract_changes(state, player_input, narration)
    }
}

/// A trivial generator that echoes input back. Useful for unit-testing game
/// logic (turn handling, state updates) without paying the cost of loading
/// a real model.
#[derive(Default)]
pub struct MockGenerator;

impl StoryGenerator for MockGenerator {
    fn generate(
        &mut self,
        _state: &GameState,
        player_input: &str,
        _check: Option<&CheckOutcome>,
    ) -> Result<String> {
        Ok(format!("[mock narration in response to: \"{player_input}\"]"))
    }
}

/// Sampling parameters for generation. Moderate temperature tends to suit
/// GM-style narration better than greedy decoding, which reads flat.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub max_tokens: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_p: 0.95,
            repeat_penalty: 1.1,
            max_tokens: 400,
        }
    }
}

/// Token budget for the state-extraction pass. Its output is one JSON
/// object, far smaller than a narration, but it has grown a dozen keys and
/// some models pretty-print it (newlines and indentation cost tokens): at
/// 160 a Q5_K_M model was cut off mid-key and the turn's changes were lost.
/// Generation stops at end-of-turn anyway, so a compact answer never pays
/// for the headroom.
const EXTRACTION_MAX_TOKENS: usize = 400;

/// Token budget for the pre-narration referee pass - one small JSON object
/// (likewise with headroom for pretty-printing).
const ASSESSMENT_MAX_TOKENS: usize = 128;

/// Local-model backend built on `llama-cpp-2` (checked against 0.1.156's
/// actual API - see the crate's docs.rs page if you land on a different
/// version and something here doesn't compile).
///
/// A quirk worth knowing up front: `LlamaContext<'model>` borrows from the
/// `LlamaModel` it was created from, but we want to own both the model and
/// its context together in one struct (so a session can keep reusing the
/// same context/KV cache across turns). That's a self-referential struct,
/// which safe Rust can't express directly - so this uses the `ouroboros`
/// crate to do it soundly instead of hand-rolled `unsafe`.
#[ouroboros::self_referencing]
struct ModelAndContextInner {
    model: LlamaModel,
    #[borrows(model)]
    #[covariant]
    context: LlamaContext<'this>,
}

/// llama.cpp's backend may only be initialized once per process, but a
/// session can use several models (see `SplitGenerator`). So it lives here,
/// for the life of the process, and every generator borrows it.
static BACKEND: std::sync::OnceLock<LlamaBackend> = std::sync::OnceLock::new();

fn shared_backend() -> std::result::Result<&'static LlamaBackend, llama_cpp_2::LlamaCppError> {
    if let Some(backend) = BACKEND.get() {
        return Ok(backend);
    }
    match LlamaBackend::init() {
        Ok(backend) => Ok(BACKEND.get_or_init(|| backend)),
        // Another thread won the race to initialize it.
        Err(e) => BACKEND.get().ok_or(e),
    }
}

pub struct LlamaCppGenerator {
    inner: ModelAndContextInner,
    /// UTF-8 is decoded across token boundaries since a single token can be
    /// a partial character (common with emoji, CJK text, or accents).
    decoder: Decoder,
    sampler: LlamaSampler,
    pub sampling: SamplingParams,
    /// The context window this generator was loaded with, in tokens.
    ctx_size: u32,
    /// How many recent story events narration prompts try to include. The
    /// default (`HISTORY_WINDOW`) is generous on purpose: a bigger context
    /// holds a longer memory, and whatever is set here the oldest events are
    /// dropped when a prompt would not fit (see `generate_with_rulings`).
    pub history_events: usize,
}

/// Slack left in the context beyond the prompt and the reply budget, for
/// the chat template's own tokens and tokenizer rounding.
const PROMPT_MARGIN_TOKENS: usize = 32;

impl LlamaCppGenerator {
    /// Load a GGUF model from disk and set up an inference context.
    /// Model loading is expensive, so this should happen once at startup,
    /// not per-generation call.
    ///
    /// `ctx_size` is the context window in tokens - 4096 is a reasonable
    /// default for most 7-8B instruct models; raise it if your prompts
    /// (scene + history + input) are getting truncated.
    pub fn load(model_path: impl Into<String>, ctx_size: u32) -> Result<Self> {
        let model_path = model_path.into();

        let backend = shared_backend().map_err(|e| StoryError::ModelLoad {
            path: model_path.clone(),
            source: anyhow::anyhow!(e),
        })?;

        // Offload every layer to the GPU when built with a GPU backend
        // (`--features cuda`); no effect on a CPU-only build. An 8B Q4_K_M
        // model (~5 GB) fits in 8 GB of VRAM at a 4096 context.
        let model_params = LlamaModelParams::default().with_n_gpu_layers(999);
        let model = LlamaModel::load_from_file(backend, &model_path, &model_params).map_err(
            |e| StoryError::ModelLoad {
                path: model_path.clone(),
                source: anyhow::anyhow!(e),
            },
        )?;

        // `n_batch` is the most tokens one decode call may take, and
        // llama.cpp ABORTS THE PROCESS (not an error) when it is exceeded.
        // The prompt is decoded in one call, so it must be at least as big
        // as the context; the default of 2048 was within ~100 tokens of
        // being hit by an ordinary 12-event history (the old default).
        //
        // `n_ubatch` (how prompts are chunked internally) stays at
        // llama.cpp's 512: on an RTX 4060, 1024 was no faster and 2048 was
        // ~9% slower at prefill and ~16% slower at generation, for 4x the
        // compute buffer. Prefill is compute-bound at ~2000 tok/s.
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(ctx_size))
            .with_n_batch(ctx_size);

        let inner = ModelAndContextInnerTryBuilder {
            model,
            context_builder: |model| model.new_context(backend, ctx_params),
        }
        .try_build()
        .map_err(|e| StoryError::ModelLoad {
            path: model_path.clone(),
            source: anyhow::anyhow!(e),
        })?;

        let sampler = LlamaSampler::chain_simple([
            LlamaSampler::top_p(SamplingParams::default().top_p, 1),
            LlamaSampler::temp(SamplingParams::default().temperature),
            LlamaSampler::dist(rand_seed()),
        ]);

        Ok(Self {
            inner,
            decoder: encoding_rs::UTF_8.new_decoder(),
            sampler,
            sampling: SamplingParams::default(),
            ctx_size,
            history_events: HISTORY_WINDOW,
        })
    }

    /// How many tokens `messages` take once rendered through the model's
    /// chat template - what `run_completion` will actually decode.
    fn prompt_token_count(&self, messages: &[ChatMessage]) -> Result<usize> {
        let llama_messages = to_llama_messages(messages.to_vec())?;
        self.inner.with(|fields| {
            let model = fields.model;
            let tmpl = model
                .chat_template(None)
                .map_err(|e| StoryError::Prompt(e.to_string()))?;
            let prompt = model
                .apply_chat_template(&tmpl, &llama_messages, true)
                .map_err(|e| StoryError::Prompt(e.to_string()))?;
            Ok(tokenize_prompt(model, &prompt).len())
        })
    }
}

/// Tokenizes a chat-templated prompt: adds the model's BOS and parses the
/// template's special tokens (`<|start_header_id|>` and friends) as tokens
/// rather than literal text.
fn tokenize_prompt(model: &LlamaModel, prompt: &str) -> Vec<LlamaToken> {
    model.vocab().tokenize(prompt.as_bytes(), true, true)
}

/// Appends one generated token's text to `output`. A token can end in the
/// middle of a multi-byte character, so the bytes go through the stateful
/// UTF-8 `decoder`, which holds the partial character for the next token.
fn push_piece(vocab: &LlamaVocab<'_>, token: LlamaToken, decoder: &mut Decoder, output: &mut String) {
    push_bytes(&vocab.token_to_piece(token, false, None), decoder, output);
}

fn push_bytes(bytes: &[u8], decoder: &mut Decoder, output: &mut String) {
    output.reserve(decoder.max_utf8_buffer_length(bytes.len()).unwrap_or(bytes.len() * 3));
    // `decode_to_string` stops only when the input is consumed or the output
    // is full; the reserve above makes the latter impossible.
    let _ = decoder.decode_to_string(bytes, output, false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `bytes` through the decoder in the given chunk sizes.
    fn decode_in_chunks(bytes: &[u8], sizes: &[usize]) -> String {
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut out = String::new();
        let mut rest = bytes;
        for &n in sizes.iter().cycle() {
            if rest.is_empty() {
                break;
            }
            let (chunk, tail) = rest.split_at(n.min(rest.len()));
            push_bytes(chunk, &mut decoder, &mut out);
            rest = tail;
        }
        out
    }

    #[test]
    fn characters_split_across_tokens_survive() {
        let text = "Rue's lämpö: 5 € - 🙂 \u{4e2d}\u{6587} \u{1f409}!";
        // One byte at a time is the worst case: every multi-byte character
        // is split at every possible point.
        assert_eq!(decode_in_chunks(text.as_bytes(), &[1]), text);
        assert_eq!(decode_in_chunks(text.as_bytes(), &[2, 3]), text);
        assert_eq!(decode_in_chunks(text.as_bytes(), &[5]), text);
    }

    /// Real-model check: tokenizes text full of multi-byte characters, then
    /// decodes it token by token the way generation does. Needs a model, so
    /// it only runs on request:
    ///   MODEL=~/models/model.gguf cargo test --release --features cuda -- --ignored real_model
    #[test]
    #[ignore]
    fn real_model_round_trips_multibyte_text() {
        let path = std::env::var("MODEL").expect("set MODEL to a .gguf path");
        let backend = shared_backend().unwrap();
        let params = LlamaModelParams::default().with_n_gpu_layers(999);
        let model = LlamaModel::load_from_file(backend, &path, &params).unwrap();
        let vocab = model.vocab();

        let text = "Hei, vanha mies sanoi: \"Älä mene sinne!\" 🙂 \u{1f409} \u{4e2d}\u{6587} naïve café €5";
        let tokens = vocab.tokenize(text.as_bytes(), false, false);

        let mut split = 0;
        for t in &tokens {
            if std::str::from_utf8(&vocab.token_to_piece(*t, false, None)).is_err() {
                split += 1;
            }
        }
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut out = String::new();
        for t in &tokens {
            push_piece(&vocab, *t, &mut decoder, &mut out);
        }
        eprintln!("{} tokens, {split} of them end mid-character", tokens.len());
        assert!(split > 0, "test text should actually split a character");
        assert_eq!(out, text);
    }
}

/// Convert our backend-agnostic messages into llama-cpp-2's type.
fn to_llama_messages(messages: Vec<ChatMessage>) -> Result<Vec<LlamaChatMessage>> {
    messages
        .into_iter()
        .map(|m| LlamaChatMessage::new(m.role.as_str().to_string(), m.content))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| StoryError::Prompt(e.to_string()))
}

impl StoryGenerator for LlamaCppGenerator {
    fn generate(
        &mut self,
        state: &GameState,
        player_input: &str,
        check: Option<&CheckOutcome>,
    ) -> Result<String> {
        self.generate_with_rulings(state, player_input, check, None)
    }

    fn generate_with_rulings(
        &mut self,
        state: &GameState,
        player_input: &str,
        check: Option<&CheckOutcome>,
        journey: Option<&Journey>,
    ) -> Result<String> {
        // Start from the configured history length and drop the oldest
        // exchange until the prompt, plus room for the reply, fits the
        // context window. Memory shrinks gracefully instead of the decode
        // failing (or, past the batch size, aborting the process).
        let budget = (self.ctx_size as usize)
            .saturating_sub(self.sampling.max_tokens + PROMPT_MARGIN_TOKENS);
        let mut window = self.history_events;
        let messages = loop {
            let messages = crate::prompt::build_chat_messages_windowed(
                state,
                player_input,
                check,
                journey,
                window,
            );
            if window == 0 || self.prompt_token_count(&messages)? <= budget {
                break messages;
            }
            window = window.saturating_sub(2);
        };
        run_completion(
            &mut self.inner,
            &mut self.decoder,
            &mut self.sampler,
            messages,
            self.sampling.max_tokens,
            "narration",
        )
    }

    fn assess_action(&mut self, state: &GameState, player_input: &str) -> Result<ActionCheck> {
        let messages = crate::prompt::build_assessment_messages(state, player_input);

        // Greedy decoding: a ruling should be deterministic, not creative.
        let mut greedy = LlamaSampler::greedy();
        let raw = run_completion(
            &mut self.inner,
            &mut self.decoder,
            &mut greedy,
            messages,
            ASSESSMENT_MAX_TOKENS,
            "action assessment",
        )?;

        match ActionCheck::parse_lenient(&raw) {
            Some(check) => Ok(check),
            None => {
                // Not fatal: the action is simply narrated without a check.
                eprintln!("[debug] could not parse an action check from model output: {raw:?}");
                Ok(ActionCheck::default())
            }
        }
    }

    fn extract_changes(
        &mut self,
        state: &GameState,
        player_input: &str,
        narration: &str,
    ) -> Result<StateDelta> {
        let messages = crate::prompt::build_extraction_messages(state, player_input, narration);

        // Greedy decoding: unlike narration, extraction should be
        // deterministic rather than creative.
        let mut greedy = LlamaSampler::greedy();
        let raw = run_completion(
            &mut self.inner,
            &mut self.decoder,
            &mut greedy,
            messages,
            EXTRACTION_MAX_TOKENS,
            "state extraction",
        )?;

        match StateDelta::parse_lenient(&raw) {
            Some(delta) => Ok(delta),
            None => {
                // Not fatal: the story carries on, just without inventory
                // updates for this turn.
                eprintln!("[debug] could not parse state changes from model output: {raw:?}");
                Ok(StateDelta::default())
            }
        }
    }
}

/// One chat-templated completion: render `messages` through the model's own
/// chat template, decode the prompt, then sample up to `max_tokens` tokens
/// with `sampler` until the model signals end-of-generation. Shared by the
/// narration pass and the item-extraction pass, which differ only in
/// prompt, sampler and budget. `purpose` only labels the debug message.
fn run_completion(
    inner: &mut ModelAndContextInner,
    decoder: &mut Decoder,
    sampler: &mut LlamaSampler,
    messages: Vec<ChatMessage>,
    max_tokens: usize,
    purpose: &str,
) -> Result<String> {
    // Convert our backend-agnostic messages into llama-cpp-2's type, then
    // let the model apply its own chat template. This is what lets an
    // instruct model reliably emit an end-of-turn token instead of rambling
    // to `max_tokens` every response.
    let llama_messages = to_llama_messages(messages)?;

    inner.with_mut(|fields| {
        let model = fields.model;
        let ctx = fields.context;

        let tmpl = model
            .chat_template(None)
            .map_err(|e| StoryError::Prompt(e.to_string()))?;
        let prompt = model
            .apply_chat_template(&tmpl, &llama_messages, true)
            .map_err(|e| StoryError::Prompt(e.to_string()))?;

        let tokens = tokenize_prompt(model, &prompt);

        // Refuse, politely, what the context cannot hold. Decoding it would
        // either fail or trip a llama.cpp assertion that aborts the process.
        let n_ctx = ctx.n_ctx() as usize;
        if tokens.len() + max_tokens > n_ctx {
            return Err(StoryError::Inference(format!(
                "{purpose}: the prompt is {} tokens, which leaves no room for a {max_tokens}-token \
                 reply in a {n_ctx}-token context",
                tokens.len()
            )));
        }

        // Opt-in timing diagnostic: one line per pass with the prompt size,
        // how long prefill took, and how fast tokens came out.
        let timing = std::env::var_os("STORYTELLER_PROMPT_TOKENS").is_some();
        let prefill_started = std::time::Instant::now();

        // Each call re-decodes the full prompt from scratch rather than
        // incrementally extending a previous KV cache, so start from a clean
        // cache each time. This is simpler and always correct; reusing the
        // cache across turns is a valid future optimization but requires
        // tracking which prefix is still shared turn-to-turn.
        ctx.clear_kv_cache();

        // Feed the whole prompt through in one batch, then decode one new
        // token at a time - this is the standard llama.cpp
        // prompt-processing + generation-loop split.
        let mut batch = LlamaBatch::new(tokens.len().max(512), 1);
        batch
            .add_sequence(&tokens, 0, false)
            .map_err(|e| StoryError::Inference(e.to_string()))?;
        ctx.decode(&mut batch)
            .map_err(|e| StoryError::Inference(e.to_string()))?;

        // GPU work is asynchronous: `decode` can return before the prompt
        // has actually been processed, and only sampling (which needs the
        // logits) waits for it. So "prefill" is timed up to the first token.
        let mut first_token_at: Option<std::time::Instant> = None;
        let mut generated = 0usize;

        let vocab = model.vocab();
        let mut n_past = tokens.len() as i32;
        let mut output = String::new();
        let mut hit_eog = false;

        for _ in 0..max_tokens {
            let token = sampler.sample(ctx, batch.n_tokens() - 1);
            first_token_at.get_or_insert_with(std::time::Instant::now);
            sampler.accept(token);

            if vocab.is_eog(token) {
                hit_eog = true;
                break;
            }

            push_piece(&vocab, token, &mut *decoder, &mut output);

            batch.clear();
            batch
                .add(token, n_past, &[0], true)
                .map_err(|e| StoryError::Inference(e.to_string()))?;
            ctx.decode(&mut batch)
                .map_err(|e| StoryError::Inference(e.to_string()))?;
            n_past += 1;
            generated += 1;
        }

        if timing {
            let first = first_token_at.unwrap_or_else(std::time::Instant::now);
            let prefill_ms = first.duration_since(prefill_started).as_secs_f64() * 1000.0;
            let generation_ms = first.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[timing] {purpose}: prompt {} of {} tokens, prefill {prefill_ms:.0} ms, \
                 generated {generated} in {generation_ms:.0} ms",
                tokens.len(),
                ctx.n_ctx()
            );
        }

        // Cheap diagnostic: tells you whether a cut-off response is because
        // the model genuinely didn't stop (worth investigating the chat
        // template / is_eog_token) or just ran past the token budget (worth
        // raising the budget or tightening the prompt's length instruction).
        if !hit_eog {
            eprintln!(
                "[debug] {purpose} hit the {max_tokens}-token budget without an end-of-generation token"
            );
        }

        Ok(output.trim().to_string())
    })
}

/// A quick-and-dirty random seed for the `dist` sampler, so consecutive runs
/// don't produce identical narration. Swap for a fixed seed if you want
/// reproducible output (handy for debugging prompts).
fn rand_seed() -> u32 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(42)
}
