//! A transport-agnostic API for driving a story session.
//!
//! This is the layer any interface - a CLI REPL, a web handler, a Slack
//! bot, a game engine plugin - should be built against. It doesn't know or
//! care how player input arrived or where the narration text is going;
//! it just does "text in, text out" plus the state bookkeeping that goes
//! with it. `examples/play.rs` is a minimal example of code sitting on top
//! of this layer.

use crate::domain::{Character, GameState, StoryEvent};
use crate::error::{Result, StoryError};
use crate::generator::StoryGenerator;

/// One player's session: the evolving `GameState` plus whichever
/// `StoryGenerator` is producing narration for it.
///
/// Generic over the generator so the same session type works whether
/// you're testing with `MockGenerator` or playing for real with
/// `LlamaCppGenerator` - or, via the `Box<dyn StoryGenerator>` blanket impl
/// in `generator.rs`, a backend chosen at runtime.
pub struct StorySession<G: StoryGenerator> {
    state: GameState,
    generator: G,
}

impl<G: StoryGenerator> StorySession<G> {
    /// Start a fresh session in the given scene, with no characters or
    /// history yet.
    pub fn new(scene: impl Into<String>, generator: G) -> Self {
        Self {
            state: GameState::new(scene),
            generator,
        }
    }

    /// Resume a session from state loaded via `state_from_json` (e.g. after
    /// reading a save file from disk).
    pub fn from_state(state: GameState, generator: G) -> Self {
        Self { state, generator }
    }

    /// Add a character to the scene - the player's own character, an NPC,
    /// a monster, whatever the story needs.
    pub fn add_character(&mut self, character: Character) {
        self.state.characters.push(character);
    }

    /// Set a world flag (e.g. `"door_unlocked"` -> `"true"`) that affects
    /// future narration without needing a rigid schema change.
    pub fn set_flag(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.state.flags.insert(key.into(), value.into());
    }

    /// Play one turn: record the player's input, ask the generator for the
    /// next beat of narration, record that too, and hand it back.
    ///
    /// This is the entire in/out surface most interfaces need - whatever
    /// the player typed goes in, narration text comes out.
    pub fn act(&mut self, player_input: impl Into<String>) -> Result<String> {
        let player_input = player_input.into();
        self.state.push_event(StoryEvent::PlayerInput {
            text: player_input.clone(),
        });

        let narration = self.generator.generate(&self.state, &player_input)?;

        self.state.push_event(StoryEvent::Narration {
            text: narration.clone(),
        });

        Ok(narration)
    }

    /// The full turn history so far (player input and narration,
    /// interleaved in the order they happened).
    pub fn history(&self) -> &[StoryEvent] {
        &self.state.history
    }

    /// Read-only access to the current state - the scene description,
    /// character list, flags, and history - for anything that wants to
    /// display it without going through `act`.
    pub fn state(&self) -> &GameState {
        &self.state
    }

    /// Mutable access to the current state - for callers that want to edit
    /// the scene, characters, or flags directly (e.g. a CLI letting the
    /// player rename their character) rather than through `act`.
    pub fn state_mut(&mut self) -> &mut GameState {
        &mut self.state
    }

    /// Serialize the session's state (not the generator - reconstruct that
    /// separately on load, since it may hold an open model/context) to
    /// JSON, e.g. for writing to a save file.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(&self.state)
            .map_err(|e| StoryError::Serialization(format!("failed to save session: {e}")))
    }

    /// Parse state previously produced by `to_json`. Pair with
    /// `from_state` and a freshly constructed generator to resume a
    /// session.
    pub fn state_from_json(json: &str) -> Result<GameState> {
        serde_json::from_str(json)
            .map_err(|e| StoryError::Serialization(format!("failed to load session: {e}")))
    }

    /// Save the session's state to a file at `path` (creating or
    /// overwriting it). Same caveat as `to_json`: only state is saved, not
    /// the generator - reload with a fresh one via `load_from_file`.
    pub fn save_to_file(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let json = self.to_json()?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Load a session previously written by `save_to_file`, pairing the
    /// saved state with a freshly constructed generator (e.g. a new
    /// `LlamaCppGenerator::load(...)` call - the model/context aren't part
    /// of the save file).
    pub fn load_from_file(path: impl AsRef<std::path::Path>, generator: G) -> Result<Self> {
        let json = std::fs::read_to_string(path)?;
        let state = Self::state_from_json(&json)?;
        Ok(Self::from_state(state, generator))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::MockGenerator;

    #[test]
    fn act_records_both_sides_of_the_turn() {
        let mut session = StorySession::new("A quiet clearing", MockGenerator);
        let narration = session.act("I look around.").unwrap();

        assert!(narration.contains("I look around."));
        assert_eq!(session.history().len(), 2);
    }

    #[test]
    fn round_trips_through_json() {
        let mut session = StorySession::new("A quiet clearing", MockGenerator);
        session.act("I look around.").unwrap();

        let json = session.to_json().unwrap();
        let restored_state = StorySession::<MockGenerator>::state_from_json(&json).unwrap();

        assert_eq!(restored_state.scene, "A quiet clearing");
        assert_eq!(restored_state.history.len(), 2);
    }

    #[test]
    fn round_trips_through_a_file() {
        let mut session = StorySession::new("A quiet clearing", MockGenerator);
        session.act("I look around.").unwrap();

        let path = std::env::temp_dir().join("storyteller_core_save_test.json");
        session.save_to_file(&path).unwrap();

        let restored = StorySession::load_from_file(&path, MockGenerator).unwrap();
        assert_eq!(restored.state().scene, "A quiet clearing");
        assert_eq!(restored.history().len(), 2);

        std::fs::remove_file(&path).unwrap();
    }
}
