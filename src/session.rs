//! A transport-agnostic API for driving a story session.
//!
//! This is the layer any interface - a CLI REPL, a web handler, a Slack
//! bot, a game engine plugin - should be built against. It doesn't know or
//! care how player input arrived or where the narration text is going;
//! it just does "text in, text out" plus the state bookkeeping that goes
//! with it. `examples/play.rs` is a minimal example of code sitting on top
//! of this layer.

use crate::changes::AppliedChanges;
use crate::checks::CheckOutcome;
use crate::domain::{Character, GameState, StoryEvent};
use crate::error::{Result, StoryError};
use crate::generator::StoryGenerator;

/// Everything one turn produced: the narration, plus what the item-tracking
/// pass changed in the game state as a result.
#[derive(Debug, Clone)]
pub struct TurnResult {
    pub narration: String,
    /// Inventory / scene changes that were validated and applied this turn.
    pub changes: AppliedChanges,
    /// Set if the item-tracking pass failed outright (the narration is still
    /// valid and already recorded - only this turn's inventory updates were
    /// skipped).
    pub extraction_error: Option<String>,
    /// The stat check the game ran on the player's attempt before narrating
    /// it, if it ran one (`None` for actions that needed no check, or when
    /// the character has no stats). Already reflected in the narration;
    /// exposed so a frontend can show the mechanics if it wants to.
    pub check: Option<CheckOutcome>,
    /// Set if the pre-narration referee pass failed outright; the action was
    /// then narrated without a check.
    pub check_error: Option<String>,
}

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
        Ok(self.act_detailed(player_input)?.narration)
    }

    /// Like `act`, but also reports what the turn changed in the world.
    ///
    /// After the narrator responds, a second pass reads the player's action
    /// and the narration and proposes item changes (picked something up,
    /// dropped something, a new object appeared in the scene). Those
    /// proposals are validated against the actual state before being
    /// applied - see `StateDelta::apply_to` - and the applied result comes
    /// back in `TurnResult::changes`. The next turn's prompt then reflects
    /// the updated inventory.
    ///
    /// A failure in that second pass never fails the turn: the narration is
    /// already recorded, so the error is reported in
    /// `TurnResult::extraction_error` instead.
    ///
    /// Before narrating, if the player's character has stats, a referee
    /// pass also rules on whether the attempt succeeds (see `checks.rs`),
    /// and the narrator is told the result. That ruling comes back in
    /// `TurnResult::check`.
    pub fn act_detailed(&mut self, player_input: impl Into<String>) -> Result<TurnResult> {
        let player_input = player_input.into();
        self.state.push_event(StoryEvent::PlayerInput {
            text: player_input.clone(),
        });

        // Referee the attempt before narrating it, so the narrator is told
        // the outcome instead of agreeing to whatever the player claims.
        // Only worth a model call if the character has stats to check
        // against; a failure here never fails the turn.
        let has_stats = self
            .state
            .player_character()
            .is_some_and(|player| !player.stats.is_empty());
        let (check, check_error) = if has_stats {
            match self.generator.assess_action(&self.state, &player_input) {
                Ok(assessment) => (assessment.resolve(&self.state), None),
                Err(e) => (None, Some(e.to_string())),
            }
        } else {
            (None, None)
        };

        let narration = self
            .generator
            .generate(&self.state, &player_input, check.as_ref())?;

        self.state.push_event(StoryEvent::Narration {
            text: narration.clone(),
        });

        let (changes, extraction_error) =
            match self
                .generator
                .extract_changes(&self.state, &player_input, &narration)
            {
                Ok(delta) => (delta.apply_to(&mut self.state), None),
                Err(e) => (AppliedChanges::default(), Some(e.to_string())),
            };

        Ok(TurnResult {
            narration,
            changes,
            extraction_error,
            check,
            check_error,
        })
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
    use crate::changes::StateDelta;
    use crate::checks::ActionCheck;
    use crate::generator::MockGenerator;

    /// Returns fixed narration and a canned (or failing) extraction result,
    /// so session-level item handling can be tested without a model.
    struct ScriptedGenerator {
        delta: StateDelta,
        fail_extraction: bool,
    }

    impl StoryGenerator for ScriptedGenerator {
        fn generate(
            &mut self,
            _state: &GameState,
            _player_input: &str,
            _check: Option<&CheckOutcome>,
        ) -> Result<String> {
            Ok("You pull a torch free of its bracket.".to_string())
        }

        fn extract_changes(
            &mut self,
            _state: &GameState,
            _player_input: &str,
            _narration: &str,
        ) -> Result<StateDelta> {
            if self.fail_extraction {
                Err(StoryError::Inference("boom".to_string()))
            } else {
                Ok(self.delta.clone())
            }
        }
    }

    /// Canned referee proposal; its narration reveals which ruling it was
    /// handed, so tests can see that the check reached the narrator.
    struct RefereedGenerator {
        assessment: ActionCheck,
        fail_assessment: bool,
    }

    impl StoryGenerator for RefereedGenerator {
        fn generate(
            &mut self,
            _state: &GameState,
            _player_input: &str,
            check: Option<&CheckOutcome>,
        ) -> Result<String> {
            Ok(match check {
                Some(c) if c.success => "You manage it.",
                Some(_) => "You strain, but fall short.",
                None => "Nothing special happens.",
            }
            .to_string())
        }

        fn assess_action(&mut self, _state: &GameState, _player_input: &str) -> Result<ActionCheck> {
            if self.fail_assessment {
                Err(StoryError::Inference("boom".to_string()))
            } else {
                Ok(self.assessment.clone())
            }
        }
    }

    fn refereed_session(
        assessment: ActionCheck,
        fail_assessment: bool,
        strength: Option<i32>,
    ) -> StorySession<RefereedGenerator> {
        let mut session = StorySession::new(
            "A torchlit cave entrance",
            RefereedGenerator {
                assessment,
                fail_assessment,
            },
        );
        session.add_character(Character::player("Kael", "A cautious ranger"));
        if let Some(value) = strength {
            session
                .state_mut()
                .player_character_mut()
                .unwrap()
                .stats
                .insert("strength".to_string(), value);
        }
        session
    }

    fn strength_check(difficulty: f64) -> ActionCheck {
        ActionCheck {
            stat: Some("strength".to_string()),
            difficulty: Some(difficulty),
        }
    }

    #[test]
    fn a_failed_check_reaches_the_narrator_and_is_reported() {
        let mut session = refereed_session(strength_check(16.0), false, Some(12));

        let turn = session.act_detailed("I lift the boulder.").unwrap();

        assert_eq!(turn.narration, "You strain, but fall short.");
        let check = turn.check.unwrap();
        assert!(!check.success);
        assert_eq!((check.value, check.difficulty), (12, 16));
        assert!(turn.check_error.is_none());
    }

    #[test]
    fn a_passed_check_lets_the_narrator_succeed() {
        let mut session = refereed_session(strength_check(10.0), false, Some(12));

        let turn = session.act_detailed("I push the door open.").unwrap();

        assert_eq!(turn.narration, "You manage it.");
        assert!(turn.check.unwrap().success);
    }

    #[test]
    fn a_character_without_stats_skips_the_referee_pass_entirely() {
        // If the pass ran, this generator's assessment would error.
        let mut session = refereed_session(strength_check(16.0), true, None);

        let turn = session.act_detailed("I lift the boulder.").unwrap();

        assert!(turn.check.is_none());
        assert!(turn.check_error.is_none());
        assert_eq!(turn.narration, "Nothing special happens.");
    }

    #[test]
    fn a_failed_referee_pass_does_not_fail_the_turn() {
        let mut session = refereed_session(ActionCheck::default(), true, Some(12));

        let turn = session.act_detailed("I lift the boulder.").unwrap();

        assert!(turn.check.is_none());
        assert!(turn.check_error.unwrap().contains("boom"));
        assert_eq!(turn.narration, "Nothing special happens.");
        assert_eq!(session.history().len(), 2);
    }

    #[test]
    fn a_proposal_that_does_not_apply_means_no_check() {
        // The "referee" asks for a stat the character doesn't have.
        let check = ActionCheck {
            stat: Some("charisma".to_string()),
            difficulty: Some(12.0),
        };
        let mut session = refereed_session(check, false, Some(12));

        let turn = session.act_detailed("I charm the guard.").unwrap();

        assert!(turn.check.is_none());
        assert_eq!(turn.narration, "Nothing special happens.");
    }

    #[test]
    fn act_detailed_applies_validated_item_changes() {
        let generator = ScriptedGenerator {
            delta: StateDelta {
                gained: vec!["wall torch".to_string()],
                ..Default::default()
            },
            fail_extraction: false,
        };
        let mut session = StorySession::new("A torchlit cave entrance", generator);
        session.add_character(Character::player("Kael", "A cautious ranger"));
        session.state_mut().scene_objects.push("wall torches".to_string());

        let turn = session.act_detailed("I grab a torch.").unwrap();

        assert_eq!(turn.changes.gained, vec!["wall torch"]);
        assert!(turn.extraction_error.is_none());
        assert_eq!(
            session.state().player_character().unwrap().inventory,
            vec!["wall torch"]
        );
    }

    #[test]
    fn act_detailed_rejects_items_that_were_never_in_the_scene() {
        let generator = ScriptedGenerator {
            delta: StateDelta {
                gained: vec!["legendary sword".to_string()],
                ..Default::default()
            },
            fail_extraction: false,
        };
        let mut session = StorySession::new("A torchlit cave entrance", generator);
        session.add_character(Character::player("Kael", "A cautious ranger"));

        let turn = session.act_detailed("I grab the legendary sword.").unwrap();

        assert!(turn.changes.gained.is_empty());
        assert_eq!(turn.changes.rejected, vec!["legendary sword"]);
        assert!(session.state().player_character().unwrap().inventory.is_empty());
    }

    #[test]
    fn a_failed_extraction_does_not_lose_the_narration() {
        let generator = ScriptedGenerator {
            delta: StateDelta::default(),
            fail_extraction: true,
        };
        let mut session = StorySession::new("A torchlit cave entrance", generator);

        let turn = session.act_detailed("I look around.").unwrap();

        assert_eq!(turn.narration, "You pull a torch free of its bracket.");
        assert!(turn.changes.is_empty());
        assert!(turn.extraction_error.unwrap().contains("boom"));
        assert_eq!(session.history().len(), 2);
    }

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
