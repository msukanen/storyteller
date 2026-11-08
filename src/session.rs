//! A transport-agnostic API for driving a story session.
//!
//! This is the layer any interface - a CLI REPL, a web handler, a Slack
//! bot, a game engine plugin - should be built against. It doesn't know or
//! care how player input arrived or where the narration text is going;
//! it just does "text in, text out" plus the state bookkeeping that goes
//! with it. `examples/play.rs` is a minimal example of code sitting on top
//! of this layer.

use crate::changes::{AppliedChanges, StateDelta};
use crate::checks::CheckOutcome;
use crate::domain::{Character, GameState, StoryEvent};
use crate::error::{Result, StoryError};
use crate::generator::StoryGenerator;
use crate::world::{Journey, TravelRuling};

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
    /// Set when the player tried to reach a known place that is out of
    /// reach from where they stand; the narrator was told they can't arrive.
    pub travel: Option<TravelRuling>,
    /// True when `changes.moved_to` was not reported by the extraction pass
    /// but inferred from the referee's read of the action plus the narration
    /// (see `act_detailed`).
    pub move_inferred: bool,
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
    /// Before narrating, if the player's character has stats (or places are
    /// tracked), a referee pass also rules on whether the attempt succeeds
    /// (see `checks.rs`), and the narrator is told the result. That ruling
    /// comes back in `TurnResult::check`. The same pass reports where the
    /// player is trying to go; a known place that is out of reach becomes a
    /// travel ruling the narrator must respect (`TurnResult::travel`).
    pub fn act_detailed(&mut self, player_input: impl Into<String>) -> Result<TurnResult> {
        let player_input = player_input.into();
        self.state.push_event(StoryEvent::PlayerInput {
            text: player_input.clone(),
        });

        // Referee the attempt before narrating it, so the narrator is told
        // the outcome instead of agreeing to whatever the player claims.
        // Only worth a model call if there is something to rule on: stats
        // to check against, or a map to hold a destination against. The
        // same pass reports both. A failure here never fails the turn.
        let has_stats = self
            .state
            .player_character()
            .is_some_and(|player| !player.stats.is_empty());
        let has_map = self.state.current_location.is_some();
        let (check, journey, intended, check_error) = if has_stats || has_map {
            match self.generator.assess_action(&self.state, &player_input) {
                Ok(assessment) => {
                    let journey = assessment
                        .travel_to
                        .as_deref()
                        .and_then(|place| self.state.plan_journey(place));
                    // Remember a reachable destination even when nobody is
                    // left behind (then there is no `Journey`): it backs up
                    // the extraction pass below.
                    let intended = assessment
                        .travel_to
                        .as_deref()
                        .and_then(|place| self.state.adjacent_destination(place));
                    (assessment.resolve(&self.state), journey, intended, None)
                }
                Err(e) => (None, None, None, Some(e.to_string())),
            }
        } else {
            (None, None, None, None)
        };

        let narration = self.generator.generate_with_rulings(
            &self.state,
            &player_input,
            check.as_ref(),
            journey.as_ref(),
        )?;
        let blocked = matches!(journey, Some(Journey::Blocked(_)));
        let travel = match journey {
            Some(Journey::Blocked(ruling)) => Some(ruling),
            _ => None,
        };

        self.state.push_event(StoryEvent::Narration {
            text: narration.clone(),
        });

        let (mut delta, extraction_error) = match self
            .generator
            .extract_changes(&self.state, &player_input, &narration)
        {
            Ok(delta) => (delta, None),
            Err(e) => (StateDelta::default(), Some(e.to_string())),
        };

        // The extraction pass sometimes misses a move the story clearly
        // made (about 1 turn in 20 with the local 8B model), leaving the
        // game at the old place while the narration is at the new one.
        // Back it up: if the referee saw the player heading for an adjacent
        // place, nothing stopped them (no failed check), and the narration
        // does mention that place, count the move. Done before applying the
        // delta so objects introduced on arrival land in the new place.
        //
        // Two related corrections, in the same spirit:
        // - The narrator was told the destination is out of reach and that
        //   the player stays put. Whatever move the extraction pass reads
        //   into the prose (a tunnel "stretching ahead") is dropped.
        // - If the extraction pass names a place the map has never heard of
        //   ("Ember Hills", the region, instead of the "Cave Entrance" the
        //   player asked for), the referee's known, adjacent destination
        //   wins when the narration mentions it.
        if blocked {
            delta.moved_to = None;
        }
        let mut move_inferred = false;
        if let Some(destination) = intended.as_deref() {
            let attempt_failed = check.as_ref().is_some_and(|c| !c.success);
            let unknown_proposal = delta
                .moved_to
                .as_deref()
                .is_some_and(|place| self.state.find_location(place).is_none());
            if (delta.moved_to.is_none() || unknown_proposal)
                && !attempt_failed
                && crate::changes::mentions_name(&narration, destination)
            {
                if unknown_proposal {
                    // That description belonged to the wrong place.
                    delta.place_description = None;
                }
                delta.moved_to = Some(destination.to_string());
                move_inferred = true;
            }
        }
        let changes = delta.apply_to(&mut self.state);
        let move_inferred = move_inferred && changes.moved_to.is_some();

        // Off-screen NPCs carry on along their patrol routes.
        self.state.advance_patrols();

        Ok(TurnResult {
            narration,
            changes,
            extraction_error,
            check,
            travel,
            move_inferred,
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
            ..Default::default()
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
            ..Default::default()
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

    /// Plays the referee (always proposes travel to `travel_to`) and records
    /// what the narrator was told.
    struct TravelGenerator {
        travel_to: &'static str,
        assessed: usize,
        narrator_was_told: Option<Journey>,
    }

    impl StoryGenerator for TravelGenerator {
        fn generate(
            &mut self,
            _state: &GameState,
            _player_input: &str,
            _check: Option<&CheckOutcome>,
        ) -> Result<String> {
            Ok("You set off.".to_string())
        }

        fn generate_with_rulings(
            &mut self,
            _state: &GameState,
            _player_input: &str,
            _check: Option<&CheckOutcome>,
            journey: Option<&Journey>,
        ) -> Result<String> {
            self.narrator_was_told = journey.cloned();
            Ok("You set off.".to_string())
        }

        fn assess_action(&mut self, _state: &GameState, _input: &str) -> Result<ActionCheck> {
            self.assessed += 1;
            Ok(ActionCheck {
                travel_to: Some(self.travel_to.to_string()),
                ..Default::default()
            })
        }
    }

    /// Ember Hills with a stat-less player, standing in the tunnel (so the
    /// watchtower is two steps away).
    fn tunnel_session(travel_to: &'static str) -> StorySession<TravelGenerator> {
        use crate::scenario::Scenario;

        let mut scenario =
            Scenario::from_toml_str(include_str!("../scenarios/ember_hills.toml")).unwrap();
        scenario.player.stats.clear();
        let generator = TravelGenerator {
            travel_to,
            assessed: 0,
            narrator_was_told: None,
        };
        let mut session = scenario.into_session(generator);
        session.state_mut().move_player("Winding Tunnel", None);
        session
    }

    #[test]
    fn an_out_of_reach_destination_becomes_a_ruling_the_narrator_is_given() {
        let mut session = tunnel_session("old watchtower");

        let turn = session.act_detailed("I climb the old watchtower.").unwrap();

        // The referee ran even though the player has no stats: there is a map.
        assert_eq!(session.generator.assessed, 1);
        let ruling = turn.travel.expect("travel ruling");
        assert_eq!(ruling.destination, "Old Watchtower");
        assert_eq!(ruling.from, "Winding Tunnel");
        assert_eq!(
            session.generator.narrator_was_told,
            Some(Journey::Blocked(ruling))
        );
        assert!(turn.check.is_none());
    }

    #[test]
    fn reachable_and_unknown_destinations_get_no_ruling() {
        for place in ["Cave Entrance", "Winding Tunnel", "Hidden Grotto"] {
            let mut session = tunnel_session(place);

            let turn = session.act_detailed("I go.").unwrap();

            assert!(turn.travel.is_none(), "{place}");
            assert!(session.generator.narrator_was_told.is_none(), "{place}");
        }
    }

    #[test]
    fn setting_off_tells_the_narrator_who_stays_behind() {
        use crate::scenario::Scenario;

        let scenario =
            Scenario::from_toml_str(include_str!("../scenarios/ember_hills.toml")).unwrap();
        let generator = TravelGenerator {
            travel_to: "Winding Tunnel",
            assessed: 0,
            narrator_was_told: None,
        };
        // Start at the entrance, where Old Man Rue is.
        let mut session = scenario.into_session(generator);

        let turn = session.act_detailed("I head into the tunnel.").unwrap();

        let Some(Journey::Leaving(departure)) = session.generator.narrator_was_told.clone() else {
            panic!("narrator was not told who stays");
        };
        assert_eq!(departure.from, "Cave Entrance");
        assert_eq!(departure.destination, "Winding Tunnel");
        assert_eq!(departure.staying, vec!["Old Man Rue"]);
        // Not a blocked trip, so no travel ruling is reported, and the move
        // itself still comes from the extraction pass, not from this note.
        assert!(turn.travel.is_none());
    }

    /// A referee that sees the player heading into the tunnel, a narrator
    /// that writes `narration`, and an extraction pass that reports nothing
    /// (or fails): the "extraction missed the move" situation.
    struct MissedMove {
        narration: &'static str,
        assessment: ActionCheck,
        extraction: Option<StateDelta>, // None = the pass fails
    }

    impl MissedMove {
        fn into_tunnel(narration: &'static str) -> Self {
            Self {
                narration,
                assessment: ActionCheck {
                    travel_to: Some("Winding Tunnel".to_string()),
                    ..Default::default()
                },
                extraction: Some(StateDelta::default()),
            }
        }
    }

    impl StoryGenerator for MissedMove {
        fn generate(
            &mut self,
            _state: &GameState,
            _player_input: &str,
            _check: Option<&CheckOutcome>,
        ) -> Result<String> {
            Ok(self.narration.to_string())
        }

        fn assess_action(&mut self, _state: &GameState, _input: &str) -> Result<ActionCheck> {
            Ok(self.assessment.clone())
        }

        fn extract_changes(
            &mut self,
            _state: &GameState,
            _input: &str,
            _narration: &str,
        ) -> Result<StateDelta> {
            self.extraction
                .clone()
                .ok_or_else(|| StoryError::Inference("boom".to_string()))
        }
    }

    fn ember_session(generator: MissedMove) -> StorySession<MissedMove> {
        use crate::scenario::Scenario;
        Scenario::from_toml_str(include_str!("../scenarios/ember_hills.toml"))
            .unwrap()
            .into_session(generator)
    }

    #[test]
    fn a_move_the_extraction_pass_missed_is_inferred_from_the_referee_and_narration() {
        let mut session = ember_session(MissedMove::into_tunnel(
            "You duck into the Winding Tunnel and the torchlight fades.",
        ));

        let turn = session.act_detailed("I head into the tunnel.").unwrap();

        assert_eq!(turn.changes.moved_to.as_deref(), Some("Winding Tunnel"));
        assert!(turn.move_inferred);
        assert_eq!(session.state().current_location.as_deref(), Some("Winding Tunnel"));
        // The scene's objects came along (the tunnel's authored lantern).
        assert!(session.state().scene_objects.contains(&"rusty lantern".to_string()));
    }

    #[test]
    fn an_extraction_failure_still_gets_the_move() {
        let mut generator = MissedMove::into_tunnel("You step into the winding tunnel.");
        generator.extraction = None;
        let mut session = ember_session(generator);

        let turn = session.act_detailed("I go in.").unwrap();

        assert!(turn.extraction_error.is_some());
        assert!(turn.move_inferred);
        assert_eq!(session.state().current_location.as_deref(), Some("Winding Tunnel"));
    }

    #[test]
    fn no_move_is_inferred_when_the_narration_never_goes_there() {
        // A referee misfire: the player only looked at the tunnel.
        let mut session = ember_session(MissedMove::into_tunnel(
            "You squint at the dark opening, but the cave mouth keeps you here.",
        ));

        let turn = session.act_detailed("I look at the tunnel.").unwrap();

        assert!(!turn.move_inferred);
        assert!(turn.changes.moved_to.is_none());
        assert_eq!(session.state().current_location.as_deref(), Some("Cave Entrance"));
    }

    #[test]
    fn no_move_is_inferred_after_a_failed_check() {
        let mut generator = MissedMove::into_tunnel("You fail to force your way into the Winding Tunnel.");
        generator.assessment.stat = Some("strength".to_string());
        generator.assessment.difficulty = Some(25.0); // Kael has 12
        let mut session = ember_session(generator);

        let turn = session.act_detailed("I force my way into the tunnel.").unwrap();

        assert!(turn.check.is_some_and(|c| !c.success));
        assert!(!turn.move_inferred);
        assert_eq!(session.state().current_location.as_deref(), Some("Cave Entrance"));
    }

    #[test]
    fn a_place_the_map_has_never_heard_of_loses_to_the_referees_known_destination() {
        // The shape of a real failure: the player went to a known, adjacent
        // place, but extraction named the surrounding region instead.
        let mut generator = MissedMove::into_tunnel("You duck into the Winding Tunnel.");
        generator.extraction = Some(StateDelta {
            moved_to: Some("Ember Hills".to_string()),
            place_description: Some("Rolling, ember-colored hills.".to_string()),
            ..Default::default()
        });
        let mut session = ember_session(generator);

        let turn = session.act_detailed("I head into the tunnel.").unwrap();

        assert_eq!(session.state().current_location.as_deref(), Some("Winding Tunnel"));
        assert!(turn.move_inferred);
        assert!(session.state().find_location("Ember Hills").is_none());
        // The region's description did not leak onto the tunnel.
        assert_eq!(
            session.state().current_location().unwrap().description,
            "A narrow, dripping tunnel that slopes down into the dark."
        );
    }

    #[test]
    fn a_known_place_named_by_extraction_is_not_overridden() {
        let mut generator = MissedMove::into_tunnel("You duck into the Winding Tunnel.");
        generator.extraction = Some(StateDelta {
            moved_to: Some("Rue's Hut".to_string()),
            ..Default::default()
        });
        let mut session = ember_session(generator);

        let turn = session.act_detailed("I head somewhere.").unwrap();

        assert_eq!(session.state().current_location.as_deref(), Some("Rue's Hut"));
        assert!(!turn.move_inferred);
    }

    #[test]
    fn a_blocked_journey_drops_any_move_extraction_reads_into_the_prose() {
        // The player asks for the far watchtower from the tunnel (blocked).
        let mut generator = MissedMove::into_tunnel("You think about the watchtower.");
        generator.assessment.travel_to = Some("Old Watchtower".to_string());
        generator.extraction = Some(StateDelta {
            moved_to: Some("Cave Entrance".to_string()),
            ..Default::default()
        });
        let mut session = ember_session(generator);
        session.state_mut().move_player("Winding Tunnel", None);

        let turn = session.act_detailed("I go to the old watchtower.").unwrap();

        assert!(turn.travel.is_some());
        assert!(turn.changes.moved_to.is_none());
        assert_eq!(session.state().current_location.as_deref(), Some("Winding Tunnel"));
    }

    #[test]
    fn a_move_the_extraction_pass_did_report_is_not_flagged_as_inferred() {
        let mut generator = MissedMove::into_tunnel("You enter the Winding Tunnel.");
        generator.extraction = Some(StateDelta {
            moved_to: Some("Winding Tunnel".to_string()),
            ..Default::default()
        });
        let mut session = ember_session(generator);

        let turn = session.act_detailed("I go in.").unwrap();

        assert_eq!(turn.changes.moved_to.as_deref(), Some("Winding Tunnel"));
        assert!(!turn.move_inferred);
    }

    #[test]
    fn an_introduced_presence_persists_and_is_left_behind_like_any_npc() {
        use crate::changes::NewCharacter;
        let mut generator = MissedMove::into_tunnel("You go into the Winding Tunnel.");
        generator.extraction = Some(StateDelta {
            moved_to: Some("Winding Tunnel".to_string()),
            new_characters: vec![NewCharacter::Described {
                name: "the huddled figure".to_string(),
                description: Some("a still figure in the shadows".to_string()),
            }],
            ..Default::default()
        });
        let mut session = ember_session(generator);

        let turn = session.act_detailed("I head into the tunnel.").unwrap();

        // It appeared in the place the player just entered...
        assert_eq!(turn.changes.introduced, vec!["huddled figure"]);
        let here: Vec<String> = session
            .state()
            .characters_here()
            .iter()
            .map(|c| c.name.clone())
            .collect();
        assert!(here.contains(&"huddled figure".to_string()));
        // ...and survives a save/load round trip as an emergent character.
        let restored = StorySession::<MissedMove>::state_from_json(&session.to_json().unwrap()).unwrap();
        assert!(restored.characters.iter().any(|c| c.emergent && c.name == "huddled figure"));

        // Going back to the entrance leaves it in the tunnel.
        session.state_mut().move_player("Cave Entrance", None);
        let here: Vec<String> = session
            .state()
            .characters_here()
            .iter()
            .map(|c| c.name.clone())
            .collect();
        assert!(!here.contains(&"huddled figure".to_string()));
    }

    #[test]
    fn without_stats_or_a_map_the_referee_is_not_asked() {
        let generator = TravelGenerator {
            travel_to: "Anywhere",
            assessed: 0,
            narrator_was_told: None,
        };
        let mut session = StorySession::new("A quiet clearing", generator);
        session.add_character(Character::player("Aada", "A herbalist"));

        let turn = session.act_detailed("I go to Anywhere.").unwrap();

        assert_eq!(session.generator.assessed, 0);
        assert!(turn.travel.is_none());
    }

    #[test]
    fn a_turn_can_move_the_player_and_patrols_advance_off_screen() {
        use crate::scenario::Scenario;

        let scenario = Scenario::from_toml_str(include_str!("../scenarios/ember_hills.toml")).unwrap();
        let generator = ScriptedGenerator {
            delta: StateDelta {
                moved_to: Some("Winding Tunnel".to_string()),
                ..Default::default()
            },
            fail_extraction: false,
        };
        let mut session = scenario.into_session(generator);
        let rue_at = |s: &StorySession<ScriptedGenerator>| {
            s.state()
                .characters
                .iter()
                .find(|c| c.name == "Old Man Rue")
                .and_then(|c| c.location.clone())
        };
        assert_eq!(rue_at(&session).as_deref(), Some("Cave Entrance"));

        let turn = session.act_detailed("I head down the tunnel.").unwrap();
        assert_eq!(turn.changes.moved_to.as_deref(), Some("Winding Tunnel"));
        assert_eq!(session.state().current_location.as_deref(), Some("Winding Tunnel"));

        // The scripted delta says "Winding Tunnel" every turn (already
        // there: ignored). Rue is off-screen, so after enough turns the
        // patrol takes him to his hut - and nothing has to be told about it.
        for _ in 1..crate::world::PATROL_PERIOD {
            session.act_detailed("I wait.").unwrap();
        }
        assert_eq!(rue_at(&session).as_deref(), Some("Rue's Hut"));
        assert!(session.state().characters_here().is_empty());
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
