//! Stat-based rulings on what the player attempts.
//!
//! Without this, the narrator will happily let a frail scholar hoist a
//! grown man overhead, because the player said so and agreeing is the path
//! of least resistance. Here a short "referee" model call looks at the
//! player's action and the character's stats and *proposes* which stat the
//! action depends on and how hard it is (`ActionCheck`). Plain Rust then
//! decides the outcome by comparing the two (`ActionCheck::resolve`), and the
//! result goes to the narrator as a ruling it has to follow. The model
//! judges the difficulty; it never decides whether the attempt succeeds.

use serde::Deserialize;

use crate::domain::GameState;

/// Difficulty is on the same scale as the stats themselves. These bounds
/// just keep a runaway model answer from becoming an unwinnable (or
/// meaningless) check.
const MIN_DIFFICULTY: f64 = 1.0;
const MAX_DIFFICULTY: f64 = 30.0;

/// The referee's proposal for one action: which of the character's stats
/// it depends on, and how demanding it is. Both `None` means "no check
/// needed" (looking around, talking, anything any adult could do).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct ActionCheck {
    #[serde(default)]
    pub stat: Option<String>,
    #[serde(default)]
    pub difficulty: Option<f64>,
    /// The place the player is trying to go to, if the action is travel to
    /// a different place (only asked for when the session tracks places).
    /// Held against the map by `GameState::resolve_travel`.
    #[serde(default)]
    pub travel_to: Option<String>,
}

/// A check that was actually performed: the stat, its value, the
/// difficulty it was held against, and the verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckOutcome {
    pub stat: String,
    pub value: i32,
    pub difficulty: i32,
    pub success: bool,
}

impl ActionCheck {
    /// Pull an `ActionCheck` out of raw model output - everything from the
    /// first `{` to the last `}`, since models like to wrap JSON in prose
    /// or a code fence. `None` if there's no parseable JSON object.
    pub fn parse_lenient(raw: &str) -> Option<Self> {
        let start = raw.find('{')?;
        let end = raw.rfind('}')?;
        if end < start {
            return None;
        }
        serde_json::from_str(&raw[start..=end]).ok()
    }

    /// Hold the proposal against the player character's real stats.
    ///
    /// Fixed threshold, no randomness: the attempt succeeds exactly when
    /// the stat meets the difficulty. Returns `None` - meaning "no check,
    /// narrate normally" - when there's nothing sound to check: no stat or
    /// difficulty proposed, no player character, or a stat the character
    /// doesn't actually have (the model made it up).
    pub fn resolve(&self, state: &GameState) -> Option<CheckOutcome> {
        let wanted = self.stat.as_deref()?.trim();
        if wanted.is_empty() {
            return None;
        }
        let difficulty = self.difficulty?;
        if !difficulty.is_finite() {
            return None;
        }
        let difficulty = difficulty.round().clamp(MIN_DIFFICULTY, MAX_DIFFICULTY) as i32;

        let player = state.player_character()?;
        let (name, value) = player
            .stats
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(wanted))?;

        Some(CheckOutcome {
            stat: name.clone(),
            value: *value,
            difficulty,
            success: *value >= difficulty,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::Character;

    fn state_with_stats(stats: &[(&str, i32)]) -> GameState {
        let mut state = GameState::new("A torchlit cave entrance");
        let mut kael = Character::player("Kael", "A cautious ranger");
        for (name, value) in stats {
            kael.stats.insert(name.to_string(), *value);
        }
        state.characters.push(kael);
        state
    }

    fn check(stat: &str, difficulty: f64) -> ActionCheck {
        ActionCheck {
            stat: Some(stat.to_string()),
            difficulty: Some(difficulty),
            ..Default::default()
        }
    }

    #[test]
    fn parse_lenient_reads_json_inside_prose_and_handles_no_check() {
        let raw = "Here you go:\n```json\n{\"stat\": \"strength\", \"difficulty\": 14}\n```";
        let parsed = ActionCheck::parse_lenient(raw).unwrap();
        assert_eq!(parsed, check("strength", 14.0));

        let none = ActionCheck::parse_lenient("{\"stat\": null, \"difficulty\": null}").unwrap();
        assert_eq!(none, ActionCheck::default());

        assert!(ActionCheck::parse_lenient("no json here").is_none());
    }

    #[test]
    fn travel_to_is_optional_and_may_sit_next_to_a_check() {
        let both = ActionCheck::parse_lenient(
            "{\"stat\": \"agility\", \"difficulty\": 13, \"travel_to\": \"Old Watchtower\"}",
        )
        .unwrap();
        assert_eq!(both.travel_to.as_deref(), Some("Old Watchtower"));
        assert_eq!(both.stat.as_deref(), Some("agility"));

        let null = ActionCheck::parse_lenient("{\"stat\": null, \"travel_to\": null}").unwrap();
        assert_eq!(null, ActionCheck::default());
        // Old-style two-key replies still parse.
        assert!(ActionCheck::parse_lenient("{\"stat\": null, \"difficulty\": null}")
            .unwrap()
            .travel_to
            .is_none());
    }

    #[test]
    fn meeting_the_difficulty_succeeds_and_falling_short_fails() {
        let state = state_with_stats(&[("strength", 12)]);

        let pass = check("strength", 12.0).resolve(&state).unwrap();
        assert!(pass.success);
        assert_eq!((pass.value, pass.difficulty), (12, 12));

        let fail = check("strength", 13.0).resolve(&state).unwrap();
        assert!(!fail.success);
    }

    #[test]
    fn stat_names_match_case_insensitively_and_keep_the_characters_spelling() {
        let state = state_with_stats(&[("Strength", 15)]);
        let outcome = check("strength", 10.0).resolve(&state).unwrap();
        assert_eq!(outcome.stat, "Strength");
        assert!(outcome.success);
    }

    #[test]
    fn no_check_when_there_is_nothing_sound_to_check() {
        let state = state_with_stats(&[("strength", 12)]);

        // The model invented a stat the character doesn't have.
        assert!(check("charisma", 10.0).resolve(&state).is_none());
        // No stat, or no difficulty, proposed.
        assert!(ActionCheck::default().resolve(&state).is_none());
        assert!(
            ActionCheck {
                stat: Some("strength".to_string()),
                difficulty: None,
                ..Default::default()
            }
            .resolve(&state)
            .is_none()
        );
        // Blank stat name, nonsense difficulty.
        assert!(check("  ", 10.0).resolve(&state).is_none());
        assert!(check("strength", f64::NAN).resolve(&state).is_none());
        // No player character at all.
        assert!(check("strength", 10.0).resolve(&GameState::new("Empty")).is_none());
    }

    #[test]
    fn difficulty_is_rounded_and_clamped() {
        let state = state_with_stats(&[("strength", 12)]);
        assert_eq!(check("strength", 13.6).resolve(&state).unwrap().difficulty, 14);
        assert_eq!(check("strength", 400.0).resolve(&state).unwrap().difficulty, 30);
        assert_eq!(check("strength", -5.0).resolve(&state).unwrap().difficulty, 1);
    }
}
