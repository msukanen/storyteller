//! Data-driven session setup: a scene, the player's character, and any NPCs
//! or world flags, loaded from a TOML file instead of being hardcoded in
//! whichever frontend starts the session.
//!
//! This lives in the library (not the CLI) so any frontend can start a
//! session from the same file format. Saves (`StorySession::save_to_file`)
//! stay JSON - they're machine-written state; scenarios are hand-written
//! setup, where TOML's comments and multi-line strings earn their keep.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::domain::Character;
use crate::error::{Result, StoryError};
use crate::generator::StoryGenerator;
use crate::session::StorySession;

/// A character as written in a scenario file. Only `name` and `description`
/// are required; everything else defaults to empty.
#[derive(Debug, Clone, Deserialize)]
pub struct CharacterSpec {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub traits: Vec<String>,
    #[serde(default)]
    pub inventory: Vec<String>,
    #[serde(default)]
    pub stats: HashMap<String, i32>,
    #[serde(default)]
    pub attributes: HashMap<String, String>,
}

impl CharacterSpec {
    fn into_character(self, is_player: bool) -> Character {
        let mut character = if is_player {
            Character::player(self.name, self.description)
        } else {
            Character::new(self.name, self.description)
        };
        character.traits = self.traits;
        character.inventory = self.inventory;
        character.stats = self.stats;
        character.attributes = self.attributes;
        character
    }
}

/// Everything needed to start a fresh session.
#[derive(Debug, Clone, Deserialize)]
pub struct Scenario {
    pub scene: String,
    /// Notable objects present in the scene from the start (e.g.
    /// `["wall torches"]`) - things the player can pick up or use. More get
    /// added as the narrator introduces them during play.
    #[serde(default)]
    pub objects: Vec<String>,
    pub player: CharacterSpec,
    #[serde(default)]
    pub npcs: Vec<CharacterSpec>,
    #[serde(default)]
    pub flags: HashMap<String, String>,
}

impl Scenario {
    pub fn from_toml_str(text: &str) -> Result<Self> {
        toml::from_str(text)
            .map_err(|e| StoryError::Serialization(format!("failed to parse scenario: {e}")))
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_toml_str(&text)
    }

    /// Build a fresh session from this scenario: scene, player character
    /// (marked `is_player`), NPCs, and flags.
    pub fn into_session<G: StoryGenerator>(self, generator: G) -> StorySession<G> {
        let mut session = StorySession::new(self.scene, generator);
        session.state_mut().scene_objects = self.objects;
        session.add_character(self.player.into_character(true));
        for npc in self.npcs {
            session.add_character(npc.into_character(false));
        }
        for (key, value) in self.flags {
            session.set_flag(key, value);
        }
        session
    }
}

impl Default for Scenario {
    /// Built-in fallback so frontends work with zero files on disk. Mirrors
    /// `scenarios/ember_hills.toml`.
    fn default() -> Self {
        Self {
            scene: "A torchlit cave entrance deep in the Ember Hills".to_string(),
            objects: vec!["wall torches".to_string()],
            player: CharacterSpec {
                name: "Kael".to_string(),
                description: "A cautious ranger, low on arrows, more curious than brave"
                    .to_string(),
                traits: Vec::new(),
                inventory: Vec::new(),
                // Same modest stats as `scenarios/ember_hills.toml`, so the
                // stat-check referee has something to work with by default.
                stats: HashMap::from([("strength".to_string(), 12), ("agility".to_string(), 15)]),
                attributes: HashMap::new(),
            },
            npcs: Vec::new(),
            flags: HashMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::MockGenerator;

    #[test]
    fn minimal_scenario_only_needs_scene_and_player() {
        let scenario = Scenario::from_toml_str(
            r#"
            scene = "A quiet clearing"

            [player]
            name = "Aada"
            description = "A skittish herbalist"
            "#,
        )
        .unwrap();

        assert_eq!(scenario.scene, "A quiet clearing");
        assert!(scenario.npcs.is_empty());
        assert!(scenario.flags.is_empty());
    }

    #[test]
    fn full_scenario_builds_a_session_with_the_player_marked() {
        let scenario = Scenario::from_toml_str(
            r#"
            scene = "A torchlit cave entrance"
            objects = ["wall torches"]

            [flags]
            door_unlocked = "false"

            [player]
            name = "Kael"
            description = "A cautious ranger"
            inventory = ["shortbow", "three arrows"]

            [player.attributes]
            pronouns = "he/him"

            [player.stats]
            strength = 14

            [[npcs]]
            name = "Old Man Rue"
            description = "A hermit who lives nearby"
            "#,
        )
        .unwrap();

        let session = scenario.into_session(MockGenerator);
        let state = session.state();

        let player = state.player_character().unwrap();
        assert_eq!(player.name, "Kael");
        assert_eq!(player.attributes["pronouns"], "he/him");
        assert_eq!(player.stats["strength"], 14);
        assert_eq!(player.inventory.len(), 2);

        assert_eq!(state.scene_objects, vec!["wall torches"]);
        assert_eq!(state.characters.len(), 2);
        assert!(!state.characters[1].is_player);
        assert_eq!(state.flags["door_unlocked"], "false");
    }

    #[test]
    fn missing_required_field_is_an_error_not_a_panic() {
        let result = Scenario::from_toml_str(r#"scene = "No player here""#);
        assert!(result.is_err());
    }

    #[test]
    fn shipped_example_scenario_parses() {
        let text = include_str!("../scenarios/ember_hills.toml");
        Scenario::from_toml_str(text).unwrap();
    }
}
