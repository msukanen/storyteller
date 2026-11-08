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

use crate::domain::{Character, GameState, Location};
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
    /// Where an NPC starts (a location name). Defaults to the first stop of
    /// their `patrol`, or else the starting location.
    #[serde(default)]
    pub location: Option<String>,
    /// Starts out as a party member who travels with the player.
    #[serde(default)]
    pub follows_player: bool,
    /// Fixed route of location names visited now and then; empty = static.
    #[serde(default)]
    pub patrol: Vec<String>,
}

/// A place as written in a scenario file. Only `name` is required: a bare
/// name is a *hint* - somewhere the player may have heard of, which the
/// narrator fleshes out on the first visit.
#[derive(Debug, Clone, Deserialize)]
pub struct LocationSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub objects: Vec<String>,
    /// Adjacent places, by name. Links are two-way: listing B under A is
    /// enough for B to lead back to A.
    #[serde(default)]
    pub exits: Vec<String>,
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
        character.location = self.location;
        character.follows_player = self.follows_player;
        character.patrol = self.patrol;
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
    /// Name of the place the scene is set in. Required when `[[locations]]`
    /// are given; without either, the session does not track places.
    #[serde(default)]
    pub location: Option<String>,
    #[serde(default)]
    pub locations: Vec<LocationSpec>,
    pub player: CharacterSpec,
    #[serde(default)]
    pub npcs: Vec<CharacterSpec>,
    #[serde(default)]
    pub flags: HashMap<String, String>,
}

impl Scenario {
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let scenario: Self = toml::from_str(text)
            .map_err(|e| StoryError::Serialization(format!("failed to parse scenario: {e}")))?;
        scenario.validate()?;
        Ok(scenario)
    }

    /// Catch map mistakes up front (a typo in an exit name would otherwise
    /// silently strand the player): places need a start, names must be
    /// unique, and every exit / NPC location / patrol stop must name a
    /// place that exists.
    fn validate(&self) -> Result<()> {
        let bad = |msg: String| Err(StoryError::Serialization(format!("invalid scenario: {msg}")));
        if self.locations.is_empty() && self.location.is_none() {
            return Ok(());
        }
        let Some(start) = &self.location else {
            return bad("`[[locations]]` need a starting `location = \"name\"`".to_string());
        };

        let mut known: Vec<&str> = vec![start.as_str()];
        for spec in &self.locations {
            let duplicates = self
                .locations
                .iter()
                .filter(|l| l.name.eq_ignore_ascii_case(&spec.name))
                .count();
            if duplicates > 1 {
                return bad(format!("duplicate location \"{}\"", spec.name));
            }
            if !known.iter().any(|k| k.eq_ignore_ascii_case(&spec.name)) {
                known.push(&spec.name);
            }
        }
        let exists = |name: &str| known.iter().any(|k| k.eq_ignore_ascii_case(name));

        for spec in &self.locations {
            if let Some(exit) = spec.exits.iter().find(|e| !exists(e)) {
                return bad(format!(
                    "\"{}\" has an exit to unknown location \"{exit}\"",
                    spec.name
                ));
            }
        }
        for npc in &self.npcs {
            let mut places = npc.location.iter().chain(npc.patrol.iter());
            if let Some(place) = places.find(|p| !exists(p)) {
                return bad(format!("{} refers to unknown location \"{place}\"", npc.name));
            }
        }
        Ok(())
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_toml_str(&text)
    }

    /// Build a fresh session from this scenario: scene, player character
    /// (marked `is_player`), NPCs, and flags.
    pub fn into_session<G: StoryGenerator>(self, generator: G) -> StorySession<G> {
        let mut session = StorySession::new(self.scene.clone(), generator);
        session.state_mut().scene_objects = self.objects.clone();
        if let Some(start) = &self.location {
            self.build_map(session.state_mut(), start);
        }
        let start = session.state().current_location.clone();

        let mut player = self.player.into_character(true);
        player.location = start.clone();
        session.add_character(player);
        for npc in self.npcs {
            let mut character = npc.into_character(false);
            if start.is_some() {
                // Placement: explicit location, else the first patrol stop,
                // else the starting location.
                let home = character
                    .location
                    .clone()
                    .or_else(|| character.patrol.first().cloned())
                    .or_else(|| start.clone());
                character.patrol_pos = character
                    .patrol
                    .iter()
                    .position(|p| Some(p.to_lowercase()) == home.as_ref().map(|h| h.to_lowercase()))
                    .unwrap_or(0);
                character.location = home;
            }
            session.add_character(character);
        }
        for (key, value) in self.flags {
            session.set_flag(key, value);
        }
        session
    }
}

impl Scenario {
    /// Fill in the state's map from `[[locations]]`: the starting place
    /// (created from `scene` if the file doesn't list it) plus everything
    /// else, with exits made two-way.
    fn build_map(&self, state: &mut GameState, start: &str) {
        for spec in &self.locations {
            let mut location = Location::new(spec.name.clone());
            location.description = spec.description.clone();
            location.objects = spec.objects.clone();
            location.exits = Vec::new();
            state.locations.push(location);
        }
        let start_idx = match state.find_location(start) {
            Some(i) => i,
            None => {
                state.locations.push(Location::new(start));
                state.locations.len() - 1
            }
        };
        for (i, spec) in self.locations.iter().enumerate() {
            for exit in &spec.exits {
                if let Some(j) = state.find_location(exit) {
                    state.link(i, j);
                }
            }
        }

        // The player starts here: the scene text describes it, and its
        // objects are the scene's objects rather than stashed ones.
        let start_loc = &mut state.locations[start_idx];
        if start_loc.description.trim().is_empty() {
            start_loc.description = self.scene.clone();
        }
        start_loc.visited = true;
        let extra = std::mem::take(&mut start_loc.objects);
        let name = start_loc.name.clone();
        for object in extra {
            if !state.scene_objects.contains(&object) {
                state.scene_objects.push(object);
            }
        }
        state.current_location = Some(name);
    }
}

impl Default for Scenario {
    /// Built-in fallback so frontends work with zero files on disk. Mirrors
    /// `scenarios/ember_hills.toml`.
    fn default() -> Self {
        Self {
            scene: "A torchlit cave entrance deep in the Ember Hills".to_string(),
            objects: vec!["wall torches".to_string()],
            location: None,
            locations: Vec::new(),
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
                location: None,
                follows_player: false,
                patrol: Vec::new(),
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

    const MAP_SCENARIO: &str = r#"
        scene = "A torchlit cave entrance"
        objects = ["wall torches"]
        location = "Cave Entrance"

        [[locations]]
        name = "Tunnel"
        description = "A low, damp tunnel"
        objects = ["rusty lantern"]
        exits = ["Cave Entrance", "Cavern"]

        [[locations]]
        name = "Cavern"

        [player]
        name = "Kael"
        description = "A ranger"

        [[npcs]]
        name = "Rue"
        description = "A hermit"

        [[npcs]]
        name = "Garrick"
        description = "A patrolling guard"
        patrol = ["Tunnel", "Cavern"]

        [[npcs]]
        name = "Mira"
        description = "A friendly scout"
        follows_player = true
        "#;

    #[test]
    fn locations_build_a_two_way_map_starting_at_the_scene() {
        let session = Scenario::from_toml_str(MAP_SCENARIO)
            .unwrap()
            .into_session(MockGenerator);
        let state = session.state();

        assert_eq!(state.current_location.as_deref(), Some("Cave Entrance"));
        let entrance = state.current_location().unwrap();
        // The start isn't listed in the file: created from `scene`, linked
        // back by the Tunnel's exit.
        assert_eq!(entrance.description, "A torchlit cave entrance");
        assert!(entrance.visited);
        assert_eq!(entrance.exits, vec!["Tunnel"]);
        assert_eq!(state.scene_objects, vec!["wall torches"]);

        let tunnel = &state.locations[state.find_location("Tunnel").unwrap()];
        assert_eq!(tunnel.exits, vec!["Cave Entrance", "Cavern"]);
        // A bare name is a hint until visited.
        let cavern = &state.locations[state.find_location("Cavern").unwrap()];
        assert!(cavern.is_hint());
        assert_eq!(cavern.exits, vec!["Tunnel"]);
    }

    #[test]
    fn npcs_are_placed_by_location_then_patrol_then_start() {
        let session = Scenario::from_toml_str(MAP_SCENARIO)
            .unwrap()
            .into_session(MockGenerator);
        let at = |name: &str| {
            session
                .state()
                .characters
                .iter()
                .find(|c| c.name == name)
                .unwrap()
                .location
                .clone()
        };

        assert_eq!(at("Kael").as_deref(), Some("Cave Entrance"));
        assert_eq!(at("Rue").as_deref(), Some("Cave Entrance"));
        assert_eq!(at("Garrick").as_deref(), Some("Tunnel"));
        assert!(session.state().characters.iter().any(|c| c.name == "Mira" && c.follows_player));
        // Only the party member and the unmoving hermit are with Kael.
        let here: Vec<_> = session.state().characters_here().iter().map(|c| c.name.clone()).collect();
        assert_eq!(here, vec!["Rue", "Mira"]);
    }

    #[test]
    fn a_scenario_without_locations_does_not_track_places() {
        let session = Scenario::default().into_session(MockGenerator);

        assert!(session.state().locations.is_empty());
        assert!(session.state().current_location.is_none());
    }

    #[test]
    fn map_mistakes_are_caught_when_the_scenario_loads() {
        let with = |extra: &str| {
            format!(
                "scene = \"s\"\nlocation = \"Hall\"\n{extra}\n[player]\nname = \"K\"\ndescription = \"d\"\n"
            )
        };
        // Exit to a place that does not exist.
        assert!(Scenario::from_toml_str(&with("[[locations]]\nname = \"A\"\nexits = [\"Nowhere\"]")).is_err());
        // Duplicate names.
        assert!(Scenario::from_toml_str(&with("[[locations]]\nname = \"A\"\n[[locations]]\nname = \"a\"")).is_err());
        // Patrol through an unknown place.
        assert!(Scenario::from_toml_str(
            &with("[[locations]]\nname = \"A\"\n[[npcs]]\nname = \"G\"\ndescription = \"d\"\npatrol = [\"B\"]")
        )
        .is_err());
        // Locations without a starting `location`.
        assert!(Scenario::from_toml_str(
            "scene = \"s\"\n[[locations]]\nname = \"A\"\n[player]\nname = \"K\"\ndescription = \"d\"\n"
        )
        .is_err());
        // The same map, correct.
        assert!(Scenario::from_toml_str(&with("[[locations]]\nname = \"A\"\nexits = [\"Hall\"]")).is_ok());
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
