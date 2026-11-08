//! Core domain types shared by the game logic and the story generator.
//!
//! These are deliberately plain data - no behavior tied to the LLM backend
//! lives here, so game logic can be unit-tested without ever loading a model.

use serde::{Deserialize, Serialize};

/// A character in the story - can be the player, an NPC, or a monster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Character {
    pub name: String,
    pub description: String,
    pub traits: Vec<String>,
    pub inventory: Vec<String>,
    /// Numeric attributes (strength, HP, whatever a given story's mechanics
    /// call for) - e.g. `"strength" -> 14`.
    pub stats: std::collections::HashMap<String, i32>,
    /// Free-form string attributes that don't fit `stats`' numeric mold -
    /// gender, species, body type, and so on. Deliberately open-ended
    /// rather than a fixed set of fields: a GM engine has to handle
    /// anything from "a grizzled dwarf" to settings with no concept of
    /// gender at all, and a hardcoded enum would bake in an assumption
    /// about what categories exist. Two keys get special treatment
    /// elsewhere: `"pronouns"` (e.g. `"she/her"`, `"they/them"`) is surfaced
    /// directly in the system prompt by `prompt.rs`, so the model doesn't
    /// have to guess them from `description` - the same class of ambiguity
    /// that `is_player` exists to resolve for "who is you". Everything else
    /// here is purely for your own game logic (e.g. equipment tables) to
    /// look up by whatever key it needs. `#[serde(default)]` for the same
    /// old-save-file reason as `is_player`.
    #[serde(default)]
    pub attributes: std::collections::HashMap<String, String>,
    /// Marks this as the character the player controls - i.e. who "you"
    /// refers to in narration. Without this, the model has no way to tell
    /// the player's own character apart from an NPC in the scene, and will
    /// happily narrate them both as bystanders. `Character::new` builds an
    /// NPC (`is_player: false`); use `Character::player` for the one the
    /// player controls. `#[serde(default)]` keeps old save files without
    /// this field loading as `false` instead of failing to parse.
    #[serde(default)]
    pub is_player: bool,
    /// Name of the `Location` this character is at. `None` means unplaced:
    /// treated as present wherever the player is (the pre-locations
    /// behavior, and the fallback for sessions that do not track places).
    #[serde(default)]
    pub location: Option<String>,
    /// A companion / party member: goes wherever the player goes, taking
    /// precedence over `location` and `patrol`, until told otherwise.
    #[serde(default)]
    pub follows_player: bool,
    /// Fixed route of already-defined location names this character visits
    /// now and then (see `GameState::advance_patrols`). Empty = static.
    #[serde(default)]
    pub patrol: Vec<String>,
    /// Index into `patrol` of the stop the character is currently at.
    #[serde(default)]
    pub patrol_pos: usize,
    /// Introduced by the narration during play (a "huddled figure", a
    /// "raspy voice") rather than authored in the scenario. Tracked so such
    /// presences stay put and consistent, and cleaned up when they leave.
    #[serde(default)]
    pub emergent: bool,
}

impl Character {
    /// Build an NPC, monster, or other character the player doesn't
    /// control. For the player's own character, use `Character::player`
    /// instead - the distinction is what lets the model resolve "you".
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            traits: Vec::new(),
            inventory: Vec::new(),
            stats: std::collections::HashMap::new(),
            attributes: std::collections::HashMap::new(),
            is_player: false,
            location: None,
            follows_player: false,
            patrol: Vec::new(),
            patrol_pos: 0,
            emergent: false,
        }
    }

    /// Build the character the player controls - the one "you" refers to
    /// in narration and in the player's own input.
    pub fn player(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            is_player: true,
            ..Self::new(name, description)
        }
    }

    /// Chainable setter for a free-form attribute, e.g.
    /// `Character::player("Kael", "...").with_attribute("pronouns", "he/him")`.
    /// Overwrites any existing value for the same key.
    pub fn with_attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }
}

/// One beat in the unfolding story: either something the player did/said,
/// or narration/dialogue produced by the generator in response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StoryEvent {
    /// Raw input from the player (an action, line of dialogue, or reaction).
    PlayerInput { text: String },
    /// Narration or NPC dialogue produced by the story generator.
    Narration { text: String },
}

impl StoryEvent {
    pub fn text(&self) -> &str {
        match self {
            StoryEvent::PlayerInput { text } => text,
            StoryEvent::Narration { text } => text,
        }
    }
}

/// A place in the world. Authored in a scenario, heard about in passing
/// (a *hint*: a name with no description yet), or invented by the narrator
/// when the player first walks somewhere new. Once a place has a
/// description it is canon and never rewritten, so it looks the same when
/// the player comes back.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Location {
    pub name: String,
    /// Empty until the place is fleshed out (authored, or captured from the
    /// narration on the first visit).
    #[serde(default)]
    pub description: String,
    /// Objects lying around here while the player is elsewhere. The place
    /// the player is in has its objects in `GameState::scene_objects`.
    #[serde(default)]
    pub objects: Vec<String>,
    /// Names of adjacent locations. Movement is adjacent-only; links are
    /// kept symmetric by `GameState::link`.
    #[serde(default)]
    pub exits: Vec<String>,
    #[serde(default)]
    pub visited: bool,
}

impl Location {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: String::new(),
            objects: Vec::new(),
            exits: Vec::new(),
            visited: false,
        }
    }

    /// Known only by name so far (a hint or a bare authored place).
    pub fn is_hint(&self) -> bool {
        self.description.trim().is_empty()
    }
}

/// The full state of an in-progress session: where things are, who's
/// involved, and what's happened so far.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameState {
    pub scene: String,
    pub characters: Vec<Character>,
    /// Notable physical objects currently in the scene that a character
    /// could pick up or use (e.g. "wall torches", "rusty key"). This is what
    /// makes picking things up checkable: an item the narrator never put in
    /// the scene can't simply be claimed by the player. Kept up to date by
    /// the per-turn change extraction (see `changes.rs`).
    /// `#[serde(default)]` so older save files without it still load.
    #[serde(default)]
    pub scene_objects: Vec<String>,
    /// Known places, when the scenario tracks them (empty otherwise, and
    /// the session behaves as before). See `world.rs` for the rules.
    #[serde(default)]
    pub locations: Vec<Location>,
    /// Name of the place the player is in; `None` when places are not
    /// tracked.
    #[serde(default)]
    pub current_location: Option<String>,
    /// Free-form world flags (e.g. "door_unlocked" -> "true") for tracking
    /// state that affects narration without a rigid schema.
    pub flags: std::collections::HashMap<String, String>,
    pub history: Vec<StoryEvent>,
}

impl GameState {
    pub fn new(scene: impl Into<String>) -> Self {
        Self {
            scene: scene.into(),
            characters: Vec::new(),
            scene_objects: Vec::new(),
            locations: Vec::new(),
            current_location: None,
            flags: std::collections::HashMap::new(),
            history: Vec::new(),
        }
    }

    pub fn push_event(&mut self, event: StoryEvent) {
        self.history.push(event);
    }

    /// The character marked `is_player: true`, if one has been added. At
    /// most one character should carry that marker; if several do (e.g.
    /// hand-edited save data), this returns the first.
    pub fn player_character(&self) -> Option<&Character> {
        self.characters.iter().find(|c| c.is_player)
    }

    /// Mutable access to the player's character - e.g. for a "name your
    /// character" or "describe yourself" prompt before play starts. See
    /// `player_character` for the "first match wins" caveat.
    pub fn player_character_mut(&mut self) -> Option<&mut Character> {
        self.characters.iter_mut().find(|c| c.is_player)
    }

    /// Returns the most recent `n` events - useful for building a bounded
    /// context window when prompting the model.
    pub fn recent_history(&self, n: usize) -> &[StoryEvent] {
        let start = self.history.len().saturating_sub(n);
        &self.history[start..]
    }
}
