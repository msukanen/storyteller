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
    pub stats: std::collections::HashMap<String, i32>,
    /// Marks this as the character the player controls - i.e. who "you"
    /// refers to in narration. Without this, the model has no way to tell
    /// the player's own character apart from an NPC in the scene, and will
    /// happily narrate them both as bystanders. `Character::new` builds an
    /// NPC (`is_player: false`); use `Character::player` for the one the
    /// player controls. `#[serde(default)]` keeps old save files without
    /// this field loading as `false` instead of failing to parse.
    #[serde(default)]
    pub is_player: bool,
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
            is_player: false,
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

/// The full state of an in-progress session: where things are, who's
/// involved, and what's happened so far.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameState {
    pub scene: String,
    pub characters: Vec<Character>,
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

    /// Returns the most recent `n` events - useful for building a bounded
    /// context window when prompting the model.
    pub fn recent_history(&self, n: usize) -> &[StoryEvent] {
        let start = self.history.len().saturating_sub(n);
        &self.history[start..]
    }
}
