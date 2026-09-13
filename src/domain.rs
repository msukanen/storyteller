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
}

impl Character {
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            traits: Vec::new(),
            inventory: Vec::new(),
            stats: std::collections::HashMap::new(),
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

    /// Returns the most recent `n` events - useful for building a bounded
    /// context window when prompting the model.
    pub fn recent_history(&self, n: usize) -> &[StoryEvent] {
        let start = self.history.len().saturating_sub(n);
        &self.history[start..]
    }
}
