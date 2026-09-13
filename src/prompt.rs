//! Prompt construction, kept separate from inference code so you can iterate
//! on wording without touching the model-loading/backend logic.
//!
//! This builds a role-tagged message list rather than a single flat string,
//! because instruct models are trained against a specific chat template
//! (system/user/assistant turns with special role tokens) - feeding them a
//! hand-rolled "Player: ...\nNarrator:" string works but leaves the model
//! unable to reliably signal "this turn is done", since that signal is tied
//! to the template it was trained on. `generator.rs` converts this into the
//! model's actual chat template via `LlamaModel::apply_chat_template`.

use crate::domain::{GameState, StoryEvent};

/// How many recent events to include as context. Local models have finite
/// context windows, so this is a naive sliding window - swap in
/// summarization later if sessions run long.
const HISTORY_WINDOW: usize = 12;

const SYSTEM_PROMPT: &str = "You are a game master narrating an interactive story. \
Respond in 2-3 vivid paragraphs. Stay in character as narrator, never break \
the fourth wall, and leave room for the player to act next.";

/// A chat turn's role. Deliberately not `llama_cpp_2::model::LlamaChatMessage`
/// - keeping this backend-agnostic means swapping inference backends later
/// doesn't require touching prompt-building code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

impl ChatRole {
    /// The role name most chat templates expect. If a model's template uses
    /// different role names, this is the place to special-case it.
    pub fn as_str(&self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

/// Build the message list sent to the model: one system message (scene +
/// characters + GM instructions), the recent history as alternating
/// user/assistant turns, and the player's latest input as the final user
/// turn.
pub fn build_chat_messages(state: &GameState, player_input: &str) -> Vec<ChatMessage> {
    let mut system = String::new();
    system.push_str(SYSTEM_PROMPT);
    system.push_str("\n\n");
    system.push_str(&format!("Scene: {}\n", state.scene));
    if !state.characters.is_empty() {
        system.push_str("Characters:\n");
        for c in &state.characters {
            system.push_str(&format!("- {}: {}\n", c.name, c.description));
        }
    }

    let mut messages = vec![ChatMessage {
        role: ChatRole::System,
        content: system,
    }];

    for event in state.recent_history(HISTORY_WINDOW) {
        let (role, text) = match event {
            StoryEvent::PlayerInput { text } => (ChatRole::User, text),
            StoryEvent::Narration { text } => (ChatRole::Assistant, text),
        };
        messages.push(ChatMessage {
            role,
            content: text.clone(),
        });
    }

    messages.push(ChatMessage {
        role: ChatRole::User,
        content: player_input.to_string(),
    });

    messages
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn includes_scene_and_latest_input() {
        let state = GameState::new("A torchlit cave entrance");
        let messages = build_chat_messages(&state, "I light a torch and step inside.");

        assert_eq!(messages[0].role, ChatRole::System);
        assert!(messages[0].content.contains("A torchlit cave entrance"));

        let last = messages.last().unwrap();
        assert_eq!(last.role, ChatRole::User);
        assert_eq!(last.content, "I light a torch and step inside.");
    }
}
