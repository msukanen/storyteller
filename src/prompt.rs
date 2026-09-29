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

use crate::domain::{Character, GameState, StoryEvent};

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

/// `" (she/her)"`-style suffix for a character listing, if the character has
/// a `"pronouns"` attribute set - stated directly rather than left for the
/// model to guess from `description`, the same class of fix as `is_player`.
/// Empty string (no parens at all) when unset, so listings stay unchanged
/// for characters that don't carry the attribute.
fn pronoun_suffix(character: &Character) -> String {
    match character.attributes.get("pronouns") {
        Some(pronouns) => format!(" ({pronouns})"),
        None => String::new(),
    }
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

    // Call the player's character out explicitly and separately from the
    // NPC list. Without this, every character reads as just another name
    // in a flat list, and the model has no way to know which one "you"
    // refers to - it'll narrate the player's own character as a bystander,
    // as happened before this was added.
    if let Some(player) = state.player_character() {
        system.push_str(&format!(
            "\nThe player controls {}{}: {}. Address the player as \"you\" \
             and narrate {}'s actions, sensations, and dialogue accordingly.\n",
            player.name,
            pronoun_suffix(player),
            player.description,
            player.name
        ));
    }

    let npcs: Vec<_> = state.characters.iter().filter(|c| !c.is_player).collect();
    if !npcs.is_empty() {
        system.push_str("\nOther characters in the scene:\n");
        for c in npcs {
            system.push_str(&format!(
                "- {}{}: {}\n",
                c.name,
                pronoun_suffix(c),
                c.description
            ));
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

    #[test]
    fn calls_out_the_player_character_separately_from_npcs() {
        let mut state = GameState::new("A torchlit cave entrance");
        state
            .characters
            .push(Character::player("Kael", "A cautious ranger"));
        state
            .characters
            .push(Character::new("Old Man Rue", "A hermit who lives nearby"));

        let messages = build_chat_messages(&state, "I look around.");
        let system = &messages[0].content;

        assert!(system.contains("The player controls Kael"));
        assert!(system.contains("Address the player as \"you\""));
        assert!(system.contains("Other characters in the scene:"));
        assert!(system.contains("Old Man Rue"));
        // The player's own character shouldn't also show up in the plain
        // NPC list - that's the ambiguity this whole change exists to fix.
        assert!(!system.contains("- Kael:"));
    }

    #[test]
    fn states_pronouns_directly_when_set_and_omits_them_when_not() {
        let mut state = GameState::new("A torchlit cave entrance");
        state.characters.push(
            Character::player("Kael", "A cautious ranger").with_attribute("pronouns", "he/him"),
        );
        state.characters.push(
            Character::new("Aada", "A skittish herbalist").with_attribute("pronouns", "she/her"),
        );
        state
            .characters
            .push(Character::new("Old Man Rue", "A hermit who lives nearby"));

        let messages = build_chat_messages(&state, "I look around.");
        let system = &messages[0].content;

        assert!(system.contains("Kael (he/him):"));
        assert!(system.contains("- Aada (she/her):"));
        // No `"pronouns"` attribute on Rue - his listing shouldn't grow a
        // stray empty `()`.
        assert!(system.contains("- Old Man Rue:"));
        assert!(!system.contains("Old Man Rue ("));
    }
}
