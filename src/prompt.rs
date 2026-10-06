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

use crate::checks::CheckOutcome;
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
///
/// `check` is the game's ruling on the player's attempt, if the referee
/// pass made one. It's appended to that final user turn as a binding
/// instruction, so the narrator can't just agree to whatever the player
/// claims to do.
pub fn build_chat_messages(
    state: &GameState,
    player_input: &str,
    check: Option<&CheckOutcome>,
) -> Vec<ChatMessage> {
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

        // State what the player is actually carrying, and forbid conjuring
        // anything else. Without this the narrator happily lets the player
        // draw arrows from an empty quiver, because nothing tells it the
        // quiver is empty.
        if player.inventory.is_empty() {
            system.push_str(&format!("{} is carrying nothing.\n", player.name));
        } else {
            system.push_str(&format!(
                "{} is carrying: {}.\n",
                player.name,
                player.inventory.join(", ")
            ));
        }
        system.push_str(
            "Never let the player use or produce an item they are not carrying or that \
             is not in the scene; if they try, narrate that they don't have it.\n",
        );
    }

    if !state.scene_objects.is_empty() {
        system.push_str(&format!(
            "\nNotable objects in the scene that can be picked up or used: {}.\n",
            state.scene_objects.join(", ")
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

    // The ruling goes on the latest turn only (not into stored history),
    // marked as coming from the game rather than from the player.
    let mut content = player_input.to_string();
    if let Some(outcome) = check {
        let who = state
            .player_character()
            .map_or("the player", |player| player.name.as_str());
        content.push_str("\n\n");
        content.push_str(&ruling_text(who, outcome));
    }
    messages.push(ChatMessage {
        role: ChatRole::User,
        content,
    });

    messages
}

/// The game's verdict on an attempt, phrased as an instruction to the
/// narrator. Deliberately says nothing about stats or numbers - the player
/// sees outcomes in the story, not the mechanics.
fn ruling_text(who: &str, outcome: &CheckOutcome) -> String {
    if outcome.success {
        "(Game ruling, not part of the player's words: the attempt succeeds. \
         Narrate it succeeding. Do not mention stats, rolls or numbers.)"
            .to_string()
    } else {
        format!(
            "(Game ruling, not part of the player's words: the attempt fails, because \
             {who} is not capable of it. Narrate {who} trying and falling short, with a \
             plausible consequence, and do not narrate any part of it succeeding. \
             Do not mention stats, rolls or numbers.)"
        )
    }
}

const ASSESSMENT_SYSTEM_PROMPT: &str = "You are the rules referee of an interactive story. \
Decide whether the player's action depends on the character's capability in a way that could \
plausibly make it fail, and if so pick ONE of the character's listed stats and a difficulty. \
Reply with a single JSON object and nothing else:
{\"stat\": \"<stat name>\", \"difficulty\": <number>}
or, when no check is needed:
{\"stat\": null, \"difficulty\": null}

No check for: looking, listening, talking, walking, picking up or using ordinary light items, \
or anything any adult could simply do. Check for: feats of strength, speed, balance, stealth, \
precision under pressure, resisting danger, lifting or moving something heavy, persuading \
someone hostile - anything a weak, clumsy or unskilled character could plausibly fail.

Difficulty is on the same scale as the stats: 8 is easy for most people, 10 is what an average \
person manages, 12 needs some capability, 14 is demanding, 16 is exceptional, 18 or more is \
nearly impossible for an ordinary person. Judge what is actually being attempted - a light \
object or a frail person is easier to lift than a heavy one.

Examples
Action: I heave the iron portcullis up with my bare hands.
Output: {\"stat\": \"strength\", \"difficulty\": 17}
Action: I look around the room.
Output: {\"stat\": null, \"difficulty\": null}
Action: I leap across the gap to the far ledge.
Output: {\"stat\": \"agility\", \"difficulty\": 13}";

/// Build the messages for the referee pass that runs *before* narration:
/// the character's stats, who else is present (so "lift the old hermit"
/// and "lift the ogre" can be told apart), and the action itself. Pair the
/// model's reply with `ActionCheck::parse_lenient`.
pub fn build_assessment_messages(state: &GameState, player_input: &str) -> Vec<ChatMessage> {
    let (who, stats) = match state.player_character() {
        Some(player) => {
            let mut entries: Vec<_> = player.stats.iter().collect();
            entries.sort();
            let listed = entries
                .iter()
                .map(|(name, value)| format!("{name} {value}"))
                .collect::<Vec<_>>()
                .join(", ");
            (player.name.as_str(), listed)
        }
        None => ("the player", String::new()),
    };

    let others: Vec<String> = state
        .characters
        .iter()
        .filter(|c| !c.is_player)
        .map(|c| format!("{} ({})", c.name, c.description))
        .collect();
    let others = if others.is_empty() {
        "none".to_string()
    } else {
        others.join("; ")
    };

    let user = format!(
        "Character: {who}\n\
         Stats: {stats}\n\
         Others present: {others}\n\n\
         Action: {player_input}\n\n\
         Output:"
    );

    vec![
        ChatMessage {
            role: ChatRole::System,
            content: ASSESSMENT_SYSTEM_PROMPT.to_string(),
        },
        ChatMessage {
            role: ChatRole::User,
            content: user,
        },
    ]
}

const EXTRACTION_SYSTEM_PROMPT: &str = "You track physical items in an interactive story. \
Read the player's action and the narration of what happened, then report item changes as a \
single JSON object and nothing else.

Keys (each a list of short singular noun phrases such as \"wall torch\" or \"rusty key\"; \
no articles, no counts):
- \"scene_added\": portable or usable objects the narration newly mentions in the scene. \
Skip scenery that cannot be picked up or used (walls, darkness, air). \
Never list people or creatures.
- \"gained\": items the player's character has in their possession as a result of this turn \
(picked up, received, found and kept). Not items that are merely seen or mentioned.
- \"lost\": items the player's character no longer has at all (dropped, given away, \
destroyed, used up). Not when one of several is used.
- \"scene_removed\": objects destroyed or otherwise vanished from the scene. Do not list objects \
the player merely picked up; taking is tracked automatically.

If nothing changed, use empty lists. Only report what the narration confirms actually \
happened, not what the player merely attempted.

Example
Player action: I take the key from the shelf and put it in my pocket.
Narration: Dust coats the shelf, but the rusty key comes away easily. You slip it into your pocket.
Output: {\"scene_added\": [\"rusty key\"], \"gained\": [\"rusty key\"], \"lost\": [], \"scene_removed\": []}";

/// Build the messages for the item-change extraction pass that runs after
/// the narrator responds. Deliberately small and history-free: it sees only
/// the current inventory, the scene objects, the player's action and the
/// narration it produced, so it stays fast and focused. Pair the model's
/// reply with `StateDelta::parse_lenient`.
pub fn build_extraction_messages(
    state: &GameState,
    player_input: &str,
    narration: &str,
) -> Vec<ChatMessage> {
    let (who, carrying) = match state.player_character() {
        Some(player) if player.inventory.is_empty() => (player.name.as_str(), "nothing".to_string()),
        Some(player) => (player.name.as_str(), player.inventory.join(", ")),
        None => ("the player", "nothing".to_string()),
    };
    let objects = if state.scene_objects.is_empty() {
        "none".to_string()
    } else {
        state.scene_objects.join(", ")
    };

    let user = format!(
        "Player character: {who}\n\
         Carrying: {carrying}\n\
         Objects in the scene: {objects}\n\n\
         Player action: {player_input}\n\n\
         Narration: {narration}\n\n\
         Output:"
    );

    vec![
        ChatMessage {
            role: ChatRole::System,
            content: EXTRACTION_SYSTEM_PROMPT.to_string(),
        },
        ChatMessage {
            role: ChatRole::User,
            content: user,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn includes_scene_and_latest_input() {
        let state = GameState::new("A torchlit cave entrance");
        let messages = build_chat_messages(&state, "I light a torch and step inside.", None);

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

        let messages = build_chat_messages(&state, "I look around.", None);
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

        let messages = build_chat_messages(&state, "I look around.", None);
        let system = &messages[0].content;

        assert!(system.contains("Kael (he/him):"));
        assert!(system.contains("- Aada (she/her):"));
        // No `"pronouns"` attribute on Rue - his listing shouldn't grow a
        // stray empty `()`.
        assert!(system.contains("- Old Man Rue:"));
        assert!(!system.contains("Old Man Rue ("));
    }

    #[test]
    fn tells_the_narrator_what_the_player_carries_and_what_is_in_the_scene() {
        let mut state = GameState::new("A torchlit cave entrance");
        let mut kael = Character::player("Kael", "A cautious ranger");
        kael.inventory = vec!["shortbow".to_string(), "hunting knife".to_string()];
        state.characters.push(kael);
        state.scene_objects = vec!["wall torches".to_string(), "rusty key".to_string()];

        let messages = build_chat_messages(&state, "I look around.", None);
        let system = &messages[0].content;

        assert!(system.contains("Kael is carrying: shortbow, hunting knife."));
        assert!(system.contains("wall torches, rusty key"));
        assert!(system.contains("Never let the player use or produce an item"));
    }

    #[test]
    fn says_so_when_the_player_carries_nothing() {
        let mut state = GameState::new("A torchlit cave entrance");
        state.characters.push(Character::player("Kael", "A ranger"));

        let messages = build_chat_messages(&state, "I draw an arrow.", None);

        assert!(messages[0].content.contains("Kael is carrying nothing."));
        // No scene objects tracked yet - no empty "objects" line either.
        assert!(!messages[0].content.contains("Notable objects"));
    }

    #[test]
    fn extraction_prompt_carries_inventory_scene_action_and_narration() {
        let mut state = GameState::new("A torchlit cave entrance");
        let mut kael = Character::player("Kael", "A cautious ranger");
        kael.inventory = vec!["shortbow".to_string()];
        state.characters.push(kael);
        state.scene_objects = vec!["wall torches".to_string()];

        let messages = build_extraction_messages(
            &state,
            "I pull a torch off the wall.",
            "The torch comes free with a shower of sparks.",
        );

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, ChatRole::System);
        assert!(messages[0].content.contains("\"gained\""));

        let user = &messages[1].content;
        assert_eq!(messages[1].role, ChatRole::User);
        assert!(user.contains("Carrying: shortbow"));
        assert!(user.contains("Objects in the scene: wall torches"));
        assert!(user.contains("Player action: I pull a torch off the wall."));
        assert!(user.contains("Narration: The torch comes free"));
    }

    #[test]
    fn extraction_prompt_copes_with_no_player_and_no_objects() {
        let state = GameState::new("An empty hall");
        let messages = build_extraction_messages(&state, "I wait.", "Nothing happens.");

        let user = &messages[1].content;
        assert!(user.contains("Carrying: nothing"));
        assert!(user.contains("Objects in the scene: none"));
    }

    fn outcome(success: bool) -> CheckOutcome {
        CheckOutcome {
            stat: "strength".to_string(),
            value: 12,
            difficulty: 16,
            success,
        }
    }

    #[test]
    fn a_failed_check_is_a_binding_ruling_on_the_final_turn_only() {
        let mut state = GameState::new("A torchlit cave entrance");
        state.characters.push(Character::player("Kael", "A cautious ranger"));
        state.push_event(StoryEvent::PlayerInput {
            text: "I look around.".to_string(),
        });
        state.push_event(StoryEvent::Narration {
            text: "Torchlight flickers.".to_string(),
        });

        let failed = outcome(false);
        let messages = build_chat_messages(&state, "I lift the boulder.", Some(&failed));

        let last = messages.last().unwrap();
        assert!(last.content.starts_with("I lift the boulder."));
        assert!(last.content.contains("the attempt fails"));
        assert!(last.content.contains("Kael is not capable of it"));
        // Mechanics stay out of the story: no numbers reach the narrator.
        assert!(!last.content.contains("12"));
        assert!(!last.content.contains("16"));
        // History entries are untouched.
        assert!(messages[1..messages.len() - 1]
            .iter()
            .all(|m| !m.content.contains("Game ruling")));
    }

    #[test]
    fn a_successful_check_tells_the_narrator_to_let_it_succeed() {
        let state = GameState::new("A torchlit cave entrance");
        let succeeded = outcome(true);
        let messages = build_chat_messages(&state, "I lift the boulder.", Some(&succeeded));

        let last = messages.last().unwrap();
        assert!(last.content.contains("the attempt succeeds"));
        assert!(!last.content.contains("fails"));
    }

    #[test]
    fn no_check_leaves_the_final_turn_exactly_as_typed() {
        let state = GameState::new("A torchlit cave entrance");
        let messages = build_chat_messages(&state, "I wave.", None);
        assert_eq!(messages.last().unwrap().content, "I wave.");
    }

    #[test]
    fn referee_prompt_lists_stats_sorted_others_and_the_action() {
        let mut state = GameState::new("A torchlit cave entrance");
        let mut kael = Character::player("Kael", "A cautious ranger");
        kael.stats.insert("strength".to_string(), 12);
        kael.stats.insert("agility".to_string(), 15);
        state.characters.push(kael);
        state
            .characters
            .push(Character::new("Old Man Rue", "A frail hermit"));

        let messages = build_assessment_messages(&state, "I pick Rue up.");

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, ChatRole::System);
        assert!(messages[0].content.contains("\"difficulty\""));

        let user = &messages[1].content;
        assert!(user.contains("Character: Kael"));
        assert!(user.contains("Stats: agility 15, strength 12"));
        assert!(user.contains("Others present: Old Man Rue (A frail hermit)"));
        assert!(user.contains("Action: I pick Rue up."));
    }
}
