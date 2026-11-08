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
use crate::world::{Departure, Journey, TravelRuling};

/// How many recent events to include as context by default. A sliding
/// window - swap in summarization later if sessions run very long.
///
/// 40 events is about 20 exchanges: more than any context actually holds at
/// 4096 tokens, which is the point - the generator drops the oldest events
/// whenever a prompt would not fit, so the effective memory is whatever the
/// context allows (roughly 10 turns at 4096, 24 at 8192). At the old default
/// of 12 a fact told 10 turns earlier was gone and the narrator invented a
/// confident answer instead (see `examples/recall_probe.rs`).
pub const HISTORY_WINDOW: usize = 40;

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

/// Names of the non-player characters who are somewhere else right now.
/// Empty when places are not tracked (everyone is "here" then).
fn absent_names(state: &GameState) -> Vec<String> {
    if state.current_location().is_none() {
        return Vec::new();
    }
    let here: Vec<&str> = state
        .characters_here()
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    state
        .characters
        .iter()
        .filter(|c| !c.is_player && !here.contains(&c.name.as_str()))
        .map(|c| c.name.clone())
        .collect()
}

/// The places adjacent to the player's current location, for the prompts:
/// `"Tunnel; Old Watchtower (only heard of, not yet seen)"`. `"none known"`
/// when the current place has no exits yet (or places are not tracked).
fn describe_exits(state: &GameState) -> String {
    let Some(here) = state.current_location() else {
        return "none known".to_string();
    };
    let exits: Vec<String> = here
        .exits
        .iter()
        .map(|name| match state.find_location(name) {
            Some(i) if state.locations[i].is_hint() && !state.locations[i].visited => {
                format!("{name} (only heard of, not yet seen)")
            }
            _ => name.clone(),
        })
        .collect();
    if exits.is_empty() {
        "none known".to_string()
    } else {
        exits.join("; ")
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
    build_chat_messages_with_rulings(state, player_input, check, None)
}

/// Like `build_chat_messages`, with a second possible ruling about where
/// the player is headed (`journey`): either somewhere out of reach, which
/// the narrator must not let them arrive at, or somewhere reachable that
/// some characters are not coming to.
pub fn build_chat_messages_with_rulings(
    state: &GameState,
    player_input: &str,
    check: Option<&CheckOutcome>,
    journey: Option<&Journey>,
) -> Vec<ChatMessage> {
    build_chat_messages_windowed(state, player_input, check, journey, HISTORY_WINDOW)
}

/// Like `build_chat_messages_with_rulings`, with an explicit number of recent
/// history events to include (`history_events`).
pub fn build_chat_messages_windowed(
    state: &GameState,
    player_input: &str,
    check: Option<&CheckOutcome>,
    journey: Option<&Journey>,
    history_events: usize,
) -> Vec<ChatMessage> {
    let mut system = String::new();
    system.push_str(SYSTEM_PROMPT);
    system.push_str("\n\n");
    // With a map, describe where the player is *now* (the opening `scene`
    // text goes stale the moment they walk anywhere) plus what is next to
    // it. The geography rule is what keeps the narrator from teleporting
    // the player across the world in a single beat.
    match state.current_location() {
        Some(location) => {
            system.push_str(&format!("Current location: {}.", location.name));
            if !location.description.trim().is_empty() {
                system.push_str(&format!(" {}", location.description.trim()));
            }
            system.push('\n');
            system.push_str(&format!("Adjacent places: {}.\n", describe_exits(state)));
            system.push_str(
                "Stay consistent with this geography: the player can only walk to an adjacent \
                 place in a single move, and anything farther away takes more than one move. \
                 A place only heard of has not been seen yet; if the player goes there, \
                 describe it fresh.\n",
            );
        }
        None => system.push_str(&format!("Scene: {}\n", state.scene)),
    }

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

    // Only characters actually with the player: someone left behind in
    // another place must not turn up in the narration.
    let npcs = state.characters_here();
    if !npcs.is_empty() {
        system.push_str("\nOther characters in the scene:\n");
        for c in npcs {
            system.push_str(&format!(
                "- {}{}: {}{}\n",
                c.name,
                pronoun_suffix(c),
                c.description,
                if c.follows_player {
                    " (travelling with the player)"
                } else {
                    ""
                }
            ));
        }
    }
    // Name the absent characters outright. A general "anyone not listed is
    // elsewhere" does not hold up against a history in which they were just
    // talking: the model needs the names it is tempted to write.
    let absent = absent_names(state);
    if !absent.is_empty() {
        system.push_str(&format!(
            "\nNot here right now (elsewhere; they must not appear, speak or be heard in this \
             scene): {}.\n",
            absent.join(", ")
        ));
    }

    let mut messages = vec![ChatMessage {
        role: ChatRole::System,
        content: system,
    }];

    // The session records the player's input in the history before it asks
    // for the narration, and the same input is appended below as the final
    // turn (with any rulings). Sending both would show the narrator every
    // action twice in a row, so leave out the history copy of it.
    let mut history = state.recent_history(history_events);
    if let Some(StoryEvent::PlayerInput { text }) = history.last() {
        if text == player_input {
            history = &history[..history.len() - 1];
        }
    }
    for event in history {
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
    let who = state
        .player_character()
        .map_or("the player", |player| player.name.as_str());
    if let Some(outcome) = check {
        content.push_str("\n\n");
        content.push_str(&ruling_text(who, outcome));
    }
    match journey {
        Some(Journey::Blocked(ruling)) => {
            content.push_str("\n\n");
            content.push_str(&travel_ruling_text(who, ruling));
        }
        Some(Journey::Leaving(departure)) => {
            content.push_str("\n\n");
            content.push_str(&departure_text(who, departure));
        }
        None => {}
    }
    // Repeat the absentees on the latest turn, where the model pays the
    // most attention (the system prompt is far away by the time it writes).
    let absent = absent_names(state);
    if !absent.is_empty() {
        content.push_str(&format!(
            "\n\n(Reminder, not part of the player's words: {} {} not here. Do not include {} \
             in the narration; if the player speaks to {}, narrate that nobody answers.)",
            absent.join(", "),
            if absent.len() == 1 { "is" } else { "are" },
            if absent.len() == 1 { "them" } else { "any of them" },
            if absent.len() == 1 { "them" } else { "one of them" },
        ));
    }
    messages.push(ChatMessage {
        role: ChatRole::User,
        content,
    });

    messages
}

/// Tells the narrator who is *not* coming along when the player sets off.
/// The move itself is applied after the narration, so until now the
/// narrator saw everyone still standing with the player and happily wrote
/// the people left behind into the next place.
fn departure_text(who: &str, departure: &Departure) -> String {
    let staying = departure.staying.join(", ");
    let (pronoun, verb) = if departure.staying.len() == 1 {
        ("They", "stays")
    } else {
        ("They", "stay")
    };
    format!(
        "(Game note, not part of the player's words: {who} is leaving {from} for {dest}. \
         {staying} {verb} at {from}. {pronoun} may call after {who} as {who} goes, but must not \
         appear in {dest}, follow, or speak from there.)",
        from = departure.from,
        dest = departure.destination,
    )
}

/// The game's verdict on an attempt to reach somewhere out of reach,
/// phrased as an instruction to the narrator. Names the places that *are*
/// within reach so the narrator has something to do instead.
fn travel_ruling_text(who: &str, ruling: &TravelRuling) -> String {
    // Something in-world to say instead of talking about distance: the first
    // stop on the way, or else just where {who} can go from here.
    let way = match (&ruling.via, ruling.reachable.is_empty()) {
        (Some(via), _) => format!("the way there leads through {via}"),
        (None, false) => format!("from here {who} can go to {}", ruling.reachable.join(", ")),
        (None, true) => format!("{who} has no idea how to get there"),
    };
    format!(
        "(Game ruling, not part of the player's words: {who} is at {from}, and {dest} is not \
         somewhere {who} can get to right now. Do not narrate {who} walking, climbing or \
         travelling toward it, arriving there, or being there; none of the trip happens in this \
         beat. Instead have {who} pause and think about how to get there ({way}), or be told \
         the way by someone nearby, and end the beat with {who} still at {from}. Speak only \
         inside the story: never mention moves, turns, steps, distance, or game rules.)",
        from = ruling.from,
        dest = ruling.destination,
    )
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

/// Appended to the referee prompt only when the session tracks places. The
/// examples override the two-key examples above it.
const ASSESSMENT_TRAVEL_ADDENDUM: &str = "

This story also tracks places, so always reply with THREE keys, adding \"travel_to\": the name \
of the place the player is trying to go to, or null when the action is not an attempt to go to a \
different place (looking, talking, fighting, picking things up, or moving about within the \
current place). Use the exact name from the known places list when the player means one of them; \
for a place not on the list, give the name the player used. A stat check and a destination can \
appear together.

Examples with places
Action: I walk to the old watchtower.
Output: {\"stat\": null, \"difficulty\": null, \"travel_to\": \"Old Watchtower\"}
Action: I leap across the gap to the far ledge.
Output: {\"stat\": \"agility\", \"difficulty\": 13, \"travel_to\": null}
Action: I look around the room.
Output: {\"stat\": null, \"difficulty\": null, \"travel_to\": null}";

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
        .characters_here()
        .into_iter()
        .map(|c| format!("{} ({})", c.name, c.description))
        .collect();
    let others = if others.is_empty() {
        "none".to_string()
    } else {
        others.join("; ")
    };

    // With a map, the referee also names where the player is trying to go
    // (so `GameState::resolve_travel` can tell the narrator when it is out
    // of reach). It sees the whole list of known places, not just the
    // adjacent ones: the interesting case is a far place it must recognize.
    let mut system = ASSESSMENT_SYSTEM_PROMPT.to_string();
    let mut places = String::new();
    if let Some(location) = state.current_location() {
        system.push_str(ASSESSMENT_TRAVEL_ADDENDUM);
        let known: Vec<&str> = state.locations.iter().map(|l| l.name.as_str()).collect();
        places = format!(
            "Current location: {}\n\
             Known places: {}\n",
            location.name,
            known.join(", ")
        );
    }
    let stats = if stats.is_empty() { "none".to_string() } else { stats };

    let user = format!(
        "Character: {who}\n\
         Stats: {stats}\n\
         Others present: {others}\n\
         {places}\n\
         Action: {player_input}\n\n\
         Output:"
    );

    vec![
        ChatMessage {
            role: ChatRole::System,
            content: system,
        },
        ChatMessage {
            role: ChatRole::User,
            content: user,
        },
    ]
}

const EXTRACTION_SYSTEM_PROMPT: &str = "You track items and characters in an interactive story. \
Read the player's action and the narration of what happened, then report what changed as a \
single JSON object and nothing else.

Keys (each a list of short singular noun phrases such as \"wall torch\" or \"rusty key\"; \
no articles, no counts):
- \"scene_added\": distinct objects the narration newly mentions that a person could pick up, \
carry or use by hand, such as a lantern, a rope, a key or a barrel. NOT scenery or atmosphere: \
never list walls, floors, ceilings, ground, air, darkness, shadows, light, smoke, dust, water, \
drips, sounds, smells, the cave or tunnel itself, or vague words like \"things\". \
Never list people or creatures. When unsure, leave it out.
- \"gained\": items the player's character has in their possession as a result of this turn \
(picked up, received, found and kept). Not items that are merely seen or mentioned.
- \"lost\": items the player's character no longer has at all (dropped, given away, \
destroyed, used up). Not when one of several is used.
- \"scene_removed\": objects destroyed or otherwise vanished from the scene. Do not list objects \
the player merely picked up; taking is tracked automatically.
- \"new_characters\": individual people or creatures the narration newly introduces who act, \
speak or are clearly present as a distinct being, such as a huddled figure, a stranger, or a \
voice that speaks. Each is an object like {\"name\": \"huddled figure\", \"description\": \"a still \
figure shrouded in shadow\"}, with a name of 2-3 words and no article. Never list the player, \
anyone already named under Characters here, ambient things (rats, insects, dripping, wind, \
echoes), or groups. When unsure, leave it out.
- \"left_scene\": names (as shown under Characters here) of characters the narration says have \
left the scene for good: fled, vanished or died.

If nothing changed, use empty lists. Only report what the narration confirms actually \
happened, not what the player merely attempted.

Example
Player action: I take the key from the shelf and put it in my pocket.
Narration: Dust coats the shelf, but the rusty key comes away easily. You slip it into your pocket.
Output: {\"scene_added\": [\"rusty key\"], \"gained\": [\"rusty key\"], \"lost\": [], \"scene_removed\": [], \"new_characters\": [], \"left_scene\": []}";

/// Appended to the extraction prompt only when the session tracks places,
/// so item-only sessions keep the shorter (faster, less error-prone) prompt.
const EXTRACTION_PLACES_ADDENDUM: &str = "

The same JSON object also carries these keys about places and companions:
- \"moved_to\": the place the player's character is standing in at the END of the narration, \
but ONLY if they travelled to a different place this turn; otherwise null. Use the exact name \
from the adjacent places list when it is one of them. If they entered somewhere not listed, \
give it a short name of 2-4 words. Looking at, approaching or talking about a place is not \
moving there.
- \"place_description\": one or two sentences describing the place moved to, taken from the \
narration; null if there was no move.
- \"places_hinted\": short names of other places the narration newly mentions or shows from a \
distance but the player has not entered. Not places already listed, and not the current place.
- \"joined_party\": names of characters who agree to travel with the player.
- \"left_party\": names of party members who are told to stay behind or who go their own way.

Example
Player action: I walk down into the tunnel.
Narration: You duck into a low, dripping tunnel that smells of wet stone. Rue stays at the cave mouth, \
calling something about the old watchtower to the east.
Output: {\"scene_added\": [], \"gained\": [], \"lost\": [], \"scene_removed\": [], \
\"new_characters\": [], \"left_scene\": [], \
\"moved_to\": \"Tunnel\", \"place_description\": \"A low, dripping tunnel that smells of wet stone.\", \
\"places_hinted\": [\"old watchtower\"], \"joined_party\": [], \"left_party\": []}";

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

    // Who is already tracked here, so a repeat mention of "the figure" is
    // not reported as a new arrival.
    let here: Vec<String> = state
        .characters_here()
        .iter()
        .map(|c| {
            if c.follows_player {
                format!("{} (in the party)", c.name)
            } else {
                c.name.clone()
            }
        })
        .collect();
    let here = if here.is_empty() { "none".to_string() } else { here.join(", ") };

    let mut system = EXTRACTION_SYSTEM_PROMPT.to_string();
    let places = match state.current_location() {
        Some(location) => {
            system.push_str(EXTRACTION_PLACES_ADDENDUM);
            format!(
                "Current location (before this turn): {}\n\
                 Adjacent places: {}\n\
                 Characters here: {here}\n",
                location.name,
                describe_exits(state),
            )
        }
        None => format!("Characters here: {here}\n"),
    };

    let user = format!(
        "Player character: {who}\n\
         Carrying: {carrying}\n\
         Objects in the scene: {objects}\n\
         {places}\n\
         Player action: {player_input}\n\n\
         Narration: {narration}\n\n\
         Output:"
    );

    vec![
        ChatMessage {
            role: ChatRole::System,
            content: system,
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
    fn the_players_latest_input_is_sent_once_not_twice() {
        // What the session does each turn: record the input in the history,
        // then build the prompt with that same input as the final turn.
        let mut state = GameState::new("A cave");
        state.push_event(StoryEvent::PlayerInput { text: "I look around.".to_string() });
        state.push_event(StoryEvent::Narration { text: "You see a torch.".to_string() });
        state.push_event(StoryEvent::PlayerInput { text: "I take the torch.".to_string() });

        let messages = build_chat_messages(&state, "I take the torch.", None);

        // system, the earlier exchange, then the latest input - once.
        let roles: Vec<ChatRole> = messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            vec![ChatRole::System, ChatRole::User, ChatRole::Assistant, ChatRole::User]
        );
        assert_eq!(messages[1].content, "I look around.");
        assert_eq!(messages[3].content, "I take the torch.");
    }

    #[test]
    fn a_repeated_input_only_loses_the_current_copy() {
        // The player typing the same thing twice is two real turns.
        let mut state = GameState::new("A cave");
        state.push_event(StoryEvent::PlayerInput { text: "I wait.".to_string() });
        state.push_event(StoryEvent::Narration { text: "Nothing happens.".to_string() });
        state.push_event(StoryEvent::PlayerInput { text: "I wait.".to_string() });

        let messages = build_chat_messages(&state, "I wait.", None);

        let waits = messages.iter().filter(|m| m.content == "I wait.").count();
        assert_eq!(waits, 2);
        // An input that is not the last history event is never dropped.
        let other = build_chat_messages(&state, "I leave.", None);
        assert_eq!(other.iter().filter(|m| m.content == "I wait.").count(), 2);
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

    /// Entrance <-> Tunnel, Entrance -> "Old Watchtower" (a hint). Kael, the
    /// hermit Rue and the scout Mira (in the party) are at the entrance;
    /// Garrick is in the tunnel.
    fn mapped_state() -> GameState {
        use crate::domain::Location;
        let mut state = GameState::new("A torchlit cave entrance");
        let mut entrance = Location::new("Cave Entrance");
        entrance.description = "A torchlit cave mouth.".to_string();
        entrance.visited = true;
        let mut tunnel = Location::new("Tunnel");
        tunnel.description = "A low, damp tunnel.".to_string();
        state.locations = vec![entrance, tunnel, Location::new("Old Watchtower")];
        state.link(0, 1);
        state.link(0, 2);
        state.current_location = Some("Cave Entrance".to_string());
        state.characters.push(Character::player("Kael", "A ranger"));
        for (name, place) in [
            ("Rue", "Cave Entrance"),
            ("Mira", "Cave Entrance"),
            ("Garrick", "Tunnel"),
        ] {
            let mut c = Character::new(name, "An NPC");
            c.location = Some(place.to_string());
            state.characters.push(c);
        }
        state.set_follows("Mira", true);
        state
    }

    #[test]
    fn a_mapped_session_describes_the_place_its_exits_and_who_is_here() {
        let state = mapped_state();
        let system = &build_chat_messages(&state, "I look around.", None)[0].content;

        assert!(system.contains("Current location: Cave Entrance. A torchlit cave mouth."));
        assert!(system
            .contains("Adjacent places: Tunnel; Old Watchtower (only heard of, not yet seen)."));
        // The opening scene text is replaced, not repeated.
        assert!(!system.contains("Scene:"));
        assert!(system.contains("- Rue: An NPC\n"));
        assert!(system.contains("- Mira: An NPC (travelling with the player)"));
    }

    #[test]
    fn characters_in_other_places_are_left_out_of_the_prompts() {
        let state = mapped_state();
        let system = &build_chat_messages(&state, "I look around.", None)[0].content;
        let referee = &build_assessment_messages(&state, "I look around.")[1].content;

        // Not listed as a character in the scene (only named as absent).
        assert!(!system.contains("- Garrick"));
        assert!(system.contains("Not here right now"));
        assert!(!referee.contains("Garrick"));
        assert!(referee.contains("Rue"));
    }

    #[test]
    fn absent_characters_are_named_in_the_system_prompt_and_on_the_final_turn() {
        let state = mapped_state(); // Garrick is in the tunnel; we are not
        let messages = build_chat_messages(&state, "I look around.", None);
        let system = &messages[0].content;
        let last = &messages.last().unwrap().content;

        assert!(system.contains("Not here right now"));
        assert!(system.contains(": Garrick."));
        assert!(last.starts_with("I look around."));
        assert!(last.contains("Garrick is not here"));

        // Two absentees read properly too: after moving, Rue is the one left
        // behind (Mira came along, Garrick is here).
        let mut moved = mapped_state();
        moved.characters.push(Character::new("Lena", "Another NPC"));
        moved.characters.last_mut().unwrap().location = Some("Old Watchtower".to_string());
        moved.move_player("Tunnel", None);
        let last = &build_chat_messages(&moved, "I wave.", None)
            .last()
            .unwrap()
            .content
            .clone();
        assert!(last.contains("Rue, Lena are not here"));
        assert!(last.contains("any of them"));
    }

    #[test]
    fn nobody_is_absent_without_a_map_or_when_everyone_is_here() {
        let mut plain = GameState::new("A cave");
        plain.characters.push(Character::new("Rue", "A hermit"));
        let messages = build_chat_messages(&plain, "I wave.", None);
        assert!(!messages[0].content.contains("Not here right now"));
        assert_eq!(messages.last().unwrap().content, "I wave.");

        let mut mapped = mapped_state();
        mapped.characters.retain(|c| c.name != "Garrick");
        let messages = build_chat_messages(&mapped, "I wave.", None);
        assert!(!messages[0].content.contains("Not here right now"));
        assert_eq!(messages.last().unwrap().content, "I wave.");
    }

    #[test]
    fn moving_changes_what_the_narrator_is_told() {
        let mut state = mapped_state();
        state.move_player("Tunnel", None);
        let system = &build_chat_messages(&state, "I look around.", None)[0].content;

        assert!(system.contains("Current location: Tunnel. A low, damp tunnel."));
        assert!(system.contains("Adjacent places: Cave Entrance."));
        assert!(system.contains("- Garrick"));
        assert!(!system.contains("- Rue"));
        assert!(system.contains("- Mira"));
    }

    #[test]
    fn a_travel_ruling_tells_the_narrator_the_player_cannot_arrive() {
        let state = mapped_state();
        let ruling = state.resolve_travel("Old Watchtower"); // adjacent: none
        assert!(ruling.is_none());
        let far = TravelRuling {
            destination: "Old Watchtower".to_string(),
            from: "Tunnel".to_string(),
            reachable: vec!["Cave Entrance".to_string()],
            via: Some("Cave Entrance".to_string()),
        };

        let messages = build_chat_messages_with_rulings(&state, "I climb the tower.", None, Some(&Journey::Blocked(far.clone())));
        let last = &messages.last().unwrap().content;

        assert!(last.starts_with("I climb the tower."));
        assert!(last.contains("Game ruling"));
        assert!(last.contains("Old Watchtower is not somewhere Kael can get to right now"));
        assert!(last.contains("still at Tunnel"));
        assert!(last.contains("the way there leads through Cave Entrance"));
        // The ruling must not hand the narrator game vocabulary to repeat.
        assert!(!last.contains("too far"));
        assert!(!last.contains("one move"));

        // No route known: fall back to where the player can go from here.
        let lost = TravelRuling { via: None, ..far.clone() };
        let text = &build_chat_messages_with_rulings(&state, "I go.", None, Some(&Journey::Blocked(lost.clone())))
            .last()
            .unwrap()
            .content
            .clone();
        assert!(text.contains("from here Kael can go to Cave Entrance"));

        // Without a ruling (and nobody absent) the final turn is exactly
        // what the player typed.
        let mut everyone_here = mapped_state();
        everyone_here.characters.retain(|c| c.name != "Garrick");
        let plain = build_chat_messages_with_rulings(&everyone_here, "I wave.", None, None);
        assert_eq!(plain.last().unwrap().content, "I wave.");
    }

    #[test]
    fn a_departure_tells_the_narrator_who_stays_behind() {
        let state = mapped_state();
        let journey = state.plan_journey("Tunnel").unwrap();
        assert!(matches!(journey, Journey::Leaving(_)));

        let messages = build_chat_messages_with_rulings(&state, "I go.", None, Some(&journey));
        let last = &messages.last().unwrap().content;

        // Rue stays; Mira is in the party; Garrick is already elsewhere.
        assert!(last.contains("Kael is leaving Cave Entrance for Tunnel"));
        assert!(last.contains("Rue stays at Cave Entrance"));
        assert!(last.contains("must not appear in Tunnel"));
        assert!(!last.contains("Mira stays"));

        let two = Departure {
            from: "Hall".to_string(),
            destination: "Yard".to_string(),
            staying: vec!["Rue".to_string(), "Lena".to_string()],
        };
        assert!(departure_text("Kael", &two).contains("Rue, Lena stay at Hall"));
    }

    #[test]
    fn the_referee_is_asked_for_a_destination_only_when_places_are_tracked() {
        let mapped = build_assessment_messages(&mapped_state(), "I walk to the watchtower.");
        assert!(mapped[0].content.contains("\"travel_to\""));
        let user = &mapped[1].content;
        assert!(user.contains("Current location: Cave Entrance"));
        assert!(user.contains("Known places: Cave Entrance, Tunnel, Old Watchtower"));
        assert!(user.contains("Stats: none"));

        let plain = build_assessment_messages(&GameState::new("A cave"), "I wave.");
        assert!(!plain[0].content.contains("travel_to"));
        assert!(!plain[1].content.contains("Known places"));
    }

    #[test]
    fn extraction_asks_about_new_characters_and_shows_who_is_already_tracked() {
        // Without a map too: the item-only prompt gains the character keys.
        let mut plain = GameState::new("A cave");
        plain.characters.push(Character::new("Rue", "A hermit"));
        let mut figure = Character::new("huddled figure", "a still figure");
        figure.emergent = true;
        plain.characters.push(figure);

        let messages = build_extraction_messages(&plain, "I look.", "You look.");

        assert!(messages[0].content.contains("\"new_characters\""));
        assert!(messages[0].content.contains("\"left_scene\""));
        assert!(!messages[0].content.contains("moved_to")); // still no places
        assert!(messages[1].content.contains("Characters here: Rue, huddled figure"));
    }

    #[test]
    fn extraction_asks_about_places_only_when_places_are_tracked() {
        let mapped = build_extraction_messages(&mapped_state(), "I go.", "You go.");
        assert!(mapped[0].content.contains("\"moved_to\""));
        let user = &mapped[1].content;
        assert!(user.contains("Current location (before this turn): Cave Entrance"));
        assert!(user.contains("Adjacent places: Tunnel; Old Watchtower (only heard of"));
        assert!(user.contains("Characters here: Rue, Mira (in the party)"));

        let plain = build_extraction_messages(&GameState::new("A cave"), "I go.", "You go.");
        assert!(!plain[0].content.contains("moved_to"));
        assert!(!plain[1].content.contains("Current location"));
    }
}
