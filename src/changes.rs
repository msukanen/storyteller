//! Structured world-state changes extracted from a turn, and the rules for
//! applying them.
//!
//! Player input is free-form ("I yank a torch off the wall and shove it in
//! my belt"), so no keyword matching can reliably turn it into inventory
//! changes. Instead, after the narrator responds, a second small model call
//! reads the player's action plus the narration and reports what changed as
//! a `StateDelta`. The model only *proposes*; `StateDelta::apply_to` is plain
//! Rust that validates each proposal against the actual game state, so a
//! misreading by the model can't, say, hand the player an item the scene
//! never contained.

use serde::{Deserialize, Deserializer, Serialize};

use crate::domain::GameState;
use crate::world::MoveOutcome;

/// Models occasionally run away with a list; nothing sensible needs more
/// than a handful of changes in a single turn.
const MAX_ITEMS_PER_FIELD: usize = 8;

/// Upper bound on tracked scene objects, so the narration prompt can't grow
/// without limit over a long session. Oldest entries are dropped first.
const MAX_SCENE_OBJECTS: usize = 24;

/// Upper bound on narration-introduced characters alive at once. Past it the
/// oldest one that is not with the player is forgotten to make room.
const MAX_EMERGENT_CHARACTERS: usize = 6;

/// Longest label / description accepted for a new character.
const MAX_CHARACTER_NAME_WORDS: usize = 4;
const MAX_CHARACTER_DESCRIPTION_CHARS: usize = 200;

/// What the extraction pass reports changed during one turn. Every field
/// defaults to empty, and `null` is treated as empty, because small models
/// are inconsistent about both.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateDelta {
    /// Notable objects the narration newly introduced to the scene.
    #[serde(default, deserialize_with = "null_as_empty")]
    pub scene_added: Vec<String>,
    /// Items the player's character now has in their possession.
    #[serde(default, deserialize_with = "null_as_empty")]
    pub gained: Vec<String>,
    /// Items the player's character no longer has.
    #[serde(default, deserialize_with = "null_as_empty")]
    pub lost: Vec<String>,
    /// Objects that are no longer in the scene.
    #[serde(default, deserialize_with = "null_as_empty")]
    pub scene_removed: Vec<String>,
    /// The place the player walked into this turn, if they moved. Checked
    /// against the map by `GameState::move_player` (adjacent-only).
    #[serde(default)]
    pub moved_to: Option<String>,
    /// A one-or-two-sentence description of the place moved to, used to
    /// flesh it out if it was only a name so far.
    #[serde(default)]
    pub place_description: Option<String>,
    /// Places the narration newly mentioned that the player has not been to
    /// (rumors, signposts); reachable from the place they were heard.
    #[serde(default, deserialize_with = "null_as_empty")]
    pub places_hinted: Vec<String>,
    /// Characters who agreed to travel with the player this turn.
    #[serde(default, deserialize_with = "null_as_empty")]
    pub joined_party: Vec<String>,
    /// Party members who were told to stay behind / went their own way.
    #[serde(default, deserialize_with = "null_as_empty")]
    pub left_party: Vec<String>,
    /// Individuals the narration newly introduced into the scene who are
    /// not already known characters: a huddled figure, a voice that speaks.
    /// Not ambient things (rats, dripping, echoes).
    #[serde(default, deserialize_with = "new_characters_lenient")]
    pub new_characters: Vec<NewCharacter>,
    /// Characters introduced this way (not authored ones) who left the
    /// scene for good - fled, vanished, died.
    #[serde(default, deserialize_with = "null_as_empty")]
    pub left_scene: Vec<String>,
}

/// A newly introduced character as the model reports it. Small models
/// answer either with a bare label (`"huddled figure"`) or with an object
/// (`{"name": ..., "description": ...}`), so both are accepted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum NewCharacter {
    Label(String),
    Described {
        name: String,
        #[serde(default)]
        description: Option<String>,
    },
}

impl NewCharacter {
    fn name(&self) -> &str {
        match self {
            NewCharacter::Label(name) | NewCharacter::Described { name, .. } => name,
        }
    }

    fn description(&self) -> Option<&str> {
        match self {
            NewCharacter::Label(_) => None,
            NewCharacter::Described { description, .. } => description.as_deref(),
        }
    }
}

/// Read `new_characters` however the model chose to write it. The prompt
/// asks for a list, but smaller models also send a lone object
/// (`{"name": ..., "description": ...}`), a name -> description map
/// (`{"huddled figure": "a still figure"}`), or a bare string. Any of those
/// beats failing the whole turn's extraction over one list-shaped field.
fn new_characters_lenient<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<NewCharacter>, D::Error>
where
    D: Deserializer<'de>,
{
    use serde_json::Value;

    fn one(value: &Value) -> Option<NewCharacter> {
        match value {
            Value::String(name) => Some(NewCharacter::Label(name.clone())),
            Value::Object(map) => {
                let name = map.get("name")?.as_str()?.to_string();
                let description = map
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                Some(NewCharacter::Described { name, description })
            }
            _ => None,
        }
    }

    Ok(match Value::deserialize(deserializer)? {
        Value::Array(items) => items.iter().filter_map(one).collect(),
        Value::String(name) => vec![NewCharacter::Label(name)],
        Value::Object(map) if map.contains_key("name") => {
            one(&Value::Object(map)).into_iter().collect()
        }
        // name -> description
        Value::Object(map) => map
            .into_iter()
            .map(|(name, description)| NewCharacter::Described {
                name,
                description: description.as_str().map(str::to_string),
            })
            .collect(),
        _ => Vec::new(),
    })
}

/// A JSON object read as its (key, value) pairs in order, repeats included.
struct Pairs(Vec<(String, serde_json::Value)>);

impl<'de> Deserialize<'de> for Pairs {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct PairsVisitor;

        impl<'de> serde::de::Visitor<'de> for PairsVisitor {
            type Value = Pairs;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Pairs, A::Error> {
                let mut pairs = Vec::new();
                while let Some(entry) = map.next_entry::<String, serde_json::Value>()? {
                    pairs.push(entry);
                }
                Ok(Pairs(pairs))
            }
        }

        deserializer.deserialize_map(PairsVisitor)
    }
}

/// null, an empty list, or an empty string: "nothing was said".
fn is_blank(value: &serde_json::Value) -> bool {
    value.is_null()
        || value.as_array().is_some_and(Vec::is_empty)
        || value.as_str().is_some_and(|s| s.trim().is_empty())
}

fn null_as_empty<'de, D, T>(deserializer: D) -> std::result::Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::<Vec<T>>::deserialize(deserializer)?.unwrap_or_default())
}

impl StateDelta {
    /// Pull a `StateDelta` out of raw model output. Models like to wrap JSON
    /// in a sentence or a code fence, so this takes everything from the
    /// first `{` to the last `}` and parses that. `None` if there's no
    /// parseable JSON object in the text.
    pub fn parse_lenient(raw: &str) -> Option<Self> {
        let start = raw.find('{')?;
        let end = raw.rfind('}')?;
        if end < start {
            return None;
        }
        let text = &raw[start..=end];
        if let Ok(delta) = serde_json::from_str::<Self>(text) {
            return Some(delta);
        }

        // Small models sometimes repeat a key, which serde rejects outright
        // and which would silently throw away the whole turn's changes.
        // Merge the repeats (a later non-empty value wins; an empty repeat
        // never erases a real one) and try again.
        let Pairs(pairs) = serde_json::from_str(text).ok()?;
        let mut merged = serde_json::Map::new();
        for (key, value) in pairs {
            let keep_existing = merged.get(&key).is_some_and(|old| !is_blank(old)) && is_blank(&value);
            if !keep_existing {
                merged.insert(key, value);
            }
        }
        serde_json::from_value(serde_json::Value::Object(merged)).ok()
    }

    /// Validate this delta against `state` and apply what holds up.
    ///
    /// Rules, in order:
    /// - `joined_party` / `left_party`: only for characters who are with the
    ///   player (joining) or in the party (leaving). Done first, so a party
    ///   formed this turn travels with a move made this turn.
    /// - `moved_to`: adjacent places only, or a brand-new place linked to
    ///   where the player was (see `world.rs`). Done before the object rules
    ///   so objects the narration introduces land in the new place.
    /// - `places_hinted`: new names, reachable from where the player now is.
    /// - `scene_added`: objects join the scene (unless one already matches).
    /// - `gained`: only applied if the item matches an object in the scene
    ///   *and* the session has a player character. Taking a singular
    ///   object ("rusty key") removes it from the scene; taking one of a
    ///   plural ("wall torches") leaves the rest.
    /// - `lost`: only applied if the player actually carries a matching
    ///   item - you can't lose what you don't have.
    /// - `scene_removed`: matching objects leave the scene, except ones the
    ///   player just took this turn (`gained` already handled those).
    ///
    /// Anything that fails validation is reported in `rejected` rather than
    /// applied.
    pub fn apply_to(&self, state: &mut GameState) -> AppliedChanges {
        let mut applied = AppliedChanges::default();

        for name in clean(&self.joined_party) {
            if state.set_follows(&name, true) {
                applied.joined.push(name);
            } else {
                applied.rejected.push(name);
            }
        }
        for name in clean(&self.left_party) {
            if state.set_follows(&name, false) {
                applied.left.push(name);
            } else {
                applied.rejected.push(name);
            }
        }

        if let Some(target) = self.moved_to.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if is_character(state, target) {
                applied.rejected.push(target.to_string());
            } else {
                match state.move_player(target, self.place_description.as_deref()) {
                    MoveOutcome::Moved(name) => applied.moved_to = Some(name),
                    MoveOutcome::AlreadyThere => {}
                    MoveOutcome::Rejected => applied.rejected.push(target.to_string()),
                }
            }
        }
        for name in clean(&self.places_hinted) {
            if is_character(state, &name) || echoes_current_place(state, &name) {
                applied.rejected.push(name);
            } else if let Some(stored) = state.add_hint(&name) {
                applied.hinted.push(stored);
            }
        }

        // Presences the narration introduced (after the move, so they land
        // in the place the player is now in), and ones that have left.
        for name in clean(&self.left_scene) {
            match forget_emergent(state, &name) {
                Some(stored) => applied.departed.push(stored),
                None => applied.rejected.push(name),
            }
        }
        for spec in self.new_characters.iter().take(MAX_ITEMS_PER_FIELD) {
            if let Some(stored) = introduce_character(state, spec) {
                applied.introduced.push(stored);
            }
        }


        for name in clean(&self.scene_added) {
            // People aren't objects: a character mentioned in the narration
            // must not become something that can be picked up. Neither is
            // scenery - small models list "darkness" and "stone walls" no
            // matter what the prompt says, so this is enforced here.
            if is_character(state, &name) || is_scenery(&name) {
                applied.rejected.push(name);
                continue;
            }
            if !state.scene_objects.iter().any(|o| names_match(o, &name)) {
                state.scene_objects.push(name.clone());
            }
            applied.scene_added.push(name);
        }
        while state.scene_objects.len() > MAX_SCENE_OBJECTS {
            state.scene_objects.remove(0);
        }

        for name in clean(&self.gained) {
            if is_character(state, &name) {
                applied.rejected.push(name);
                continue;
            }
            let Some(idx) = state
                .scene_objects
                .iter()
                .position(|o| names_match(o, &name))
            else {
                applied.rejected.push(name);
                continue;
            };
            let Some(player) = state.player_character_mut() else {
                applied.rejected.push(name);
                continue;
            };
            player.inventory.push(name.clone());
            applied.gained.push(name);
            if !looks_plural(&state.scene_objects[idx]) {
                state.scene_objects.remove(idx);
            }
        }

        for name in clean(&self.lost) {
            let removed = state.player_character_mut().and_then(|player| {
                let pos = player.inventory.iter().position(|i| names_match(i, &name))?;
                Some(player.inventory.remove(pos))
            });
            match removed {
                Some(item) => applied.lost.push(item),
                None => applied.rejected.push(name),
            }
        }

        for name in clean(&self.scene_removed) {
            // Skip objects the player just took: the `gained` rules above
            // already decided what happens to those (a singular object left
            // the scene, a plural one like "wall torches" deliberately
            // stayed). Models tend to list a taken object here as well, and
            // honoring that would wipe out the rest of a plural.
            if applied.gained.iter().any(|g| names_match(g, &name)) {
                continue;
            }
            let before = state.scene_objects.len();
            state.scene_objects.retain(|o| !names_match(o, &name));
            if state.scene_objects.len() < before {
                applied.scene_removed.push(name);
            }
        }

        applied
    }
}

/// What `apply_to` actually did, for frontends that want to show it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AppliedChanges {
    /// Items added to the player's inventory.
    pub gained: Vec<String>,
    /// Items removed from the player's inventory (named as they were
    /// stored, e.g. "three arrows" even if the model said "arrow").
    pub lost: Vec<String>,
    pub scene_added: Vec<String>,
    pub scene_removed: Vec<String>,
    /// The place the player moved to this turn (named as stored).
    pub moved_to: Option<String>,
    /// New places the player has heard of.
    pub hinted: Vec<String>,
    /// Characters the narration introduced into the scene (their labels).
    pub introduced: Vec<String>,
    /// Introduced characters who left the scene for good.
    pub departed: Vec<String>,
    /// Characters who joined / left the player party.
    pub joined: Vec<String>,
    pub left: Vec<String>,
    /// Proposed changes that failed validation (e.g. gaining something that
    /// was never in the scene). Not applied.
    pub rejected: Vec<String>,
}

impl AppliedChanges {
    /// True if nothing was applied (rejections don't count).
    pub fn is_empty(&self) -> bool {
        self.gained.is_empty()
            && self.lost.is_empty()
            && self.scene_added.is_empty()
            && self.scene_removed.is_empty()
            && self.moved_to.is_none()
            && self.hinted.is_empty()
            && self.introduced.is_empty()
            && self.departed.is_empty()
            && self.joined.is_empty()
            && self.left.is_empty()
    }
}

/// Does `name` refer to one of the session's characters (player or NPC)?
fn is_character(state: &GameState, name: &str) -> bool {
    state.characters.iter().any(|c| names_match(&c.name, name))
}

/// Head nouns (singular, as `stem` produces them) of things that are part of
/// the setting or the atmosphere rather than objects a character could pick
/// up or use: structure, ground, weather, light, sounds and smells, vague
/// placeholders, and the places themselves. Matched against the *head* of a
/// name, so "stone walls" is scenery but "wall torch" is not, and "flask of
/// water" is an item while "water" is not.
const SCENERY_HEADS: &[&str] = &[
    "wall", "floor", "ceiling", "roof", "ground", "earth", "dirt", "soil", "air", "darkness",
    "dark", "shadow", "light", "torchlight", "firelight", "moonlight", "glow", "flame", "smoke",
    "dust", "mist", "fog", "haze", "water", "droplet", "drip", "moisture", "damp", "sound",
    "noise", "echo", "silence", "smell", "scent", "odor", "odour", "cold", "warmth", "heat",
    "breeze", "wind", "sky", "cloud", "sun", "moon", "star", "thing", "something", "stuff",
    "item", "object", "tunnel", "passage", "passageway", "corridor", "cave", "cavern", "room",
    "chamber", "hall", "entrance", "exit", "path", "trail", "decay", "rot", "mold", "mildew",
    "dampness", "step", "stair", "staircase", "mark", "crack",
];

/// Longest object name worth tracking, in words.
const MAX_OBJECT_WORDS: usize = 5;

/// Is this proposed scene object really scenery, atmosphere or a vague
/// placeholder? Looks at the head noun: the last word, or the last word
/// before "of" ("flask of water" is a "flask", so an item; "droplets of
/// moisture" is "droplets", so scenery). Names longer than
/// `MAX_OBJECT_WORDS` are treated as rambling descriptions, not objects.
fn is_scenery(name: &str) -> bool {
    if name.split_whitespace().count() > MAX_OBJECT_WORDS {
        return true;
    }
    match head_noun(name) {
        Some(head) => SCENERY_HEADS.contains(&head.as_str()),
        None => true,
    }
}

/// The head noun of a name, stemmed: the last word, or the last word
/// before "of". `None` for a blank name.
fn head_noun(name: &str) -> Option<String> {
    let words: Vec<&str> = name.split_whitespace().collect();
    let head_words = match words.iter().position(|w| w.eq_ignore_ascii_case("of")) {
        Some(0) | None => &words[..],
        Some(i) => &words[..i],
    };
    head_words.last().map(|w| stem(w))
}

/// Is `name` just the narrator re-mentioning the kind of place the player
/// is standing in ("the main tunnel" while in the "Winding Tunnel")? Such a
/// mention is not a new place to go to: both names end in the same generic
/// place noun.
fn echoes_current_place(state: &GameState, name: &str) -> bool {
    let (Some(here), Some(head)) = (state.current_location(), head_noun(name)) else {
        return false;
    };
    SCENERY_HEADS.contains(&head.as_str()) && head_noun(&here.name).as_deref() == Some(&head)
}

/// Trim, drop blanks, and cap the list length.
fn clean(items: &[String]) -> Vec<String> {
    items
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .take(MAX_ITEMS_PER_FIELD)
        .collect()
}

const ARTICLES: [&str; 4] = ["a", "an", "the", "some"];

/// Lowercase and strip surrounding punctuation.
fn clean_word(word: &str) -> String {
    word.to_lowercase()
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_string()
}

/// A deliberately tiny English singularizer - just enough that "torches"
/// and "torch", or "arrows" and "arrow", compare equal. Not linguistics;
/// a wrong guess only costs a missed match.
fn stem(word: &str) -> String {
    let w = clean_word(word);
    if w.len() > 4 && w.ends_with("ies") {
        format!("{}y", &w[..w.len() - 3])
    } else if w.len() > 4
        && (w.ends_with("ches")
            || w.ends_with("shes")
            || w.ends_with("xes")
            || w.ends_with("sses"))
    {
        w[..w.len() - 2].to_string()
    } else if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") {
        w[..w.len() - 1].to_string()
    } else {
        w
    }
}

fn tokens(name: &str) -> Vec<String> {
    name.split_whitespace()
        .map(stem)
        .filter(|t| !t.is_empty() && !ARTICLES.contains(&t.as_str()))
        .collect()
}

/// Do two item names refer to the same thing? True when one name's words
/// are all contained in the other's, ignoring case, articles and simple
/// plurals - so "torch" matches "wall torches", but "iron key" doesn't
/// match "iron door".
pub(crate) fn names_match(a: &str, b: &str) -> bool {
    let ta = tokens(a);
    let tb = tokens(b);
    if ta.is_empty() || tb.is_empty() {
        return false;
    }
    ta.iter().all(|t| tb.contains(t)) || tb.iter().all(|t| ta.contains(t))
}

/// Add a narration-introduced character at the player's current place.
/// Returns the stored label, or `None` if the proposal was dropped: a
/// blank, rambling or scenery-like label, the player's own name, or
/// someone we already track (a later "the figure" matches the existing
/// "huddled figure" instead of becoming a second person).
fn introduce_character(state: &mut GameState, spec: &NewCharacter) -> Option<String> {
    let label = strip_articles(spec.name());
    if label.is_empty()
        || label.split_whitespace().count() > MAX_CHARACTER_NAME_WORDS
        || is_scenery(&label)
        || is_character(state, &label)
    {
        return None;
    }

    // Make room: forget the oldest introduced character who is not with the
    // player. If they are all here, the newcomer is the one dropped.
    let emergent = state.characters.iter().filter(|c| c.emergent).count();
    if emergent >= MAX_EMERGENT_CHARACTERS {
        let here: Vec<String> = state
            .characters_here()
            .iter()
            .map(|c| c.name.clone())
            .collect();
        let oldest_absent = state
            .characters
            .iter()
            .position(|c| c.emergent && !here.contains(&c.name))?;
        state.characters.remove(oldest_absent);
    }

    let description: String = spec
        .description()
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .unwrap_or("an unidentified presence")
        .chars()
        .take(MAX_CHARACTER_DESCRIPTION_CHARS)
        .collect();
    let mut character = crate::domain::Character::new(label.clone(), description);
    character.emergent = true;
    character.location = state.current_location.clone();
    state.characters.push(character);
    Some(label)
}

/// Remove a narration-introduced character who has left the story. Authored
/// characters are never removed this way. Returns the stored label.
fn forget_emergent(state: &mut GameState, name: &str) -> Option<String> {
    let idx = state
        .characters
        .iter()
        .position(|c| c.emergent && names_match(&c.name, name))?;
    Some(state.characters.remove(idx).name)
}

/// "the huddled figure" -> "huddled figure": drop leading articles and
/// surrounding punctuation from a label.
fn strip_articles(label: &str) -> String {
    let mut words: Vec<&str> = label.split_whitespace().collect();
    while words
        .first()
        .is_some_and(|w| ARTICLES.contains(&clean_word(w).as_str()))
    {
        words.remove(0);
    }
    words
        .join(" ")
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_string()
}

/// Does `text` mention the thing called `name`? True when every word of
/// the name occurs in the text (case, articles and simple plurals ignored),
/// so "the Winding Tunnel" is found in "you duck into the winding tunnel".
pub(crate) fn mentions_name(text: &str, name: &str) -> bool {
    let wanted = tokens(name);
    if wanted.is_empty() {
        return false;
    }
    let present = tokens(text);
    wanted.iter().all(|w| present.contains(w))
}

/// Does the name's last word look plural ("wall torches", "boots")? Used to
/// decide whether taking one thing empties the scene of it. A false
/// positive just leaves an object in the scene.
fn looks_plural(name: &str) -> bool {
    match name.split_whitespace().last() {
        Some(last) => clean_word(last) != stem(last),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::Character;

    fn state_with_player() -> GameState {
        let mut state = GameState::new("A torchlit cave entrance");
        state
            .characters
            .push(Character::player("Kael", "A cautious ranger"));
        state
    }

    fn delta(gained: &[&str], lost: &[&str], added: &[&str], removed: &[&str]) -> StateDelta {
        let owned = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect();
        StateDelta {
            gained: owned(gained),
            lost: owned(lost),
            scene_added: owned(added),
            scene_removed: owned(removed),
            ..Default::default()
        }
    }

    #[test]
    fn parse_lenient_finds_json_inside_prose_and_defaults_missing_keys() {
        let raw = "Sure! Here you go:\n```json\n{\"gained\": [\"torch\"], \"lost\": null}\n```";
        let parsed = StateDelta::parse_lenient(raw).unwrap();
        assert_eq!(parsed.gained, vec!["torch"]);
        assert!(parsed.lost.is_empty());
        assert!(parsed.scene_added.is_empty());
    }

    #[test]
    fn parse_lenient_rejects_text_without_a_json_object() {
        assert!(StateDelta::parse_lenient("nothing changed").is_none());
        assert!(StateDelta::parse_lenient("} backwards {").is_none());
        assert!(StateDelta::parse_lenient("{\"gained\": [1, 2]}").is_none());
    }

    #[test]
    fn gaining_requires_the_item_to_be_in_the_scene() {
        let mut state = state_with_player();
        let applied = delta(&["legendary sword"], &[], &[], &[]).apply_to(&mut state);

        assert!(applied.gained.is_empty());
        assert_eq!(applied.rejected, vec!["legendary sword"]);
        assert!(state.player_character().unwrap().inventory.is_empty());
    }

    #[test]
    fn an_object_introduced_and_taken_in_the_same_turn_is_gained() {
        let mut state = state_with_player();
        let applied = delta(&["rusty key"], &[], &["rusty key"], &[]).apply_to(&mut state);

        assert_eq!(applied.gained, vec!["rusty key"]);
        assert_eq!(state.player_character().unwrap().inventory, vec!["rusty key"]);
        // A singular object is gone from the scene once taken.
        assert!(state.scene_objects.is_empty());
    }

    #[test]
    fn taking_one_of_several_leaves_the_rest_in_the_scene() {
        let mut state = state_with_player();
        state.scene_objects.push("wall torches".to_string());

        let applied = delta(&["wall torch"], &[], &[], &[]).apply_to(&mut state);

        assert_eq!(applied.gained, vec!["wall torch"]);
        assert_eq!(state.scene_objects, vec!["wall torches"]);
    }

    #[test]
    fn characters_are_never_treated_as_objects() {
        let mut state = state_with_player();
        state
            .characters
            .push(Character::new("Old Man Rue", "A hermit who lives nearby"));

        let applied = delta(&["Old Man Rue"], &[], &["Old Man Rue"], &[]).apply_to(&mut state);

        assert!(applied.gained.is_empty());
        assert!(applied.scene_added.is_empty());
        assert_eq!(applied.rejected.len(), 2);
        assert!(state.scene_objects.is_empty());
        assert!(state.player_character().unwrap().inventory.is_empty());
    }

    #[test]
    fn listing_a_taken_object_as_removed_does_not_wipe_out_the_rest() {
        let mut state = state_with_player();
        state.scene_objects.push("wall torches".to_string());

        // Models tend to report a taken object under scene_removed too.
        let applied = delta(&["torch"], &[], &[], &["torch"]).apply_to(&mut state);

        assert_eq!(applied.gained, vec!["torch"]);
        assert!(applied.scene_removed.is_empty());
        assert_eq!(state.scene_objects, vec!["wall torches"]);
    }

    #[test]
    fn re_adding_a_known_object_does_not_duplicate_it() {
        let mut state = state_with_player();
        state.scene_objects.push("wall torches".to_string());

        delta(&[], &[], &["wall torch"], &[]).apply_to(&mut state);

        assert_eq!(state.scene_objects.len(), 1);
    }

    #[test]
    fn losing_requires_actually_carrying_the_item() {
        let mut state = state_with_player();
        state
            .player_character_mut()
            .unwrap()
            .inventory
            .push("three arrows".to_string());

        let applied = delta(&[], &["arrow", "magic ring"], &[], &[]).apply_to(&mut state);

        assert_eq!(applied.lost, vec!["three arrows"]);
        assert_eq!(applied.rejected, vec!["magic ring"]);
        assert!(state.player_character().unwrap().inventory.is_empty());
    }

    #[test]
    fn scene_removed_takes_matching_objects_out() {
        let mut state = state_with_player();
        state.scene_objects.push("wall torches".to_string());
        state.scene_objects.push("stone archway".to_string());

        let applied = delta(&[], &[], &[], &["torch", "dragon"]).apply_to(&mut state);

        assert_eq!(applied.scene_removed, vec!["torch"]);
        assert_eq!(state.scene_objects, vec!["stone archway"]);
    }

    #[test]
    fn gains_are_rejected_when_there_is_no_player_character() {
        let mut state = GameState::new("An empty hall");
        state.scene_objects.push("lantern".to_string());

        let applied = delta(&["lantern"], &[], &[], &[]).apply_to(&mut state);

        assert!(applied.gained.is_empty());
        assert_eq!(applied.rejected, vec!["lantern"]);
        assert_eq!(state.scene_objects, vec!["lantern"]);
    }

    #[test]
    fn names_match_ignores_case_articles_and_simple_plurals() {
        assert!(names_match("torch", "Wall Torches"));
        assert!(names_match("the rusty key", "rusty key"));
        assert!(names_match("arrow", "three arrows"));
        assert!(names_match("boxes", "box"));
        assert!(!names_match("iron key", "iron door"));
        assert!(!names_match("", "torch"));
    }

    #[test]
    fn plural_detection_looks_at_the_last_word() {
        assert!(looks_plural("wall torches"));
        assert!(looks_plural("boots"));
        assert!(!looks_plural("rusty key"));
        assert!(!looks_plural("brass"));
    }

    fn state_with_map() -> GameState {
        let mut state = state_with_player();
        let mut entrance = crate::domain::Location::new("Cave Entrance");
        entrance.description = "A torchlit cave mouth".to_string();
        let tunnel = crate::domain::Location::new("Tunnel");
        state.locations = vec![entrance, tunnel];
        state.link(0, 1);
        state.current_location = Some("Cave Entrance".to_string());
        state
            .characters
            .push(Character::new("Mira", "A friendly scout"));
        state
    }

    #[test]
    fn a_proposed_move_is_validated_against_the_map() {
        let mut state = state_with_map();
        state.scene_objects.push("wall torches".to_string());

        let walk = StateDelta {
            moved_to: Some("the tunnel".to_string()),
            place_description: Some("A narrow, dripping tunnel.".to_string()),
            ..Default::default()
        };
        let applied = walk.apply_to(&mut state);

        assert_eq!(applied.moved_to.as_deref(), Some("Tunnel"));
        assert!(!applied.is_empty());
        assert_eq!(state.current_location.as_deref(), Some("Tunnel"));
        assert_eq!(state.current_location().unwrap().description, "A narrow, dripping tunnel.");
        // The torches stayed behind.
        assert!(state.scene_objects.is_empty());

        // A character is not a place, and neither is the player's own spot.
        let bogus = StateDelta {
            moved_to: Some("Mira".to_string()),
            ..Default::default()
        };
        assert_eq!(bogus.apply_to(&mut state).rejected, vec!["Mira"]);
        let stay = StateDelta {
            moved_to: Some("Tunnel".to_string()),
            ..Default::default()
        };
        let applied = stay.apply_to(&mut state);
        assert!(applied.moved_to.is_none() && applied.rejected.is_empty());
    }

    #[test]
    fn objects_introduced_on_arrival_land_in_the_new_place() {
        let mut state = state_with_map();
        state.scene_objects.push("wall torches".to_string());

        let walk = StateDelta {
            moved_to: Some("Tunnel".to_string()),
            scene_added: vec!["rusty lantern".to_string()],
            gained: vec!["rusty lantern".to_string()],
            ..Default::default()
        };
        let applied = walk.apply_to(&mut state);

        assert_eq!(applied.gained, vec!["rusty lantern"]);
        assert_eq!(state.locations[0].objects, vec!["wall torches"]);
    }

    #[test]
    fn hints_and_party_changes_are_applied_and_checked() {
        let mut state = state_with_map();

        let delta = StateDelta {
            places_hinted: vec!["Old Watchtower".to_string(), "Mira".to_string(), "Tunnel".to_string()],
            joined_party: vec!["Mira".to_string(), "Nobody".to_string()],
            ..Default::default()
        };
        let applied = delta.apply_to(&mut state);

        assert_eq!(applied.hinted, vec!["Old Watchtower"]);
        assert_eq!(applied.joined, vec!["Mira"]);
        // "Mira" is no place; "Nobody" is no one. "Tunnel" is already known
        // and quietly ignored.
        assert_eq!(applied.rejected, vec!["Nobody", "Mira"]);

        let leave = StateDelta {
            left_party: vec!["Mira".to_string()],
            ..Default::default()
        };
        assert_eq!(leave.apply_to(&mut state).left, vec!["Mira"]);
    }

    #[test]
    fn new_fields_parse_leniently_from_model_json() {
        let raw = r#"Here: {"moved_to": "Tunnel", "places_hinted": null, "joined_party": ["Mira"], "gained": []}"#;
        let parsed = StateDelta::parse_lenient(raw).unwrap();

        assert_eq!(parsed.moved_to.as_deref(), Some("Tunnel"));
        assert!(parsed.places_hinted.is_empty());
        assert_eq!(parsed.joined_party, vec!["Mira"]);
        assert!(parsed.place_description.is_none());
    }

    #[test]
    fn scenery_and_atmosphere_never_become_scene_objects() {
        let mut state = state_with_player();
        // The list a real 8B model produced for one tunnel turn, plus real
        // objects that must survive.
        let junk = [
            "damp earth", "smoke", "stone walls", "uneven floor", "darkness", "things",
            "tiny droplets of moisture", "the air", "faint torchlight", "a very long rambling description of rocks",
        ];
        let real = ["rusty lantern", "wall torch", "flask of water", "stone archway", "coil of rope"];
        let all: Vec<String> = junk.iter().chain(real.iter()).map(|s| s.to_string()).collect();
        let mut proposed = StateDelta::default();
        proposed.scene_added = all[..8].to_vec();
        let mut applied = proposed.apply_to(&mut state);
        proposed.scene_added = all[8..].to_vec();
        let second = proposed.apply_to(&mut state);
        applied.rejected.extend(second.rejected);

        assert_eq!(
            state.scene_objects,
            vec!["rusty lantern", "wall torch", "flask of water", "stone archway", "coil of rope"]
        );
        assert_eq!(applied.rejected.len(), junk.len());
        assert!(applied.rejected.contains(&"stone walls".to_string()));
    }

    fn newcomer(name: &str, description: &str) -> NewCharacter {
        NewCharacter::Described {
            name: name.to_string(),
            description: Some(description.to_string()),
        }
    }

    #[test]
    fn repeated_keys_are_merged_instead_of_losing_the_whole_turn() {
        // The real shape of the failure: the model emitted two copies of
        // new_characters / left_scene, the first one carrying the content.
        let raw = r#"{"scene_added": ["lantern"], "new_characters": [{"name": "huddled figure", "description": "a still figure"}], "left_scene": [], "moved_to": "Tunnel", "new_characters": [], "left_scene": ["raspy voice"]}"#;

        let parsed = StateDelta::parse_lenient(raw).expect("duplicate keys must not be fatal");

        assert_eq!(parsed.scene_added, vec!["lantern"]);
        assert_eq!(parsed.moved_to.as_deref(), Some("Tunnel"));
        // The empty repeat did not erase the real value...
        assert_eq!(parsed.new_characters.len(), 1);
        // ...and a later non-empty one replaced an earlier empty one.
        assert_eq!(parsed.left_scene, vec!["raspy voice"]);

        // Still garbage in, nothing out.
        assert!(StateDelta::parse_lenient("{\"a\": 1, \"a\": ").is_none());
    }

    #[test]
    fn new_characters_survive_the_shapes_small_models_actually_send() {
        let parse = |field: &str| {
            StateDelta::parse_lenient(&format!(r#"{{"gained": ["key"], "new_characters": {field}}}"#))
                .expect("the rest of the turn must not be lost")
        };

        // A lone object instead of a list (seen from a 3B model).
        let lone = parse(r#"{"name": "huddled figure", "description": "a still figure"}"#);
        assert_eq!(lone.new_characters, vec![newcomer("huddled figure", "a still figure")]);
        assert_eq!(lone.gained, vec!["key"]);

        // A name -> description map.
        let map = parse(r#"{"raspy voice": "speaks from the dark"}"#);
        assert_eq!(map.new_characters, vec![newcomer("raspy voice", "speaks from the dark")]);

        // A bare string, null, a number, and junk inside a list.
        assert_eq!(parse(r#""stranger""#).new_characters, vec![NewCharacter::Label("stranger".into())]);
        assert!(parse("null").new_characters.is_empty());
        assert!(parse("7").new_characters.is_empty());
        assert_eq!(parse(r#"["watcher", 3, {"nope": 1}]"#).new_characters.len(), 1);
    }

    #[test]
    fn new_characters_accept_a_label_or_an_object_and_null() {
        let raw = r#"{"new_characters": ["huddled figure", {"name": "raspy voice", "description": "speaks from the dark"}, {"name": "stranger"}], "left_scene": null}"#;
        let parsed = StateDelta::parse_lenient(raw).unwrap();

        assert_eq!(parsed.new_characters.len(), 3);
        assert_eq!(parsed.new_characters[0], NewCharacter::Label("huddled figure".to_string()));
        assert_eq!(parsed.new_characters[1].description(), Some("speaks from the dark"));
        assert_eq!(parsed.new_characters[2].description(), None);
        assert!(parsed.left_scene.is_empty());
    }

    #[test]
    fn an_introduced_character_is_tracked_at_the_current_place() {
        let mut state = state_with_map();
        state.move_player("Tunnel", None);

        let delta = StateDelta {
            new_characters: vec![newcomer("the huddled figure", "a still figure in the shadows")],
            ..Default::default()
        };
        let applied = delta.apply_to(&mut state);

        assert_eq!(applied.introduced, vec!["huddled figure"]);
        assert!(!applied.is_empty());
        let figure = state.characters.iter().find(|c| c.emergent).unwrap();
        assert_eq!(figure.name, "huddled figure");
        assert_eq!(figure.description, "a still figure in the shadows");
        assert_eq!(figure.location.as_deref(), Some("Tunnel"));
        assert!(state.characters_here().iter().any(|c| c.name == "huddled figure"));

        // Walk away: the figure stays where it was.
        state.move_player("Cave Entrance", None);
        assert!(!state.characters_here().iter().any(|c| c.name == "huddled figure"));
    }

    #[test]
    fn repeat_mentions_and_junk_do_not_become_characters() {
        let mut state = state_with_map(); // has Kael (player) and Mira (NPC)
        let first = StateDelta {
            new_characters: vec![NewCharacter::Label("huddled figure".to_string())],
            ..Default::default()
        };
        first.apply_to(&mut state);

        let delta = StateDelta {
            new_characters: vec![
                NewCharacter::Label("the figure".to_string()), // already tracked
                NewCharacter::Label("Mira".to_string()),       // authored NPC
                NewCharacter::Label("Kael".to_string()),       // the player
                NewCharacter::Label("the darkness".to_string()), // scenery
                NewCharacter::Label("a very long rambling description of someone".to_string()),
                NewCharacter::Label("   ".to_string()),
            ],
            ..Default::default()
        };
        let applied = delta.apply_to(&mut state);

        assert!(applied.introduced.is_empty());
        assert_eq!(state.characters.iter().filter(|c| c.emergent).count(), 1);
        assert_eq!(state.characters.len(), 3); // Kael, Mira, huddled figure
    }

    #[test]
    fn only_introduced_characters_can_leave_the_scene() {
        let mut state = state_with_map();
        StateDelta {
            new_characters: vec![NewCharacter::Label("raspy voice".to_string())],
            ..Default::default()
        }
        .apply_to(&mut state);

        let delta = StateDelta {
            left_scene: vec!["the voice".to_string(), "Mira".to_string(), "nobody".to_string()],
            ..Default::default()
        };
        let applied = delta.apply_to(&mut state);

        assert_eq!(applied.departed, vec!["raspy voice"]);
        // Mira is authored and survives; "nobody" was never there.
        assert_eq!(applied.rejected, vec!["Mira", "nobody"]);
        assert!(state.characters.iter().any(|c| c.name == "Mira"));
        assert!(!state.characters.iter().any(|c| c.emergent));
    }

    #[test]
    fn the_oldest_absent_newcomer_is_forgotten_to_make_room() {
        let mut state = state_with_map();
        let introduce = |state: &mut GameState, name: &str| {
            StateDelta {
                new_characters: vec![NewCharacter::Label(name.to_string())],
                ..Default::default()
            }
            .apply_to(state)
        };
        // Fill the cap with newcomers at the entrance, then leave them.
        for i in 0..MAX_EMERGENT_CHARACTERS {
            introduce(&mut state, &format!("wanderer {}", ["alpha", "bravo", "charlie", "delta", "golf", "foxtrot"][i]));
        }
        state.move_player("Tunnel", None);

        let applied = introduce(&mut state, "lantern bearer");

        assert_eq!(applied.introduced, vec!["lantern bearer"]);
        let names: Vec<&str> = state
            .characters
            .iter()
            .filter(|c| c.emergent)
            .map(|c| c.name.as_str())
            .collect();
        assert_eq!(names.len(), MAX_EMERGENT_CHARACTERS);
        assert!(!names.contains(&"wanderer alpha")); // the oldest went
        assert!(names.contains(&"lantern bearer"));

        // When every newcomer is right here, the newest is the one dropped.
        let mut crowded = state_with_map();
        for name in ["one", "two", "three", "four", "five", "six"] {
            introduce(&mut crowded, &format!("person {name}"));
        }
        let applied = introduce(&mut crowded, "seventh person");
        assert!(applied.introduced.is_empty());
    }

    #[test]
    fn re_mentioning_the_current_kind_of_place_is_not_a_new_hint() {
        let mut state = state_with_map();
        state.move_player("Tunnel", None);

        let delta = StateDelta {
            places_hinted: vec!["the main tunnel".to_string(), "Old Watchtower".to_string()],
            ..Default::default()
        };
        let applied = delta.apply_to(&mut state);

        // "main tunnel" echoes the Tunnel the player is in; the watchtower
        // is genuinely new.
        assert_eq!(applied.rejected, vec!["the main tunnel"]);
        assert_eq!(applied.hinted, vec!["Old Watchtower"]);
        assert!(state.find_location("main tunnel").is_some()); // it matches "Tunnel"

        // A different kind of place with a tunnel-ish name elsewhere is fine
        // when the player is not standing in one.
        state.move_player("Cave Entrance", None);
        let delta = StateDelta {
            places_hinted: vec!["Smugglers Cave".to_string()],
            ..Default::default()
        };
        assert_eq!(delta.apply_to(&mut state).hinted, vec!["Smugglers Cave"]);
    }

    #[test]
    fn is_scenery_looks_at_the_head_noun_not_any_word() {
        assert!(is_scenery("stone walls"));
        assert!(is_scenery("the cave entrance"));
        assert!(is_scenery("droplets of moisture"));
        assert!(is_scenery("smooth stone steps"));
        assert!(is_scenery("scratch mark"));
        assert!(!is_scenery("jagged rock"));
        assert!(!is_scenery("wall torch"));
        assert!(!is_scenery("bucket of water"));
        assert!(!is_scenery("light crossbow"));
        assert!(is_scenery(""));
    }

    #[test]
    fn scene_objects_are_capped_oldest_first() {
        let mut state = state_with_player();
        state.scene_objects = (0..MAX_SCENE_OBJECTS)
            .map(|i| format!("object{i}"))
            .collect();

        delta(&[], &[], &["brand new lantern"], &[]).apply_to(&mut state);

        assert_eq!(state.scene_objects.len(), MAX_SCENE_OBJECTS);
        assert!(!state.scene_objects.contains(&"object0".to_string()));
        assert_eq!(state.scene_objects.last().unwrap(), "brand new lantern");
    }
}
