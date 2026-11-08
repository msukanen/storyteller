//! Places and who is where: the rules for moving the player around, hearing
//! about new places, party members, and patrolling NPCs.
//!
//! Like item changes (`changes.rs`), the model only *proposes* movement;
//! everything here is plain Rust that checks the proposal against the map.
//! Movement is adjacent-only: the player can walk to a place linked from
//! where they stand, or into a brand-new place the narration just invented
//! (which becomes linked to where they came from). Distant travel (methods,
//! time) is deliberately out of scope for now.
//!
//! All of this is inert unless `GameState::current_location` is set, so
//! scenarios without locations play exactly as before.

use crate::changes::names_match;
use crate::domain::{Character, GameState, Location, StoryEvent};

/// Hard cap on tracked places so a rambling model can't grow the map (and
/// the prompt that describes it) without bound.
const MAX_LOCATIONS: usize = 64;

/// Longest place name / description we accept from the model.
const MAX_NAME_CHARS: usize = 60;
const MAX_DESCRIPTION_CHARS: usize = 400;

/// Patrolling NPCs advance one stop every this many player turns.
pub const PATROL_PERIOD: usize = 4;

/// How a proposed move went.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoveOutcome {
    /// The player is now at this location (named as stored).
    Moved(String),
    /// The player is already there; nothing to do.
    AlreadyThere,
    /// Not adjacent, no map to move on, or a nonsense name.
    Rejected,
}

/// The game's verdict on an attempt to go somewhere the player cannot reach
/// in a single move. Handed to the narrator before it writes the beat, so
/// it can't narrate the player arriving - the same idea as the stat-check
/// ruling (`CheckOutcome`), but for geography.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TravelRuling {
    /// The known place the player tried to reach (named as stored).
    pub destination: String,
    /// Where the player is standing.
    pub from: String,
    /// The places that *are* within reach from here.
    pub reachable: Vec<String>,
    /// The first stop on the shortest known way to the destination, when
    /// the map connects them - something in-world for the narrator to point
    /// the player toward instead of talking about distances.
    pub via: Option<String>,
}

/// The player is setting off for a reachable place, and some characters are
/// not coming. The move is only applied *after* the narration, so without
/// being told, the narrator still has everyone standing with the player and
/// writes the left-behind characters into the new place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Departure {
    pub from: String,
    pub destination: String,
    /// Characters who stay at `from` (placed there, and not in the party).
    pub staying: Vec<String>,
}

/// What the narrator is told about where the player is trying to go.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Journey {
    /// Out of reach: the player must not arrive.
    Blocked(TravelRuling),
    /// Reachable, and these characters stay behind.
    Leaving(Departure),
}

fn same(a: &str, b: &str) -> bool {
    a.trim().eq_ignore_ascii_case(b.trim())
}

fn truncate_chars(text: &str, max: usize) -> String {
    text.trim().chars().take(max).collect()
}

impl GameState {
    /// Index of the location named `name`: an exact (case-insensitive)
    /// match first, then a fuzzy one ("the cave" -> "Cave Entrance").
    pub fn find_location(&self, name: &str) -> Option<usize> {
        self.locations
            .iter()
            .position(|l| same(&l.name, name))
            .or_else(|| self.locations.iter().position(|l| names_match(&l.name, name)))
    }

    /// The location the player is in, if places are tracked.
    pub fn current_location(&self) -> Option<&Location> {
        let name = self.current_location.as_deref()?;
        self.locations.iter().find(|l| same(&l.name, name))
    }

    fn current_location_index(&self) -> Option<usize> {
        let name = self.current_location.as_deref()?;
        self.locations.iter().position(|l| same(&l.name, name))
    }

    /// Make two places adjacent (both directions). No-op if either index is
    /// out of range, they are the same place, or they are already linked.
    pub fn link(&mut self, a: usize, b: usize) {
        if a == b || a >= self.locations.len() || b >= self.locations.len() {
            return;
        }
        let (name_a, name_b) = (self.locations[a].name.clone(), self.locations[b].name.clone());
        if !self.locations[a].exits.iter().any(|e| same(e, &name_b)) {
            self.locations[a].exits.push(name_b);
        }
        if !self.locations[b].exits.iter().any(|e| same(e, &name_a)) {
            self.locations[b].exits.push(name_a);
        }
    }

    /// Characters other than the player who are with the player right now:
    /// party members, anyone placed at the current location, and anyone
    /// unplaced. Without place tracking, every non-player character.
    pub fn characters_here(&self) -> Vec<&Character> {
        let here = self.current_location.as_deref();
        self.characters
            .iter()
            .filter(|c| !c.is_player)
            .filter(|c| match (here, c.location.as_deref()) {
                (None, _) => true,
                (Some(_), _) if c.follows_player => true,
                (Some(here), Some(loc)) => same(here, loc),
                (Some(_), None) => true,
            })
            .collect()
    }

    /// Hold a proposed destination ("the referee thinks the player is
    /// trying to go to X") against the map. `Some` only when X is a known
    /// place that is neither here nor adjacent: that is the case the
    /// narrator must be told about. An unknown name is allowed through,
    /// since it may be a new place the narrator invents next door (the
    /// "discovered" half of the map); `move_player` links it up if the
    /// player really does end up there.
    pub fn resolve_travel(&self, destination: &str) -> Option<TravelRuling> {
        let cur = self.current_location_index()?;
        let dest = self.find_location(destination.trim())?;
        if dest == cur {
            return None;
        }
        let via = self.first_step_towards(cur, dest);
        let from = &self.locations[cur];
        let dest = &self.locations[dest];
        if from.exits.iter().any(|e| same(e, &dest.name)) {
            return None;
        }
        Some(TravelRuling {
            destination: dest.name.clone(),
            from: from.name.clone(),
            reachable: from.exits.clone(),
            via,
        })
    }

    /// The stored name of `destination` if it is a known place directly
    /// adjacent to where the player stands (and not the current place):
    /// somewhere they can walk to right now. Used to remember what the
    /// referee thought the player was going for.
    pub fn adjacent_destination(&self, destination: &str) -> Option<String> {
        let cur = self.current_location_index()?;
        let dest = self.find_location(destination.trim())?;
        if dest == cur {
            return None;
        }
        let name = &self.locations[dest].name;
        self.locations[cur]
            .exits
            .iter()
            .any(|e| same(e, name))
            .then(|| name.clone())
    }

    /// Everything the narrator needs to know about the player's intended
    /// destination: out of reach (`Blocked`), or reachable with some
    /// characters staying behind (`Leaving`). `None` when there is nothing
    /// to say - no map, an unknown place (maybe a new one next door), the
    /// current place, or a reachable one nobody is left behind from.
    pub fn plan_journey(&self, destination: &str) -> Option<Journey> {
        if let Some(blocked) = self.resolve_travel(destination) {
            return Some(Journey::Blocked(blocked));
        }
        let cur = self.current_location_index()?;
        let dest = self.find_location(destination.trim())?;
        if dest == cur {
            return None;
        }
        // Only characters actually placed here and not travelling with the
        // player stay behind; unplaced ones count as present everywhere.
        let staying: Vec<String> = self
            .characters_here()
            .into_iter()
            .filter(|c| c.location.is_some() && !c.follows_player)
            .map(|c| c.name.clone())
            .collect();
        if staying.is_empty() {
            return None;
        }
        Some(Journey::Leaving(Departure {
            from: self.locations[cur].name.clone(),
            destination: self.locations[dest].name.clone(),
            staying,
        }))
    }

    /// Breadth-first search over the exits: the name of the first place to
    /// go through on a shortest route from `from` to `to`, if there is one.
    fn first_step_towards(&self, from: usize, to: usize) -> Option<String> {
        let index_of = |name: &str| self.locations.iter().position(|l| same(&l.name, name));
        let mut seen = vec![false; self.locations.len()];
        seen[from] = true;
        let mut queue = std::collections::VecDeque::new();
        for exit in &self.locations[from].exits {
            if let Some(i) = index_of(exit) {
                if !seen[i] {
                    seen[i] = true;
                    queue.push_back((i, i));
                }
            }
        }
        while let Some((at, first)) = queue.pop_front() {
            if at == to {
                return Some(self.locations[first].name.clone());
            }
            for exit in &self.locations[at].exits {
                if let Some(i) = index_of(exit) {
                    if !seen[i] {
                        seen[i] = true;
                        queue.push_back((i, first));
                    }
                }
            }
        }
        None
    }

    /// Try to move the player to `target`. `description` is the narrator's
    /// own description of the place, used to flesh it out the first time it
    /// is visited if it has none yet.
    pub fn move_player(&mut self, target: &str, description: Option<&str>) -> MoveOutcome {
        let target = truncate_chars(target, MAX_NAME_CHARS);
        let Some(cur) = self.current_location_index() else {
            return MoveOutcome::Rejected;
        };
        if target.is_empty() {
            return MoveOutcome::Rejected;
        }

        let dest = match self.find_location(&target) {
            Some(i) if i == cur => return MoveOutcome::AlreadyThere,
            Some(i) => {
                let dest_name = &self.locations[i].name;
                if !self.locations[cur].exits.iter().any(|e| same(e, dest_name)) {
                    return MoveOutcome::Rejected;
                }
                i
            }
            None => {
                // A place the narration just invented, entered the same
                // turn: it joins the map, linked to where the player was.
                if self.locations.len() >= MAX_LOCATIONS {
                    return MoveOutcome::Rejected;
                }
                self.locations.push(Location::new(target));
                let i = self.locations.len() - 1;
                self.link(cur, i);
                i
            }
        };

        // Carry the scene's objects along: leave this place's behind with
        // it, pick up the destination's.
        let left_behind = std::mem::take(&mut self.scene_objects);
        self.locations[cur].objects = left_behind;
        self.scene_objects = std::mem::take(&mut self.locations[dest].objects);

        let dest_loc = &mut self.locations[dest];
        dest_loc.visited = true;
        if dest_loc.is_hint() {
            if let Some(text) = description.map(|d| truncate_chars(d, MAX_DESCRIPTION_CHARS)) {
                dest_loc.description = text;
            }
        }
        let dest_name = dest_loc.name.clone();
        self.current_location = Some(dest_name.clone());

        for character in &mut self.characters {
            if character.is_player || character.follows_player {
                character.location = Some(dest_name.clone());
            }
        }
        MoveOutcome::Moved(dest_name)
    }

    /// Record a place the narration mentioned but the player has not been
    /// to: a hint, reachable from where it was heard. Returns the stored
    /// name, or `None` if it was already known (or there is no map).
    pub fn add_hint(&mut self, name: &str) -> Option<String> {
        let name = truncate_chars(name, MAX_NAME_CHARS);
        let cur = self.current_location_index()?;
        if name.is_empty()
            || self.find_location(&name).is_some()
            || self.locations.len() >= MAX_LOCATIONS
        {
            return None;
        }
        self.locations.push(Location::new(name.clone()));
        let i = self.locations.len() - 1;
        self.link(cur, i);
        Some(name)
    }

    /// Have an NPC join (`true`) or leave (`false`) the player's party.
    /// Joining requires them to be with the player right now; leaving drops
    /// them where the player currently is. Returns whether it applied.
    pub fn set_follows(&mut self, name: &str, follows: bool) -> bool {
        let here = self.current_location.clone();
        let present: Vec<String> = self
            .characters_here()
            .iter()
            .map(|c| c.name.clone())
            .collect();
        let Some(character) = self
            .characters
            .iter_mut()
            .find(|c| !c.is_player && names_match(&c.name, name))
        else {
            return false;
        };
        if follows {
            if !present.contains(&character.name) {
                return false;
            }
            character.follows_player = true;
        } else {
            if !character.follows_player {
                return false;
            }
            character.follows_player = false;
            character.location = here;
        }
        true
    }

    /// Number of turns the player has taken so far.
    pub fn turn_count(&self) -> usize {
        self.history
            .iter()
            .filter(|e| matches!(e, StoryEvent::PlayerInput { .. }))
            .count()
    }

    /// Step patrolling NPCs along their routes. Every `PATROL_PERIOD` turns
    /// each NPC with a non-empty `patrol` moves to its next stop - unless
    /// they are in the party or in the same place as the player, so nobody
    /// wanders off in the middle of a scene. Empty patrol = static.
    pub fn advance_patrols(&mut self) {
        let turn = self.turn_count();
        if self.current_location.is_none() || turn == 0 || turn % PATROL_PERIOD != 0 {
            return;
        }
        let here = self.current_location.clone().unwrap_or_default();
        for character in &mut self.characters {
            if character.is_player || character.follows_player || character.patrol.is_empty() {
                continue;
            }
            if character.location.as_deref().is_some_and(|l| same(l, &here)) {
                continue;
            }
            character.patrol_pos = (character.patrol_pos + 1) % character.patrol.len();
            character.location = Some(character.patrol[character.patrol_pos].clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entrance <-> Tunnel <-> Cavern, with "Old Watchtower" only a hint
    /// from the Entrance. Player Kael starts at the Entrance.
    fn world() -> GameState {
        let mut state = GameState::new("A torchlit cave entrance");
        let mut entrance = Location::new("Cave Entrance");
        entrance.description = "A torchlit cave mouth".to_string();
        entrance.visited = true;
        state.locations.push(entrance);
        let mut tunnel = Location::new("Tunnel");
        tunnel.description = "A low, damp tunnel".to_string();
        tunnel.objects.push("rusty lantern".to_string());
        state.locations.push(tunnel);
        state.locations.push(Location::new("Cavern"));
        state.locations.push(Location::new("Old Watchtower"));
        state.link(0, 1);
        state.link(1, 2);
        state.link(0, 3);
        state.current_location = Some("Cave Entrance".to_string());
        state.scene_objects.push("wall torches".to_string());
        let mut kael = Character::player("Kael", "A ranger");
        kael.location = Some("Cave Entrance".to_string());
        state.characters.push(kael);
        state
    }

    fn npc(name: &str, location: Option<&str>) -> Character {
        let mut c = Character::new(name, "An NPC");
        c.location = location.map(str::to_string);
        c
    }

    #[test]
    fn moving_to_an_adjacent_place_works_and_swaps_scene_objects() {
        let mut state = world();

        let outcome = state.move_player("tunnel", None);

        assert_eq!(outcome, MoveOutcome::Moved("Tunnel".to_string()));
        assert_eq!(state.current_location.as_deref(), Some("Tunnel"));
        assert_eq!(state.scene_objects, vec!["rusty lantern"]);
        assert_eq!(state.locations[0].objects, vec!["wall torches"]);
        assert!(state.locations[1].visited);
    }

    #[test]
    fn moving_somewhere_not_adjacent_is_rejected() {
        let mut state = world();

        assert_eq!(state.move_player("Cavern", None), MoveOutcome::Rejected);
        assert_eq!(state.current_location.as_deref(), Some("Cave Entrance"));
        assert_eq!(state.scene_objects, vec!["wall torches"]);
    }

    #[test]
    fn moving_to_where_you_already_are_is_not_a_move() {
        let mut state = world();
        assert_eq!(
            state.move_player("the cave entrance", None),
            MoveOutcome::AlreadyThere
        );
    }

    #[test]
    fn a_new_place_is_created_linked_back_and_gets_the_narrators_description() {
        let mut state = world();

        let outcome = state.move_player("Hidden Grotto", Some("A glittering, echoing grotto."));

        assert_eq!(outcome, MoveOutcome::Moved("Hidden Grotto".to_string()));
        let grotto = state.current_location().unwrap();
        assert_eq!(grotto.description, "A glittering, echoing grotto.");
        assert_eq!(grotto.exits, vec!["Cave Entrance"]);
        assert!(state.locations[0].exits.iter().any(|e| e == "Hidden Grotto"));
        // ...and you can walk back.
        assert_eq!(
            state.move_player("Cave Entrance", None),
            MoveOutcome::Moved("Cave Entrance".to_string())
        );
    }

    #[test]
    fn an_existing_description_is_canon_and_never_overwritten() {
        let mut state = world();

        state.move_player("Tunnel", Some("A totally different tunnel."));

        assert_eq!(state.current_location().unwrap().description, "A low, damp tunnel");
    }

    #[test]
    fn a_hint_is_fleshed_out_on_first_visit_then_frozen() {
        let mut state = world();

        state.move_player("Old Watchtower", Some("A crumbling stone tower."));
        state.move_player("Cave Entrance", None);
        state.move_player("Old Watchtower", Some("A shiny new tower."));

        assert_eq!(state.current_location().unwrap().description, "A crumbling stone tower.");
    }

    #[test]
    fn hints_are_reachable_only_from_where_they_were_heard() {
        let mut state = world();

        assert_eq!(state.add_hint("Smuggler's Cove"), Some("Smuggler's Cove".to_string()));
        // Known places are not re-added.
        assert_eq!(state.add_hint("the tunnel"), None);
        state.move_player("Tunnel", None);
        assert_eq!(state.move_player("Smuggler's Cove", None), MoveOutcome::Rejected);
        state.move_player("Cave Entrance", None);
        assert!(matches!(
            state.move_player("Smuggler's Cove", None),
            MoveOutcome::Moved(_)
        ));
    }

    #[test]
    fn only_known_unreachable_places_get_a_travel_ruling() {
        let state = world();

        // Cavern is two steps away (Entrance -> Tunnel -> Cavern).
        let ruling = state.resolve_travel("the cavern").unwrap();
        assert_eq!(ruling.destination, "Cavern");
        assert_eq!(ruling.from, "Cave Entrance");
        assert_eq!(ruling.reachable, vec!["Tunnel", "Old Watchtower"]);
        // ...and the way there starts through the Tunnel.
        assert_eq!(ruling.via.as_deref(), Some("Tunnel"));

        // A place the map does not connect has no route.
        let mut state = world();
        state.locations.push(Location::new("Moon Base"));
        assert_eq!(state.resolve_travel("Moon Base").unwrap().via, None);

        // Adjacent, hinted-but-adjacent, here, and never-heard-of places
        // all pass without a ruling.
        assert!(state.resolve_travel("Tunnel").is_none());
        assert!(state.resolve_travel("old watchtower").is_none());
        assert!(state.resolve_travel("Cave Entrance").is_none());
        assert!(state.resolve_travel("Hidden Grotto").is_none());
        assert!(state.resolve_travel("  ").is_none());

        assert!(GameState::new("No map").resolve_travel("Cavern").is_none());
    }

    #[test]
    fn adjacent_destination_is_a_known_neighbor_only() {
        let state = world();

        assert_eq!(state.adjacent_destination("the tunnel").as_deref(), Some("Tunnel"));
        assert_eq!(
            state.adjacent_destination("old watchtower").as_deref(),
            Some("Old Watchtower")
        );
        assert!(state.adjacent_destination("Cavern").is_none()); // two steps
        assert!(state.adjacent_destination("Cave Entrance").is_none()); // here
        assert!(state.adjacent_destination("Hidden Grotto").is_none()); // unknown
        assert!(GameState::new("No map").adjacent_destination("Tunnel").is_none());
    }

    #[test]
    fn leaving_names_who_stays_behind_and_skips_the_party() {
        let mut state = world();
        state.characters.push(npc("Rue", Some("Cave Entrance")));
        state.characters.push(npc("Mira", Some("Cave Entrance")));
        state.characters.push(npc("Drifter", None)); // unplaced: goes along
        state.characters.push(npc("Garrick", Some("Tunnel"))); // not here
        state.set_follows("Mira", true);

        let Some(Journey::Leaving(departure)) = state.plan_journey("the tunnel") else {
            panic!("expected a departure");
        };
        assert_eq!(departure.from, "Cave Entrance");
        assert_eq!(departure.destination, "Tunnel");
        assert_eq!(departure.staying, vec!["Rue"]);

        // Out of reach is a different message entirely.
        assert!(matches!(state.plan_journey("Cavern"), Some(Journey::Blocked(_))));
        // Nothing to say: here, unknown, no map, or nobody left behind.
        assert!(state.plan_journey("Cave Entrance").is_none());
        assert!(state.plan_journey("Hidden Grotto").is_none());
        assert!(GameState::new("No map").plan_journey("Tunnel").is_none());
        state.characters.retain(|c| c.name != "Rue");
        assert!(state.plan_journey("Tunnel").is_none());
    }

    #[test]
    fn nothing_works_without_a_map() {
        let mut state = GameState::new("Somewhere");
        assert_eq!(state.move_player("Anywhere", None), MoveOutcome::Rejected);
        assert_eq!(state.add_hint("Anywhere"), None);
    }

    #[test]
    fn the_map_is_capped() {
        let mut state = world();
        for i in 0..MAX_LOCATIONS {
            state.add_hint(&format!("Place {i}"));
        }
        assert_eq!(state.locations.len(), MAX_LOCATIONS);
        assert_eq!(state.add_hint("One too many"), None);
    }

    #[test]
    fn npcs_are_present_where_they_live_and_companions_come_along() {
        let mut state = world();
        state.characters.push(npc("Rue", Some("Cave Entrance")));
        state.characters.push(npc("Mira", Some("Cave Entrance")));
        state.characters.push(npc("Garrick", Some("Tunnel")));
        state.characters.push(npc("Drifter", None));
        assert!(state.set_follows("Mira", true));

        let names = |s: &GameState| -> Vec<String> {
            s.characters_here().iter().map(|c| c.name.clone()).collect()
        };
        assert_eq!(names(&state), vec!["Rue", "Mira", "Drifter"]);

        state.move_player("Tunnel", None);
        // Mira follows; Rue stays behind; Garrick is here; unplaced Drifter
        // is treated as present everywhere.
        assert_eq!(names(&state), vec!["Mira", "Garrick", "Drifter"]);
        assert_eq!(
            state.characters.iter().find(|c| c.name == "Mira").unwrap().location.as_deref(),
            Some("Tunnel")
        );
    }

    #[test]
    fn joining_the_party_requires_being_with_the_player() {
        let mut state = world();
        state.characters.push(npc("Garrick", Some("Tunnel")));

        assert!(!state.set_follows("Garrick", true));
        assert!(!state.set_follows("Nobody", true));
        assert!(!state.set_follows("Garrick", false)); // not in the party
    }

    #[test]
    fn a_companion_told_to_stay_is_left_where_the_player_is() {
        let mut state = world();
        state.characters.push(npc("Mira", Some("Cave Entrance")));
        state.set_follows("Mira", true);
        state.move_player("Tunnel", None);

        assert!(state.set_follows("Mira", false));
        state.move_player("Cave Entrance", None);

        let mira = state.characters.iter().find(|c| c.name == "Mira").unwrap();
        assert!(!mira.follows_player);
        assert_eq!(mira.location.as_deref(), Some("Tunnel"));
        assert!(state.characters_here().is_empty());
    }

    fn take_turns(state: &mut GameState, n: usize) {
        for _ in 0..n {
            state.push_event(StoryEvent::PlayerInput { text: "wait".to_string() });
            state.advance_patrols();
        }
    }

    #[test]
    fn patrolling_npcs_step_along_their_route_every_few_turns() {
        let mut state = world();
        let mut rue = npc("Rue", Some("Tunnel"));
        rue.patrol = vec!["Tunnel".to_string(), "Cavern".to_string()];
        state.characters.push(rue);

        take_turns(&mut state, PATROL_PERIOD - 1);
        assert_eq!(state.characters[1].location.as_deref(), Some("Tunnel"));
        take_turns(&mut state, 1);
        assert_eq!(state.characters[1].location.as_deref(), Some("Cavern"));
        take_turns(&mut state, PATROL_PERIOD);
        assert_eq!(state.characters[1].location.as_deref(), Some("Tunnel"));
    }

    #[test]
    fn an_empty_patrol_means_static() {
        let mut state = world();
        state.characters.push(npc("Garrick", Some("Tunnel")));

        take_turns(&mut state, PATROL_PERIOD * 3);

        assert_eq!(state.characters[1].location.as_deref(), Some("Tunnel"));
    }

    #[test]
    fn patrollers_do_not_leave_the_player_mid_scene_or_abandon_the_party() {
        let mut state = world();
        let mut rue = npc("Rue", Some("Cave Entrance"));
        rue.patrol = vec!["Cave Entrance".to_string(), "Tunnel".to_string()];
        let mut mira = npc("Mira", Some("Cave Entrance"));
        mira.patrol = vec!["Cave Entrance".to_string(), "Tunnel".to_string()];
        state.characters.push(rue);
        state.characters.push(mira);
        state.set_follows("Mira", true);

        take_turns(&mut state, PATROL_PERIOD * 2);

        assert_eq!(state.characters[1].location.as_deref(), Some("Cave Entrance"));
        assert_eq!(state.characters[2].location.as_deref(), Some("Cave Entrance"));
    }

    #[test]
    fn no_map_no_patrols() {
        let mut state = GameState::new("Somewhere");
        let mut rue = npc("Rue", Some("Tunnel"));
        rue.patrol = vec!["Cavern".to_string()];
        state.characters.push(rue);

        take_turns(&mut state, PATROL_PERIOD);

        assert_eq!(state.characters[0].location.as_deref(), Some("Tunnel"));
    }
}
