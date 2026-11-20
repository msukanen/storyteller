//! A minimal interactive CLI for playing a storyteller session.
//!
//! Usage:
//!   cargo run --release --bin storyteller
//!   cargo run --release --bin storyteller -- --model models/other.gguf
//!   cargo run --release --bin storyteller -- --load save.json
//!   cargo run --release --bin storyteller -- --name Aria
//!   cargo run --release --bin storyteller -- --scenario scenarios/ember_hills.toml
//!   cargo run --release --bin storyteller -- --ctx 8192 --history 40
//!   cargo run --release --bin storyteller -- --helper models/qwen25-3b-q4km.gguf
//!
//! `--scenario` and `--name` only apply to a fresh session; `--load` restores
//! the saved state as-is.
//!
//! `--ctx` sets the model's context window in tokens (default 4096; the memory
//! it takes on the GPU grows with it). `--history` sets how many recent story
//! events the narrator is shown (default 40); the oldest are dropped whenever
//! a prompt would not fit the context, so a large value is safe. At the default
//! 4096-token context that is about 10 turns of memory; `--ctx 8192` roughly
//! doubles it.
//!
//! `--helper` loads a second, smaller model for the structured passes (what
//! changed after each turn), leaving the big one for narration; `--helper-ctx`
//! sets its context (default 2048) and `--helper-referee` also gives it the
//! pre-narration referee pass.
//!
//! In-session commands (typed instead of a player action):
//!   /save [path]        save the session (default: save.json)
//!   /name <new name>    rename your character (only before your first action)
//!   /desc <new desc>    rewrite your character's description (same limit)
//!   /gender <gender>    set your character's gender (same limit); also sets
//!                       pronouns until you use /pronouns yourself
//!   /pronouns <p/p>     set pronouns, e.g. she/her (same limit)
//!   /me                 show your character: name, description, gender, stats
//!   /inv                show what you're carrying and what's in the scene
//!   /where, /map        show your location, nearby places and who is with you
//!   /quit, /exit        leave
//!   /help               show this list

use std::io::{self, Write};

use storyteller_core::{
    AppliedChanges, Character, LlamaCppGenerator, Result, Scenario, SplitGenerator, StoryGenerator,
    StorySession,
};

/// The session type the CLI plays: the generator is chosen at runtime (one
/// model, or a narrator plus a helper model).
type Session = StorySession<Box<dyn StoryGenerator>>;

/// Context window for the helper model: its prompts are short (the
/// extraction pass peaks around 1.5k tokens), and a smaller window costs
/// less VRAM next to the main model.
const DEFAULT_HELPER_CTX_SIZE: u32 = 2048;

const DEFAULT_MODEL_PATH: &str = "models/model.gguf";
const DEFAULT_CTX_SIZE: u32 = 4096;
const DEFAULT_SAVE_PATH: &str = "save.json";
/// Column width narration is wrapped to before printing. Fixed rather than
/// read from the actual terminal size - detecting that reliably needs a
/// dependency (e.g. `terminal_size`) for not much payoff in a "simple CLI",
/// and 80 columns is a safe width almost any terminal can show unwrapped.
const NARRATION_WRAP_WIDTH: usize = 80;

struct Args {
    model_path: String,
    load_path: Option<String>,
    scenario_path: Option<String>,
    name: Option<String>,
    ctx_size: u32,
    history_events: Option<usize>,
    helper_path: Option<String>,
    helper_ctx_size: u32,
    helper_referees: bool,
}

fn parse_args() -> Args {
    let mut model_path = DEFAULT_MODEL_PATH.to_string();
    let mut load_path = None;
    let mut scenario_path = None;
    let mut name = None;
    let mut ctx_size = DEFAULT_CTX_SIZE;
    let mut history_events = None;
    let mut helper_path = None;
    let mut helper_ctx_size = DEFAULT_HELPER_CTX_SIZE;
    let mut helper_referees = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model_path = args.next().unwrap_or(model_path),
            "--load" => load_path = args.next(),
            "--scenario" => scenario_path = args.next(),
            "--name" => name = args.next(),
            "--ctx" => ctx_size = args.next().and_then(|v| v.parse().ok()).unwrap_or(ctx_size),
            "--history" => history_events = args.next().and_then(|v| v.parse().ok()),
            "--helper" => helper_path = args.next(),
            "--helper-ctx" => {
                helper_ctx_size = args.next().and_then(|v| v.parse().ok()).unwrap_or(helper_ctx_size)
            }
            "--helper-referee" => helper_referees = true,
            other => eprintln!("(ignoring unrecognized argument: {other})"),
        }
    }

    Args {
        model_path,
        load_path,
        scenario_path,
        name,
        ctx_size,
        history_events,
        helper_path,
        helper_ctx_size,
        helper_referees,
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = parse_args();

    // llama.cpp/ggml write a lot of diagnostics straight to stderr (model
    // metadata, per-layer placement, CUDA graph chatter) that would drown
    // out the story. Silence them unless `STORYTELLER_LLAMA_LOG` is set,
    // which is handy for checking GPU offload. Must come before the model
    // load; it lives here rather than in the library so other frontends
    // and examples keep the logs.
    if std::env::var_os("STORYTELLER_LLAMA_LOG").is_none() {
        llama_cpp_2::send_logs_to_tracing(
            llama_cpp_2::LogOptions::default().with_logs_enabled(false),
        );
    }

    println!("Loading model from {}...", args.model_path);
    let mut narrator = LlamaCppGenerator::load(&args.model_path, args.ctx_size)?;
    if let Some(events) = args.history_events {
        narrator.history_events = events;
    }
    let generator: Box<dyn StoryGenerator> = match &args.helper_path {
        Some(helper_path) => {
            println!("Loading helper model from {helper_path}...");
            let helper = LlamaCppGenerator::load(helper_path, args.helper_ctx_size)?;
            Box::new(SplitGenerator {
                narrator,
                helper,
                helper_referees: args.helper_referees,
            })
        }
        None => Box::new(narrator),
    };

    let mut session = match &args.load_path {
        Some(load_path) => {
            println!("Resuming session from {load_path}...");
            StorySession::load_from_file(load_path, generator)?
        }
        None => {
            let mut scenario = match &args.scenario_path {
                Some(path) => {
                    println!("Loading scenario from {path}...");
                    Scenario::from_file(path)?
                }
                None => Scenario::default(),
            };
            // `--name` overrides whatever name the scenario gave the player.
            if let Some(name) = args.name {
                scenario.player.name = name;
            }
            // `into_session` marks the scenario's player via
            // `Character::player`, so "you" resolves to them in narration.
            scenario.into_session(generator)
        }
    };

    println!("\n=== {} ===\n", session.state().scene);
    println!("Type what you do or say. /help for commands.\n");

    // Set once the player issues `/pronouns`; until then `/gender` derives them.
    let mut pronouns_explicit = false;

    let stdin = io::stdin();
    loop {
        print!("> ");
        io::stdout().flush()?;

        let mut input = String::new();
        // read_line returns 0 at EOF (e.g. piped input ran dry, or Ctrl+D) -
        // treat that the same as an explicit /quit rather than looping forever.
        if stdin.read_line(&mut input)? == 0 {
            break;
        }
        let input = input.trim();
        if input.is_empty() {
            continue;
        }

        if let Some(command) = input.strip_prefix('/') {
            // Split into the command word and everything after it, rather
            // than `split_whitespace` - `/desc` and `/name` take free-form
            // text that may itself contain spaces.
            let (cmd, rest) = command
                .split_once(char::is_whitespace)
                .unwrap_or((command, ""));
            let rest = rest.trim();

            let Some(command) = Command::parse(cmd) else {
                println!("Unknown command - /help for a list.");
                continue;
            };
            match command {
                Command::Quit => break,
                Command::Help => print_help(),
                Command::Inventory => print_inventory(&session),
                Command::Me => print_me(&session),
                Command::Where => print_where(&session),
                Command::Save => {
                    let path = if rest.is_empty() { DEFAULT_SAVE_PATH } else { rest };
                    session.save_to_file(path)?;
                    println!("(saved to {path})");
                }
                Command::Name => {
                    set_player_field(&mut session, command, "name", rest, |player, value| {
                        player.name = value.to_string();
                    })
                }
                Command::Desc => {
                    set_player_field(&mut session, command, "description", rest, |player, value| {
                        player.description = value.to_string();
                    })
                }
                Command::Gender => {
                    // Until the player sets pronouns themselves, keep them in
                    // step with the gender.
                    let derive = !pronouns_explicit;
                    set_player_field(&mut session, command, "gender", rest, |player, value| {
                        player.attributes.insert("gender".to_string(), value.to_string());
                        if derive {
                            let pronouns = derive_pronouns(value);
                            player.attributes.insert("pronouns".to_string(), pronouns.to_string());
                            println!("(pronouns set to {pronouns} - /pronouns to change)");
                        }
                    })
                }
                Command::Pronouns => {
                    set_player_field(&mut session, command, "pronouns", rest, |player, value| {
                        player.attributes.insert("pronouns".to_string(), value.to_string());
                        pronouns_explicit = true;
                    })
                }
            }
            continue;
        }

        match session.act_detailed(input) {
            Ok(turn) => {
                println!("\n{}\n", wrap_text(&turn.narration, NARRATION_WRAP_WIDTH));
                print_changes(&turn.changes);
                // The narration is fine either way; this only means this
                // turn's inventory updates were skipped.
                if let Some(e) = &turn.extraction_error {
                    eprintln!("(couldn't update items this turn: {e})");
                }
                // Likewise: the action was narrated, just without a stat
                // check. (The check's own result stays hidden - the story
                // conveys success or failure.)
                if let Some(e) = &turn.check_error {
                    eprintln!("(couldn't referee this action: {e})");
                }
            }
            // A single failed generation shouldn't kill the whole session -
            // print the error and let the player try again.
            Err(e) => eprintln!("(generation failed: {e})"),
        }
    }

    Ok(())
}

/// Best-effort pronouns for a free-form gender. Matches whole words (so
/// "female" isn't read as "male"); anything unrecognised, non-binary, or
/// mixed falls back to they/them.
fn derive_pronouns(gender: &str) -> &'static str {
    let lower = gender.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let has = |set: &[&str]| words.iter().any(|w| set.contains(w));
    let female = has(&["female", "woman", "girl", "f", "she", "lady"]);
    let male = has(&["male", "man", "boy", "m", "he", "gentleman"]);
    match (female, male) {
        (true, false) => "she/her",
        (false, true) => "he/him",
        _ => "they/them",
    }
}

/// Every slash command. The set is closed, so it's an enum parsed once at the
/// edge; the free-form field labels shown to the player stay plain strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Quit,
    Help,
    Inventory,
    Me,
    Where,
    Save,
    Name,
    Desc,
    Gender,
    Pronouns,
}

impl Command {
    /// Maps what the player typed after `/` (aliases included) to a command.
    fn parse(word: &str) -> Option<Self> {
        Some(match word {
            "quit" | "exit" => Self::Quit,
            "help" => Self::Help,
            "inv" | "inventory" | "i" => Self::Inventory,
            "me" | "character" | "char" | "status" => Self::Me,
            "where" | "map" | "w" => Self::Where,
            "save" => Self::Save,
            "name" => Self::Name,
            "desc" => Self::Desc,
            "gender" => Self::Gender,
            "pronouns" => Self::Pronouns,
            _ => return None,
        })
    }

    /// The canonical word, as shown in usage messages.
    fn word(self) -> &'static str {
        match self {
            Self::Quit => "quit",
            Self::Help => "help",
            Self::Inventory => "inv",
            Self::Me => "me",
            Self::Where => "where",
            Self::Save => "save",
            Self::Name => "name",
            Self::Desc => "desc",
            Self::Gender => "gender",
            Self::Pronouns => "pronouns",
        }
    }
}

/// Backs `/name` and `/desc`: both let the player edit their own character
/// up until they've actually done something with it, at which point letting
/// them silently rewrite who they are mid-story would be confusing (and
/// would desync from whatever the model already narrated about them). After
/// that point, they'd need to start a fresh session (or hand-edit a save)
/// instead.
fn set_player_field(
    session: &mut Session,
    command: Command,
    field_name: &str,
    value: &str,
    apply: impl FnOnce(&mut Character, &str),
) {
    if !session.history().is_empty() {
        println!("(too late to change your {field_name} - you've already taken your first action)");
        return;
    }
    if value.is_empty() {
        println!("(usage: /{} <new {field_name}>)", command.word());
        return;
    }
    match session.state_mut().player_character_mut() {
        Some(player) => {
            apply(player, value);
            println!("({field_name} updated)");
        }
        None => println!("(no player character to update)"),
    }
}

/// Greedy word-wrap: rebuilds each line so words break only at whitespace,
/// never mid-word, while leaving the text's own line breaks (paragraph
/// breaks, blank lines) exactly where they were. `println!`ing narration
/// unwrapped just lets the terminal hard-wrap at the screen edge, which
/// chops words in half wherever a line happens to end - this re-flows each
/// paragraph to `width` columns instead.
fn wrap_text(text: &str, width: usize) -> String {
    let mut wrapped = String::new();

    for (i, paragraph) in text.split('\n').enumerate() {
        if i > 0 {
            wrapped.push('\n');
        }

        let mut line_len = 0;
        for (j, word) in paragraph.split_whitespace().enumerate() {
            let word_len = word.chars().count();
            if j > 0 {
                if line_len + 1 + word_len > width {
                    wrapped.push('\n');
                    line_len = 0;
                } else {
                    wrapped.push(' ');
                    line_len += 1;
                }
            }
            wrapped.push_str(word);
            line_len += word_len;
        }
    }

    wrapped
}

/// One short line per inventory change after a turn: `(+ wall torch)` for
/// something picked up, `(- arrow)` for something lost. Making changes
/// visible matters because the item tracking is a model's reading of the
/// narration - when it misses or invents something, you should see it.
fn print_changes(changes: &AppliedChanges) {
    let mut any = false;
    for item in &changes.gained {
        println!("(+ {item})");
        any = true;
    }
    for item in &changes.lost {
        println!("(- {item})");
        any = true;
    }
    if let Some(place) = &changes.moved_to {
        println!("(-> {place})");
        any = true;
    }
    for place in &changes.hinted {
        println!("(heard of: {place})");
        any = true;
    }
    for who in &changes.introduced {
        println!("(someone appears: {who})");
        any = true;
    }
    for who in &changes.departed {
        println!("(gone: {who})");
        any = true;
    }
    for who in &changes.joined {
        println!("(+ party: {who})");
        any = true;
    }
    for who in &changes.left {
        println!("(- party: {who})");
        any = true;
    }
    if any {
        println!();
    }
}

fn print_where(session: &Session) {
    let state = session.state();
    let Some(here) = state.current_location() else {
        println!("\n(this scenario doesn't track places)\n");
        return;
    };
    println!("\nYou are at: {}", here.name);
    if !here.description.trim().is_empty() {
        println!("{}", here.description.trim());
    }
    let exits: Vec<String> = here
        .exits
        .iter()
        .map(|name| match state.find_location(name) {
            Some(i) if state.locations[i].is_hint() && !state.locations[i].visited => {
                format!("{name} (heard of)")
            }
            _ => name.clone(),
        })
        .collect();
    println!(
        "Nearby: {}",
        if exits.is_empty() { "nowhere known".to_string() } else { exits.join(", ") }
    );
    let here_chars: Vec<String> = state
        .characters_here()
        .iter()
        .map(|c| {
            if c.follows_player {
                format!("{} (party)", c.name)
            } else {
                c.name.clone()
            }
        })
        .collect();
    println!(
        "With you: {}\n",
        if here_chars.is_empty() { "no one".to_string() } else { here_chars.join(", ") }
    );
}

fn print_inventory(session: &Session) {
    let state = session.state();
    let carrying = match state.player_character() {
        Some(player) if !player.inventory.is_empty() => player.inventory.join(", "),
        _ => "nothing".to_string(),
    };
    let in_scene = if state.scene_objects.is_empty() {
        "nothing noted".to_string()
    } else {
        state.scene_objects.join(", ")
    };
    println!("\nCarrying: {carrying}\nIn the scene: {in_scene}\n");
}

/// `/me`: the player character as the story sees it. Gender and pronouns
/// are shown as "not set" rather than hidden, so it's clear what the model
/// is (not) being told; traits, stats and any other attributes only appear
/// when there are some.
fn print_me(session: &Session) {
    let Some(player) = session.state().player_character() else {
        println!("(no player character)");
        return;
    };
    let attr = |key: &str| {
        player
            .attributes
            .get(key)
            .map(String::as_str)
            .unwrap_or("not set")
    };
    println!("\nName:        {}", player.name);
    println!("Description: {}", player.description);
    println!("Gender:      {}", attr("gender"));
    println!("Pronouns:    {}", attr("pronouns"));
    if !player.traits.is_empty() {
        println!("Traits:      {}", player.traits.join(", "));
    }
    let mut others: Vec<_> = player
        .attributes
        .iter()
        .filter(|(key, _)| !matches!(key.as_str(), "gender" | "pronouns"))
        .map(|(key, value)| format!("{key}: {value}"))
        .collect();
    others.sort();
    if !others.is_empty() {
        println!("Other:       {}", others.join(", "));
    }
    let mut stats: Vec<_> = player
        .stats
        .iter()
        .map(|(key, value)| format!("{key} {value}"))
        .collect();
    stats.sort();
    if !stats.is_empty() {
        println!("Stats:       {}", stats.join(", "));
    }
    println!();
}

fn print_help() {
    let text = format!(
        r#"
Commands:
  /save [path]       save the session (default: {DEFAULT_SAVE_PATH})
  /name <new name>   rename your character (only before your first action)
  /desc <new desc>   rewrite your character's description (same limit)
  /gender <gender>   set your character's gender (same limit); also sets
                     pronouns until you use /pronouns yourself
  /pronouns <p/p>    set pronouns, e.g. she/her (same limit)
  /me                show your character: name, description, gender, stats
  /inv               show what you're carrying and what's in the scene
  /where, /map       show your location, nearby places and who is with you
  /quit, /exit       leave
  /help              show this list
    "#
    );
    println!("{}\n", text.trim_end());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_pronouns_from_gender() {
        assert_eq!(derive_pronouns("female"), "she/her");
        assert_eq!(derive_pronouns("Woman"), "she/her");
        assert_eq!(derive_pronouns("male"), "he/him");
        assert_eq!(derive_pronouns("trans man"), "he/him");
        assert_eq!(derive_pronouns("non-binary"), "they/them");
        assert_eq!(derive_pronouns("genderfluid"), "they/them");
        assert_eq!(derive_pronouns("male and female"), "they/them");
    }

    #[test]
    fn parses_commands_and_aliases() {
        assert_eq!(Command::parse("exit"), Some(Command::Quit));
        assert_eq!(Command::parse("i"), Some(Command::Inventory));
        assert_eq!(Command::parse("map"), Some(Command::Where));
        assert_eq!(Command::parse("nonsense"), None);
        // The canonical word always parses back to the same command.
        for c in [
            Command::Quit,
            Command::Help,
            Command::Inventory,
            Command::Me,
            Command::Where,
            Command::Save,
            Command::Name,
            Command::Desc,
            Command::Gender,
            Command::Pronouns,
        ] {
            assert_eq!(Command::parse(c.word()), Some(c));
        }
    }

    #[test]
    fn wraps_without_ever_splitting_a_word() {
        let text = "The torchlight flickers across damp stone as you creep deeper into the cave.";
        let wrapped = wrap_text(text, 20);

        for line in wrapped.lines() {
            assert!(
                line.chars().count() <= 20,
                "line exceeded width: {line:?}"
            );
        }
        // Re-joining with spaces should reproduce the original words, in
        // order - i.e. wrapping only inserted line breaks, never touched
        // the words themselves.
        let rejoined: Vec<&str> = wrapped.split_whitespace().collect();
        let original: Vec<&str> = text.split_whitespace().collect();
        assert_eq!(rejoined, original);
    }

    #[test]
    fn preserves_paragraph_breaks() {
        let text = "First paragraph here.\n\nSecond paragraph, right after a blank line.";
        let wrapped = wrap_text(text, 80);

        assert!(wrapped.contains("First paragraph here.\n\nSecond paragraph"));
    }

    #[test]
    fn leaves_a_word_longer_than_the_width_intact() {
        // A single word that can't fit even alone on a line is left as-is
        // rather than being torn apart - the whole point is to never split
        // mid-word.
        let wrapped = wrap_text("supercalifragilisticexpialidocious", 10);
        assert_eq!(wrapped, "supercalifragilisticexpialidocious");
    }
}
