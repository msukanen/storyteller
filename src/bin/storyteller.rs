//! A minimal interactive CLI for playing a storyteller session.
//!
//! Usage:
//!   cargo run --release --bin storyteller
//!   cargo run --release --bin storyteller -- --model models/other.gguf
//!   cargo run --release --bin storyteller -- --load save.json
//!
//! In-session commands (typed instead of a player action):
//!   /save [path]   save the session (default: save.json)
//!   /quit, /exit   leave
//!   /help          show this list

use std::io::{self, Write};

use storyteller_core::{Character, LlamaCppGenerator, Result, StorySession};

const DEFAULT_MODEL_PATH: &str = "models/model.gguf";
const DEFAULT_CTX_SIZE: u32 = 4096;
const DEFAULT_SAVE_PATH: &str = "save.json";

struct Args {
    model_path: String,
    load_path: Option<String>,
    name: Option<String>,
}

fn parse_args() -> Args {
    let mut model_path = DEFAULT_MODEL_PATH.to_string();
    let mut load_path = None;
    let mut name = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model_path = args.next().unwrap_or(model_path),
            "--load" => load_path = args.next(),
            "--name" => name = args.next(),
            other => eprintln!("(ignoring unrecognized argument: {other})"),
        }
    }

    Args {
        model_path,
        load_path,
        name,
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

    println!("Loading model from {}...", args.model_path);
    let generator = LlamaCppGenerator::load(&args.model_path, DEFAULT_CTX_SIZE)?;

    let mut session = match &args.load_path {
        Some(load_path) => {
            println!("Resuming session from {load_path}...");
            StorySession::load_from_file(load_path, generator)?
        }
        None => {
            let mut session = StorySession::new(
                "A torchlit cave entrance deep in the Ember Hills",
                generator,
            );
            // `Character::player` marks Kael as who "you" refers to in
            // narration. Plain `Character::new` builds an NPC instead -
            // that's why earlier runs had the model treat Kael as a
            // bystander rather than the character the player controls.
            session.add_character(Character::player(
                args.name.unwrap_or_else("Kael".to_string()),
                "A cautious ranger, low on arrows, more curious than brave",
            ));
            session
        }
    };

    println!("\n=== {} ===\n", session.state().scene);
    println!("Type what you do or say. /help for commands.\n");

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
            match command.split_whitespace().collect::<Vec<_>>().as_slice() {
                ["quit"] | ["exit"] => break,
                ["help"] => print_help(),
                ["save"] => {
                    session.save_to_file(DEFAULT_SAVE_PATH)?;
                    println!("(saved to {DEFAULT_SAVE_PATH})");
                }
                ["save", path] => {
                    session.save_to_file(path)?;
                    println!("(saved to {path})");
                }
                _ => println!("Unknown command - /help for a list."),
            }
            continue;
        }

        match session.act(input) {
            Ok(narration) => println!("\n{narration}\n"),
            // A single failed generation shouldn't kill the whole session -
            // print the error and let the player try again.
            Err(e) => eprintln!("(generation failed: {e})"),
        }
    }

    Ok(())
}

fn print_help() {
    println!(
        "\nCommands:\n  \
         /save [path]   save the session (default: {DEFAULT_SAVE_PATH})\n  \
         /quit, /exit   leave\n  \
         /help          show this list\n"
    );
}
