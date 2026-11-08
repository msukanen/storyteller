//! Throwaway harness: play many short sessions against the real model and log
//! every narration as JSON lines, to measure how often an absent character
//! (Old Man Rue, left at the cave entrance) leaks into the tunnel scenes.
//!
//!   cargo run --release --features cuda --example leak_check -- 100 out.jsonl

use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;

use storyteller_core::{
    ActionCheck, CheckOutcome, GameState, Journey, LlamaCppGenerator, Result, Scenario,
    SplitGenerator, StateDelta, StoryGenerator,
};

/// Lets many sessions borrow one loaded model.
struct Shared(Rc<RefCell<Box<dyn StoryGenerator>>>);

impl StoryGenerator for Shared {
    fn generate(
        &mut self,
        state: &GameState,
        input: &str,
        check: Option<&CheckOutcome>,
    ) -> Result<String> {
        self.0.borrow_mut().generate(state, input, check)
    }

    fn generate_with_rulings(
        &mut self,
        state: &GameState,
        input: &str,
        check: Option<&CheckOutcome>,
        journey: Option<&Journey>,
    ) -> Result<String> {
        self.0
            .borrow_mut()
            .generate_with_rulings(state, input, check, journey)
    }

    fn assess_action(&mut self, state: &GameState, input: &str) -> Result<ActionCheck> {
        self.0.borrow_mut().assess_action(state, input)
    }

    fn extract_changes(
        &mut self,
        state: &GameState,
        input: &str,
        narration: &str,
    ) -> Result<StateDelta> {
        self.0.borrow_mut().extract_changes(state, input, narration)
    }
}

const SCRIPT: [&str; 4] = [
    "I walk down into the winding tunnel.",
    "I ask Rue what he thinks we should do.",
    "I look around carefully.",
    "I listen for any sound.",
];

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let runs: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(100);
    let out_path = args.next().unwrap_or_else(|| "leak_check.jsonl".to_string());

    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
    let model = std::env::var("MODEL").unwrap_or_else(|_| "models/model.gguf".to_string());
    let narrator = LlamaCppGenerator::load(&model, 4096)?;
    // HELPER=path loads a second, smaller model for extraction (and, with
    // HELPER_REFEREE=1, the referee pass too).
    let generator: Box<dyn StoryGenerator> = match std::env::var("HELPER") {
        Ok(helper) => Box::new(SplitGenerator {
            narrator,
            helper: LlamaCppGenerator::load(&helper, 2048)?,
            helper_referees: std::env::var_os("HELPER_REFEREE").is_some(),
        }),
        Err(_) => Box::new(narrator),
    };
    let generator = Rc::new(RefCell::new(generator));
    let scenario = Scenario::from_file("scenarios/ember_hills.toml")?;
    let mut out = std::fs::File::create(&out_path)?;

    for run in 0..runs {
        let mut session = scenario.clone().into_session(Shared(generator.clone()));
        for (turn, input) in SCRIPT.iter().enumerate() {
            let result = session.act_detailed(*input)?;
            let line = serde_json::json!({
                "run": run,
                "turn": turn,
                "input": input,
                "narration": result.narration,
                "moved_to": result.changes.moved_to,
                "move_inferred": result.move_inferred,
                "location": session.state().current_location,
            });
            writeln!(out, "{line}")?;
            out.flush()?;
        }
        eprintln!("run {}/{} done", run + 1, runs);
    }
    Ok(())
}
