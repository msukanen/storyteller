//! Memory probe: does the narrator remember a fact told early in a session
//! once it has scrolled out of a short history window? Tells Rue a fact in
//! turn 0, plays filler turns, then asks him to recall it - and logs whether
//! the answer contains the fact, plus per-turn timing.
//!
//!   CTX=8192 HISTORY=40 MODEL=... recall_probe 10 out.jsonl

use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;
use std::time::Instant;

use storyteller_core::{
    ActionCheck, CheckOutcome, GameState, Journey, LlamaCppGenerator, Result, Scenario,
    StateDelta, StoryGenerator,
};

/// Lets many sessions borrow one loaded model.
struct Shared(Rc<RefCell<LlamaCppGenerator>>);

impl StoryGenerator for Shared {
    fn generate(&mut self, s: &GameState, i: &str, c: Option<&CheckOutcome>) -> Result<String> {
        self.0.borrow_mut().generate(s, i, c)
    }
    fn generate_with_rulings(
        &mut self,
        s: &GameState,
        i: &str,
        c: Option<&CheckOutcome>,
        j: Option<&Journey>,
    ) -> Result<String> {
        self.0.borrow_mut().generate_with_rulings(s, i, c, j)
    }
    fn assess_action(&mut self, s: &GameState, i: &str) -> Result<ActionCheck> {
        self.0.borrow_mut().assess_action(s, i)
    }
    fn extract_changes(&mut self, s: &GameState, i: &str, n: &str) -> Result<StateDelta> {
        self.0.borrow_mut().extract_changes(s, i, n)
    }
}

const SCRIPT: [&str; 11] = [
    "I tell Rue that my younger sister is named Maren and that she lives in the village of Tolle.",
    "I look at the wall torches.",
    "I check my arrows.",
    "I listen to the wind.",
    "I examine the cave mouth.",
    "I stretch and look out at the hills.",
    "I sharpen my knife.",
    "I study the sky.",
    "I count my arrows again.",
    "I take a sip of water.",
    "Rue, do you remember my sister's name and the village she lives in?",
];

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let runs: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(10);
    let out_path = args.next().unwrap_or_else(|| "recall_probe.jsonl".to_string());
    let ctx: u32 = std::env::var("CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let history: Option<usize> = std::env::var("HISTORY").ok().and_then(|v| v.parse().ok());

    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
    let model = std::env::var("MODEL").unwrap_or_else(|_| "models/model.gguf".to_string());
    let mut generator = LlamaCppGenerator::load(&model, ctx)?;
    if let Some(events) = history {
        generator.history_events = events;
    }
    let generator = Rc::new(RefCell::new(generator));
    let scenario = Scenario::from_file("scenarios/ember_hills.toml")?;
    let mut out = std::fs::File::create(&out_path)?;

    for run in 0..runs {
        let mut session = scenario.clone().into_session(Shared(generator.clone()));
        for (turn, input) in SCRIPT.iter().enumerate() {
            let started = Instant::now();
            let result = session.act_detailed(*input)?;
            let ms = started.elapsed().as_millis();
            let lower = result.narration.to_lowercase();
            let line = serde_json::json!({
                "run": run,
                "turn": turn,
                "ms": ms,
                "location": session.state().current_location,
                "name_recalled": lower.contains("maren"),
                "village_recalled": lower.contains("tolle"),
                "narration": result.narration,
            });
            writeln!(out, "{line}")?;
            out.flush()?;
        }
        eprintln!("run {}/{} done", run + 1, runs);
    }
    Ok(())
}
