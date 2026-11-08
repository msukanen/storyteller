//! Capture real extraction inputs for offline model comparison.
//!
//! Plays scripted sessions with the main model and, at every extraction
//! call, writes the exact game state, the player's input, the narration and
//! the delta the main model extracted as one JSON line. `extract_replay`
//! then re-runs the same inputs through a different (smaller) model.
//!
//!   MODEL=main.gguf extract_capture 12 snapshots.jsonl

use std::cell::{Cell, RefCell};
use std::io::Write;
use std::rc::Rc;

use storyteller_core::{
    ActionCheck, CheckOutcome, GameState, Journey, LlamaCppGenerator, Result, Scenario,
    StateDelta, StoryGenerator,
};

struct Capturing {
    inner: Rc<RefCell<LlamaCppGenerator>>,
    out: Rc<RefCell<std::fs::File>>,
    run: Rc<Cell<usize>>,
    calls: Rc<Cell<usize>>,
}

impl StoryGenerator for Capturing {
    fn generate(&mut self, s: &GameState, i: &str, c: Option<&CheckOutcome>) -> Result<String> {
        self.inner.borrow_mut().generate(s, i, c)
    }
    fn generate_with_rulings(
        &mut self,
        s: &GameState,
        i: &str,
        c: Option<&CheckOutcome>,
        j: Option<&Journey>,
    ) -> Result<String> {
        self.inner.borrow_mut().generate_with_rulings(s, i, c, j)
    }
    fn assess_action(&mut self, s: &GameState, i: &str) -> Result<ActionCheck> {
        self.inner.borrow_mut().assess_action(s, i)
    }
    fn extract_changes(&mut self, s: &GameState, i: &str, n: &str) -> Result<StateDelta> {
        let started = std::time::Instant::now();
        let delta = self.inner.borrow_mut().extract_changes(s, i, n)?;
        let ms = started.elapsed().as_millis();
        let line = serde_json::json!({
            "run": self.run.get(),
            "call": self.calls.get(),
            "state": s,
            "input": i,
            "narration": n,
            "delta": delta,
            "ms": ms,
        });
        self.calls.set(self.calls.get() + 1);
        let mut out = self.out.borrow_mut();
        writeln!(out, "{line}").unwrap();
        out.flush().unwrap();
        Ok(delta)
    }
}

/// Wanders the Ember Hills map and keeps inviting the narrator to introduce
/// people, objects and places.
const SCRIPT: [&str; 15] = [
    "I walk down into the winding tunnel.",
    "I search the shadows carefully.",
    "I listen for voices in the dark.",
    "I call out and ask who is there.",
    "I move deeper and examine what I find.",
    "I pick up anything useful lying around.",
    "I walk back to the cave entrance.",
    "I talk to Rue about what I found.",
    "I walk to Rue's Hut.",
    "I look around the hut and take what I can use.",
    "I ask anyone nearby about the old watchtower.",
    "I walk back to the cave entrance.",
    "I go back down the winding tunnel.",
    "I look for whoever I met here before.",
    "I wait quietly and watch.",
];

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let runs: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(12);
    let out_path = args.next().unwrap_or_else(|| "snapshots.jsonl".to_string());

    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
    let model = std::env::var("MODEL").unwrap_or_else(|_| "models/model.gguf".to_string());
    let generator = Rc::new(RefCell::new(LlamaCppGenerator::load(&model, 4096)?));
    let scenario = Scenario::from_file("scenarios/ember_hills.toml")?;
    let out = Rc::new(RefCell::new(std::fs::File::create(&out_path)?));
    let (run_cell, calls) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));

    for run in 0..runs {
        run_cell.set(run);
        let mut session = scenario.clone().into_session(Capturing {
            inner: generator.clone(),
            out: out.clone(),
            run: run_cell.clone(),
            calls: calls.clone(),
        });
        for input in SCRIPT {
            session.act_detailed(input)?;
        }
        eprintln!("run {}/{} done", run + 1, runs);
    }
    Ok(())
}
