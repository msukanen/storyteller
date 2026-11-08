//! Re-run captured extraction inputs (see `extract_capture`) through another
//! model and log both deltas side by side, with timing.
//!
//!   MODEL=small.gguf extract_replay snapshots.jsonl replay.jsonl

use std::io::Write;

use storyteller_core::{GameState, LlamaCppGenerator, Result, StateDelta, StoryGenerator};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let input = args.next().expect("snapshots.jsonl");
    let out_path = args.next().unwrap_or_else(|| "replay.jsonl".to_string());
    let ctx: u32 = std::env::var("CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);

    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
    let model = std::env::var("MODEL").expect("MODEL=path to the model to test");
    let mut generator = LlamaCppGenerator::load(&model, ctx)?;
    let mut out = std::fs::File::create(&out_path)?;

    let text = std::fs::read_to_string(&input)?;
    let total = text.lines().count();
    for (n, line) in text.lines().enumerate() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        let state: GameState = serde_json::from_value(row["state"].clone()).unwrap();
        let reference: StateDelta = serde_json::from_value(row["delta"].clone()).unwrap();
        let started = std::time::Instant::now();
        let delta = generator.extract_changes(
            &state,
            row["input"].as_str().unwrap(),
            row["narration"].as_str().unwrap(),
        )?;
        let ms = started.elapsed().as_millis();
        let line = serde_json::json!({
            "run": row["run"],
            "call": row["call"],
            "input": row["input"],
            "reference": reference,
            "candidate": delta,
            "reference_ms": row["ms"],
            "candidate_ms": ms,
            "location": state.current_location,
        });
        writeln!(out, "{line}")?;
        out.flush()?;
        if n % 25 == 0 {
            eprintln!("{n}/{total}");
        }
    }
    Ok(())
}
