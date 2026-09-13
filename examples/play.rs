//! Minimal end-to-end smoke test using `StorySession`, the transport-agnostic
//! API layer: build a session, feed it player input via `act`, get narration
//! text back. No manual `GameState`/`StoryEvent` bookkeeping required - that
//! now lives inside `StorySession` itself.
//!
//! Runs against `MockGenerator` by default so it works with zero setup.
//! Once you've got a `.gguf` model, swap the generator on the line marked
//! below to try it against a real model.

use storyteller_core::{Character, MockGenerator, StorySession};
#[allow(unused_imports)]
use storyteller_core::LlamaCppGenerator;

fn main() -> storyteller_core::Result<()> {
    // Swap this for a real model, e.g.:
      let mut session = StorySession::new(
          "A torchlit cave entrance deep in the Ember Hills",
          LlamaCppGenerator::load("models/model.gguf", 4096)?,
      );
    // let mut session = StorySession::new(
    //     "A torchlit cave entrance deep in the Ember Hills",
    //     MockGenerator,
    // );

    session.add_character(Character::new(
        "Kael",
        "A cautious ranger, low on arrows, more curious than brave",
    ));

    let inputs = [
        "I peer into the darkness and listen for movement.",
        "I light a torch and step inside, sword drawn.",
    ];

    for input in inputs {
        let narration = session.act(input)?;
        println!("Player: {input}");
        println!("Narrator: {narration}\n");
    }

    // The session's state (scene, characters, flags, history) can be saved
    // and resumed independently of the generator, e.g.:
    //   let saved = session.to_json()?;
    //   std::fs::write("save.json", saved)?;
    //   ...later...
    //   let state = StorySession::<MockGenerator>::state_from_json(&std::fs::read_to_string("save.json")?)?;
    //   let mut session = StorySession::from_state(state, MockGenerator);

    Ok(())
}
