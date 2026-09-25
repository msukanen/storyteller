use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoryError {
    #[error("failed to load model from {path}: {source}")]
    ModelLoad {
        path: String,
        #[source]
        source: anyhow::Error,
    },

    #[error("inference failed: {0}")]
    Inference(String),

    #[error("prompt construction failed: {0}")]
    Prompt(String),

    #[error("serialization failed: {0}")]
    Serialization(String),

    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, StoryError>;
