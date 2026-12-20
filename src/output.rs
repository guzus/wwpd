//! Broken-pipe-safe stdout helpers.

use std::io::Write;

use crate::error::AppError;

/// Write `text` to stdout, treating a closed pipe (`head`, etc.) as success.
pub fn write_stdout(text: &str) -> Result<(), AppError> {
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    match lock.write_all(text.as_bytes()).and_then(|_| lock.flush()) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(error) => Err(AppError::io("could not write to stdout", error)),
    }
}

/// Best-effort stdout write that ignores all I/O errors.
pub fn write_stdout_best_effort(text: &str) {
    let _ = write_stdout(text);
}

/// Write `text` followed by a newline to stdout.
pub fn writeln_stdout(text: &str) -> Result<(), AppError> {
    write_stdout(&format!("{text}\n"))
}
