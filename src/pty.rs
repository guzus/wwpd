//! PTY backend placeholder.
//!
//! Stage 2 will use `portable_pty` to run an interactive command while
//! capturing its transcript. The reference below keeps the dependency wired
//! and compile-checked until then.

/// Returns true when the PTY backend crate is linked into this build.
pub fn backend_available() -> bool {
    let _ = portable_pty::native_pty_system;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pty_backend_is_linked() {
        assert!(backend_available());
    }
}
