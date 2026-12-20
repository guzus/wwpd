//! PTY backend helpers: spawning an interactive child in a real pseudo
//! terminal, raw-mode restoration, key encoding, and ANSI stripping.

use std::io::{Read, Write};
use std::sync::Once;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use portable_pty::{native_pty_system, Child, CommandBuilder, MasterPty, PtySize};

use crate::error::AppError;

/// Returns true when the PTY backend crate is linked into this build.
pub fn backend_available() -> bool {
    let _ = native_pty_system;
    true
}

/// A spawned child together with the handles needed to drive its PTY.
pub struct SpawnedPty {
    pub master: Box<dyn MasterPty + Send>,
    pub writer: Box<dyn Write + Send>,
    pub reader: Box<dyn Read + Send>,
    pub child: Box<dyn Child + Send + Sync>,
}

/// Query the current terminal size, falling back to 80x24.
pub fn current_pty_size() -> PtySize {
    match crossterm::terminal::size() {
        Ok((cols, rows)) if cols > 0 && rows > 0 => PtySize {
            rows,
            cols,
            pixel_width: 0,
            pixel_height: 0,
        },
        _ => PtySize::default(),
    }
}

/// Spawn `command` in a new PTY sized to `size`.
pub fn spawn_in_pty(command: &[String], size: PtySize) -> Result<SpawnedPty, AppError> {
    let program = command
        .first()
        .map(|arg| arg.trim())
        .filter(|arg| !arg.is_empty())
        .ok_or_else(|| AppError::Usage("run requires a command after `--`".to_owned()))?;

    let pty_system = native_pty_system();
    let portable_pty::PtyPair { slave, master } = pty_system.openpty(size).map_err(|err| {
        AppError::io("could not open PTY", std::io::Error::other(err.to_string()))
    })?;

    let mut builder = CommandBuilder::new(program);
    if command.len() > 1 {
        builder.args(&command[1..]);
    }
    // `CommandBuilder` defaults the child's cwd to `$HOME`; keep the caller's
    // working directory so `wwpd run -- claude` spawns in the current project.
    if let Ok(cwd) = std::env::current_dir() {
        builder.cwd(cwd);
    }
    let child = slave.spawn_command(builder).map_err(|err| {
        AppError::io(
            "could not spawn command in PTY",
            std::io::Error::other(err.to_string()),
        )
    })?;
    drop(slave);

    let reader = master.try_clone_reader().map_err(|err| {
        AppError::io("could not read PTY", std::io::Error::other(err.to_string()))
    })?;
    let writer = master.take_writer().map_err(|err| {
        AppError::io(
            "could not write PTY",
            std::io::Error::other(err.to_string()),
        )
    })?;

    Ok(SpawnedPty {
        master,
        writer,
        reader,
        child,
    })
}

/// Enables terminal raw mode and restores it unconditionally on drop.
pub struct RawModeGuard {
    active: bool,
}

/// Install a panic hook that restores the terminal out of raw mode before the
/// previous hook runs, so panics never leave the terminal stuck.
pub fn install_raw_mode_panic_hook() {
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let _ = crossterm::terminal::disable_raw_mode();
            previous(info);
        }));
    });
}

impl RawModeGuard {
    /// Enable raw mode. Returns an error if stdin is not a terminal.
    pub fn enable() -> std::io::Result<Self> {
        install_raw_mode_panic_hook();
        crossterm::terminal::enable_raw_mode()?;
        Ok(Self { active: true })
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = crossterm::terminal::disable_raw_mode();
            self.active = false;
        }
    }
}

/// Encode a crossterm key event into the bytes a PTY child expects.
pub fn encode_key_event(event: &KeyEvent) -> Option<Vec<u8>> {
    let ctrl = event.modifiers.contains(KeyModifiers::CONTROL);
    let alt = event.modifiers.contains(KeyModifiers::ALT);
    let mut bytes = match event.code {
        KeyCode::Char(c) => {
            if ctrl {
                let lower = c.to_ascii_lowercase();
                if lower.is_ascii_lowercase() {
                    vec![(lower as u8) & 0x1f]
                } else if c == ' ' {
                    vec![0]
                } else {
                    return None;
                }
            } else {
                let mut buf = [0u8; 4];
                c.encode_utf8(&mut buf).as_bytes().to_vec()
            }
        }
        KeyCode::Enter => vec![b'\r'],
        KeyCode::Esc => vec![0x1b],
        KeyCode::Backspace => vec![0x7f],
        KeyCode::Tab => vec![b'\t'],
        KeyCode::BackTab => b"\x1b[Z".to_vec(),
        KeyCode::Left => b"\x1b[D".to_vec(),
        KeyCode::Right => b"\x1b[C".to_vec(),
        KeyCode::Up => b"\x1b[A".to_vec(),
        KeyCode::Down => b"\x1b[B".to_vec(),
        KeyCode::Home => b"\x1b[H".to_vec(),
        KeyCode::End => b"\x1b[F".to_vec(),
        KeyCode::PageUp => b"\x1b[5~".to_vec(),
        KeyCode::PageDown => b"\x1b[6~".to_vec(),
        KeyCode::Delete => b"\x1b[3~".to_vec(),
        KeyCode::Insert => b"\x1b[2~".to_vec(),
        KeyCode::F(n) => function_key_bytes(n)?,
        _ => return None,
    };
    if alt {
        let mut prefixed = vec![0x1b];
        prefixed.append(&mut bytes);
        bytes = prefixed;
    }
    Some(bytes)
}

fn function_key_bytes(n: u8) -> Option<Vec<u8>> {
    let seq: &[u8] = match n {
        1 => b"\x1bOP",
        2 => b"\x1bOQ",
        3 => b"\x1bOR",
        4 => b"\x1bOS",
        5 => b"\x1b[15~",
        6 => b"\x1b[17~",
        7 => b"\x1b[18~",
        8 => b"\x1b[19~",
        9 => b"\x1b[20~",
        10 => b"\x1b[21~",
        11 => b"\x1b[23~",
        12 => b"\x1b[24~",
        _ => return None,
    };
    Some(seq.to_vec())
}

/// Strip ANSI escape sequences and non-printing control characters from PTY
/// output, turning carriage returns into newlines and applying backspaces.
pub fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\u{1b}' => match chars.peek().copied() {
                Some('[') => {
                    // CSI: consume until a final byte in @..~
                    chars.next();
                    while let Some(&c) = chars.peek() {
                        chars.next();
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    // OSC: consume until BEL or ST (ESC \)
                    chars.next();
                    for c in chars.by_ref() {
                        if c == '\u{07}' {
                            break;
                        }
                        if c == '\u{1b}' {
                            if chars.peek() == Some(&'\\') {
                                chars.next();
                            }
                            break;
                        }
                    }
                }
                Some('P') | Some('X') | Some('^') | Some('_') => {
                    // DCS/SOS/PM/APC strings terminated by ST or BEL
                    chars.next();
                    for c in chars.by_ref() {
                        if c == '\u{1b}' {
                            if chars.peek() == Some(&'\\') {
                                chars.next();
                            }
                            break;
                        }
                        if c == '\u{07}' {
                            break;
                        }
                    }
                }
                Some('(') | Some(')') | Some('*') | Some('+') | Some('#') => {
                    // Charset selection: ESC ( B etc.
                    chars.next();
                    chars.next();
                }
                Some(_) => {
                    // Two-character escape.
                    chars.next();
                }
                None => {}
            },
            '\r' => {
                if chars.peek() != Some(&'\n') {
                    out.push('\n');
                }
            }
            '\u{08}' => {
                out.pop();
            }
            '\u{07}' => {}
            c if c.is_control() && c != '\n' && c != '\t' => {}
            c => out.push(c),
        }
    }
    out
}

/// Sanitize untrusted text (such as model-provided suggestions, rationales,
/// model names, and gate reasons) before printing it to the terminal.
///
/// Strips ANSI escape sequences, replaces `\r`/`\n`/`\t` with spaces, and
/// removes C0/C1 control characters plus invisible/bidi format characters.
pub fn sanitize_for_display(text: &str) -> String {
    let stripped = strip_ansi(text);
    let mut out = String::with_capacity(stripped.len());
    for ch in stripped.chars() {
        match ch {
            '\r' | '\n' | '\t' => out.push(' '),
            ch if ch.is_control() => {}
            ch if crate::safety::is_invisible_format_char(ch) => {}
            ch => out.push(ch),
        }
    }
    out
}

/// ANSI-stripped trailing slice of PTY output suitable as assistant context.
pub fn cleaned_tail(raw: &str, max_chars: usize) -> String {
    let cleaned = strip_ansi(raw);
    crate::transcript::tail_chars(cleaned.trim(), max_chars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pty_backend_is_linked() {
        assert!(backend_available());
    }

    #[test]
    fn spawn_in_pty_preserves_current_working_directory() {
        let expected = std::env::current_dir()
            .expect("current dir")
            .canonicalize()
            .expect("canonical cwd");
        let mut spawned = spawn_in_pty(
            &["/bin/pwd".to_owned()],
            PtySize {
                rows: 24,
                cols: 80,
                pixel_width: 0,
                pixel_height: 0,
            },
        )
        .expect("spawn /bin/pwd");
        let mut raw = Vec::new();
        spawned
            .reader
            .read_to_end(&mut raw)
            .expect("read pwd output");
        let _ = spawned.child.wait();
        let output = strip_ansi(&String::from_utf8_lossy(&raw));
        let actual = std::path::Path::new(output.trim())
            .canonicalize()
            .expect("canonical actual cwd");
        assert_eq!(actual, expected);
    }

    #[test]
    fn panic_hook_installation_is_idempotent() {
        install_raw_mode_panic_hook();
        install_raw_mode_panic_hook();
    }

    #[test]
    fn strips_csi_osc_and_control_sequences() {
        assert_eq!(strip_ansi("\x1b[31;1mRED\x1b[0m plain"), "RED plain");
        assert_eq!(strip_ansi("\x1b]0;title\x07hello"), "hello");
        assert_eq!(strip_ansi("\x1b]52;c;abc\x1b\\after"), "after");
        assert_eq!(strip_ansi("a\rb\r\nc"), "a\nb\nc");
        assert_eq!(strip_ansi("abc\x08\x08d"), "ad");
        assert_eq!(strip_ansi("bell\x07 ok"), "bell ok");
        assert_eq!(strip_ansi("\x1b(Btext"), "text");
        assert_eq!(strip_ansi("keep\ttabs\nlines"), "keep\ttabs\nlines");
    }

    #[test]
    fn sanitize_for_display_strips_ansi_controls_and_invisible_chars() {
        let dirty = "\x1b[31;1mDeploy\x1b[0m to\nprod\tnow\r\u{200B}\u{202E}\u{0007}";
        let clean = sanitize_for_display(dirty);
        assert!(!clean.contains('\u{1b}'));
        assert!(!clean.contains('\n'));
        assert!(!clean.contains('\r'));
        assert!(!clean.contains('\t'));
        assert!(!clean.contains('\u{200B}'));
        assert!(!clean.contains('\u{202E}'));
        assert!(!clean.contains('\u{0007}'));
        assert_eq!(clean, "Deploy to prod now ");
        assert_eq!(sanitize_for_display("plain text"), "plain text");
    }

    #[test]
    fn cleaned_tail_trims_to_requested_length() {
        let raw = "\x1b[32mone\x1b[0m two three";
        assert_eq!(cleaned_tail(raw, 100), "one two three");
        assert_eq!(cleaned_tail(raw, 8), "wo three");
        assert_eq!(cleaned_tail("  \x1b[0m  ", 10), "");
    }

    #[test]
    fn encodes_common_keys_for_pty() {
        let key = |code, modifiers| KeyEvent::new(code, modifiers);
        assert_eq!(
            encode_key_event(&key(KeyCode::Char('a'), KeyModifiers::NONE)).as_deref(),
            Some(b"a".as_slice())
        );
        assert_eq!(
            encode_key_event(&key(KeyCode::Char('c'), KeyModifiers::CONTROL)).as_deref(),
            Some([0x03u8].as_slice())
        );
        assert_eq!(
            encode_key_event(&key(KeyCode::Enter, KeyModifiers::NONE)).as_deref(),
            Some(b"\r".as_slice())
        );
        assert_eq!(
            encode_key_event(&key(KeyCode::Up, KeyModifiers::NONE)).as_deref(),
            Some(b"\x1b[A".as_slice())
        );
        assert_eq!(
            encode_key_event(&key(KeyCode::Char('x'), KeyModifiers::ALT)).as_deref(),
            Some(b"\x1bx".as_slice())
        );
        assert_eq!(
            encode_key_event(&key(KeyCode::Null, KeyModifiers::NONE)),
            None
        );
    }
}
