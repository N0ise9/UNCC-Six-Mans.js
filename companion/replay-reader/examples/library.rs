//! Persistent anonymous training reader. A little-endian u32 length precedes
//! each replay and each JSON reply. Zero-length replies reject just one game.
#[allow(dead_code)]
mod review;

use std::io::{self, IsTerminal, Read, Write};

const MAX_OUTPUT: usize = 64 * 1024 * 1024;

struct Reply(Vec<u8>);

impl Write for Reply {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_OUTPUT - self.0.len() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn decode(bytes: &[u8]) -> Option<Vec<u8>> {
    let game = review::review_bytes(bytes, None, false, true).ok()?;
    let mut reply = Reply(Vec::new());
    serde_json::to_writer(&mut reply, &game).ok()?;
    Some(reply.0)
}

fn serve(mut input: impl Read, mut output: impl Write) -> io::Result<()> {
    let mut header = [0; 4];
    while input.read(&mut header[..1])? != 0 {
        input.read_exact(&mut header[1..])?;
        let count = u32::from_le_bytes(header);
        if count == 0 || u64::from(count) > review::MAX_BYTES {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut bytes = vec![0; count as usize];
        input.read_exact(&mut bytes)?;
        // The parser and all match state live for just this request.
        let reply = std::panic::catch_unwind(|| decode(&bytes))
            .ok()
            .flatten()
            .unwrap_or_default();
        output.write_all(&(reply.len() as u32).to_le_bytes())?;
        output.write_all(&reply)?;
        output.flush()?;
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    // No decoder errors or replay-supplied strings leave this process.
    std::panic::set_hook(Box::new(|_| {}));
    if io::stdin().is_terminal() || serve(io::stdin().lock(), io::stdout().lock()).is_err() {
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_recordings_have_separate_empty_replies() {
        let mut output = Vec::new();
        serve(&[2, 0, 0, 0, 1, 2, 1, 0, 0, 0, 7][..], &mut output).unwrap();
        assert_eq!(output, [0; 8]);
    }

    #[test]
    fn invalid_framing_fails_without_a_reply() {
        for data in [&[1, 0][..], &[0; 4], &[0xff; 4], &[5, 0, 0, 0, 1]] {
            let mut output = Vec::new();
            assert!(serve(data, &mut output).is_err());
            assert!(output.is_empty());
        }
    }
}
