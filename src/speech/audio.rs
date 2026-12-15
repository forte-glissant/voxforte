//! WAV decoding and a simple silence gate.
//! The browser records and encodes WAV PCM 16 kHz mono in the page, so the image needs no codec stack
//! (no ffmpeg): anything else is rejected with a clear message instead of being converted here.

use std::io::Cursor;

pub const TARGET_RATE: u32 = 16_000;
/// Shortest recording that can hold a question.
pub const MIN_SECONDS: f32 = 0.3;
pub const MAX_SECONDS: f32 = 30.0;

pub const FORMAT_HELP: &str =
    "Send a WAV recording: PCM, 16-bit, 16 kHz, mono (the browser converts it before upload).";

/// Why an upload was refused; decides the HTTP status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    /// No bytes or zero duration: 400.
    Empty,
    /// Shorter than `MIN_SECONDS`: 400.
    TooShort,
    /// Not WAV PCM 16-bit 16 kHz mono, or damaged: 415.
    Unsupported,
    /// Longer than `MAX_SECONDS`: 413.
    TooLong,
}

impl Rejection {
    pub fn status(self) -> u16 {
        match self {
            Rejection::Empty | Rejection::TooShort => 400,
            Rejection::Unsupported => 415,
            Rejection::TooLong => 413,
        }
    }
    pub fn code(self) -> &'static str {
        match self {
            Rejection::Empty => "empty_audio",
            Rejection::TooShort => "audio_too_short",
            Rejection::Unsupported => "unsupported_audio",
            Rejection::TooLong => "audio_too_long",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct AudioError {
    pub kind: Rejection,
    pub message: String,
}

impl AudioError {
    fn new(kind: Rejection, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

#[derive(Debug)]
pub struct Pcm {
    pub samples: Vec<f32>,
    pub seconds: f32,
}

/// Decode a WAV that is already PCM 16-bit, 16 kHz, mono. Duration 0 and anything over 30 s are refused.
pub fn parse_wav(bytes: &[u8]) -> Result<Pcm, AudioError> {
    if bytes.is_empty() {
        return Err(AudioError::new(
            Rejection::Empty,
            "The audio is empty. Please record again.",
        ));
    }
    // A WAV always starts with "RIFF". Anything else is not a WAV at all: most often a multipart form
    // posted to the raw-body endpoint, whose boundary ("----...") reaches the decoder instead.
    if !bytes.starts_with(b"RIFF") {
        return Err(AudioError::new(
            Rejection::Unsupported,
            format!(
                "The upload is not a WAV file (it does not start with a RIFF header). If you sent a multipart form, post it to /api/speech; the raw-body endpoint is /api/speech/stream. {FORMAT_HELP}"
            ),
        ));
    }
    let unsupported = || {
        AudioError::new(
            Rejection::Unsupported,
            format!("Unsupported audio. {FORMAT_HELP}"),
        )
    };
    let reader = hound::WavReader::new(Cursor::new(bytes)).map_err(|_| unsupported())?;
    let spec = reader.spec();
    if spec.sample_format != hound::SampleFormat::Int
        || spec.bits_per_sample != 16
        || spec.sample_rate != TARGET_RATE
        || spec.channels != 1
    {
        return Err(AudioError::new(
            Rejection::Unsupported,
            format!(
                "Unsupported audio format ({} Hz, {} channel(s), {}-bit). {FORMAT_HELP}",
                spec.sample_rate, spec.channels, spec.bits_per_sample
            ),
        ));
    }
    let samples: Vec<f32> = reader
        .into_samples::<i16>()
        .map(|s| s.map(|v| v as f32 / 32768.0))
        .collect::<Result<_, _>>()
        .map_err(|_| {
            AudioError::new(
                Rejection::Unsupported,
                "The audio file is damaged. Please record again.",
            )
        })?;
    let seconds = samples.len() as f32 / TARGET_RATE as f32;
    if samples.is_empty() {
        return Err(AudioError::new(
            Rejection::Empty,
            "The recording has no audio (0 seconds). Please record again.",
        ));
    }
    if seconds < MIN_SECONDS {
        return Err(AudioError::new(
            Rejection::TooShort,
            "The recording is too short. Please speak for a little longer.",
        ));
    }
    if seconds > MAX_SECONDS {
        return Err(AudioError::new(
            Rejection::TooLong,
            format!("The recording is too long. Please keep it under {MAX_SECONDS:.0} seconds."),
        ));
    }
    Ok(Pcm { samples, seconds })
}

/// True when there is no audible signal: nothing to transcribe, so STT and the LLM are skipped.
pub fn is_silent(samples: &[f32]) -> bool {
    if samples.is_empty() {
        return true;
    }
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    rms < 0.003 || peak < 0.02
}

/// WAV fixtures for tests (also used by integration tests).
pub mod tests_support {
    use std::io::Cursor;

    fn wav(samples: &[i16]) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut buf = Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
        for s in samples {
            w.write_sample(*s).unwrap();
        }
        w.finalize().unwrap();
        buf.into_inner()
    }

    /// Convert any 16-bit WAV (e.g. Piper's 22.05 kHz output) to PCM 16 kHz mono, as the browser would.
    pub fn to_wav_16k_mono(bytes: &[u8]) -> Vec<u8> {
        let mut r = hound::WavReader::new(Cursor::new(bytes)).expect("wav");
        let spec = r.spec();
        let ch = spec.channels.max(1) as usize;
        let raw: Vec<f32> = r.samples::<i16>().map(|s| s.unwrap() as f32).collect();
        let mono: Vec<f32> = raw
            .chunks(ch)
            .map(|c| c.iter().sum::<f32>() / c.len() as f32)
            .collect();
        let ratio = spec.sample_rate as f64 / 16_000.0;
        let n = (mono.len() as f64 / ratio) as usize;
        let out: Vec<i16> = (0..n)
            .map(|i| {
                let pos = i as f64 * ratio;
                let (i0, f) = (pos as usize, (pos - pos.floor()) as f32);
                let i1 = (i0 + 1).min(mono.len() - 1);
                (mono[i0] * (1.0 - f) + mono[i1] * f) as i16
            })
            .collect();
        wav(&out)
    }

    pub fn silence_wav(seconds: f32) -> Vec<u8> {
        wav(&vec![0; (seconds * 16_000.0) as usize])
    }

    /// Deterministic white noise.
    pub fn noise_wav(seconds: f32, amp: f32) -> Vec<u8> {
        let mut x: u32 = 0x1234_5678;
        let samples: Vec<i16> = (0..(seconds * 16_000.0) as usize)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (((x as f32 / u32::MAX as f32) * 2.0 - 1.0) * amp * 32767.0) as i16
            })
            .collect();
        wav(&samples)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn wav_bytes(samples: &[i16], rate: u32, channels: u16) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut buf = Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
        for s in samples {
            w.write_sample(*s).unwrap();
        }
        w.finalize().unwrap();
        buf.into_inner()
    }

    pub fn tone(seconds: f32, rate: u32, amp: f32) -> Vec<i16> {
        (0..(seconds * rate as f32) as usize)
            .map(|i| {
                ((i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * amp * 32767.0)
                    as i16
            })
            .collect()
    }

    #[test]
    fn accepts_pcm_16k_mono() {
        let pcm = parse_wav(&wav_bytes(&tone(1.0, 16_000, 0.5), 16_000, 1)).unwrap();
        assert!((pcm.seconds - 1.0).abs() < 0.001);
        assert_eq!(pcm.samples.len(), 16_000);
        let max = parse_wav(&wav_bytes(&vec![100; 16_000 * 30], 16_000, 1)).unwrap();
        assert!(
            (max.seconds - 30.0).abs() < 0.001,
            "exactly 30 s is allowed"
        );
    }

    #[test]
    fn other_formats_are_refused_not_converted() {
        for (rate, ch) in [(44_100, 1), (8_000, 1), (16_000, 2), (48_000, 2)] {
            let e = parse_wav(&wav_bytes(&tone(1.0, rate, 0.5), rate, ch)).unwrap_err();
            assert_eq!(e.kind, Rejection::Unsupported, "{rate} Hz x {ch}");
            assert!(
                e.message.contains("16 kHz") && e.message.contains("mono"),
                "{}",
                e.message
            );
        }
        // 32-bit float WAV is not PCM 16-bit either
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut buf = Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
        for _ in 0..16_000 {
            w.write_sample(0.1f32).unwrap();
        }
        w.finalize().unwrap();
        assert_eq!(
            parse_wav(&buf.into_inner()).unwrap_err().kind,
            Rejection::Unsupported
        );
    }

    #[test]
    fn rejects_empty_garbage_zero_short_and_long_audio_without_panic() {
        let kind = |b: &[u8]| parse_wav(b).unwrap_err().kind;
        assert_eq!(kind(&[]), Rejection::Empty);
        assert_eq!(kind(b"definitely not a wav file"), Rejection::Unsupported);
        let multipart = b"------------------------abc\r\nContent-Disposition: form-data; name=\"audio\"\r\n\r\nRIFF";
        let e = parse_wav(multipart).unwrap_err();
        assert!(
            e.message.contains("RIFF")
                && e.message.contains("multipart")
                && e.message.contains("/api/speech"),
            "{}",
            e.message
        );
        assert_eq!(
            kind(&wav_bytes(&[], 16_000, 1)),
            Rejection::Empty,
            "valid header, 0 seconds"
        );
        assert_eq!(
            kind(&wav_bytes(&tone(0.1, 16_000, 0.5), 16_000, 1)),
            Rejection::TooShort
        );
        assert_eq!(
            kind(&wav_bytes(&vec![100; 16_000 * 31], 16_000, 1)),
            Rejection::TooLong
        );
        let mut truncated = wav_bytes(&tone(1.0, 16_000, 0.5), 16_000, 1);
        truncated.truncate(100);
        assert!(parse_wav(&truncated).is_err());
        assert_eq!(
            (
                Rejection::Empty.status(),
                Rejection::Unsupported.status(),
                Rejection::TooLong.status()
            ),
            (400, 415, 413)
        );
    }

    #[test]
    fn silence_gate() {
        assert!(is_silent(&[]));
        assert!(is_silent(&vec![0.0; 16_000]));
        assert!(is_silent(&vec![0.001; 16_000]));
        assert!(!is_silent(
            &tone(1.0, 16_000, 0.3)
                .iter()
                .map(|s| *s as f32 / 32768.0)
                .collect::<Vec<_>>()
        ));
    }
}
