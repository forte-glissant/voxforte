//! WAV decoding to 16 kHz mono f32 and a simple silence gate.
//! The browser sends WAV (it records and encodes in the page), so no codec stack is needed here.

use anyhow::{Context, bail};
use std::io::Cursor;

pub const TARGET_RATE: u32 = 16_000;
pub const MIN_SECONDS: f32 = 0.3;
pub const MAX_SECONDS: f32 = 60.0;

#[derive(Debug)]
pub struct Pcm {
    pub samples: Vec<f32>,
    pub seconds: f32,
}

pub fn parse_wav(bytes: &[u8]) -> anyhow::Result<Pcm> {
    if bytes.is_empty() {
        bail!("The audio is empty. Please record again.");
    }
    let reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|_| anyhow::anyhow!("Unsupported audio. Please send a WAV recording."))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => reader
            .into_samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<Result<_, _>>(),
        (hound::SampleFormat::Float, 32) => reader.into_samples::<f32>().collect::<Result<_, _>>(),
        _ => bail!("Unsupported WAV format. Use 16-bit PCM."),
    }
    .context("The audio file is damaged.")?;
    let mono: Vec<f32> = raw
        .chunks(channels)
        .map(|c| c.iter().sum::<f32>() / c.len() as f32)
        .collect();
    let samples = resample(&mono, spec.sample_rate);
    let seconds = samples.len() as f32 / TARGET_RATE as f32;
    if seconds < MIN_SECONDS {
        bail!("The recording is too short. Please speak for a little longer.");
    }
    if seconds > MAX_SECONDS {
        bail!("The recording is too long. Please keep it under {MAX_SECONDS:.0} seconds.");
    }
    Ok(Pcm { samples, seconds })
}

/// Linear resampling to 16 kHz.
fn resample(input: &[f32], rate: u32) -> Vec<f32> {
    if rate == TARGET_RATE || rate == 0 || input.is_empty() {
        return input.to_vec();
    }
    let ratio = rate as f64 / TARGET_RATE as f64;
    let n = (input.len() as f64 / ratio) as usize;
    (0..n)
        .map(|i| {
            let pos = i as f64 * ratio;
            let i0 = pos as usize;
            let i1 = (i0 + 1).min(input.len() - 1);
            let f = (pos - i0 as f64) as f32;
            input[i0] * (1.0 - f) + input[i1] * f
        })
        .collect()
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
    fn decodes_and_resamples_to_16k_mono() {
        let pcm = parse_wav(&wav_bytes(&tone(1.0, 44_100, 0.5), 44_100, 1)).unwrap();
        assert!((pcm.seconds - 1.0).abs() < 0.01);
        assert!((pcm.samples.len() as i32 - 16_000).abs() < 5);
    }

    #[test]
    fn stereo_is_downmixed() {
        let mono = tone(1.0, 16_000, 0.5);
        let stereo: Vec<i16> = mono.iter().flat_map(|s| [*s, *s]).collect();
        let pcm = parse_wav(&wav_bytes(&stereo, 16_000, 2)).unwrap();
        assert_eq!(pcm.samples.len(), 16_000);
    }

    #[test]
    fn rejects_empty_garbage_short_and_long_audio_without_panic() {
        assert!(parse_wav(&[]).unwrap_err().to_string().contains("empty"));
        assert!(
            parse_wav(b"definitely not a wav file")
                .unwrap_err()
                .to_string()
                .contains("WAV")
        );
        assert!(
            parse_wav(&wav_bytes(&[], 16_000, 1))
                .unwrap_err()
                .to_string()
                .contains("short")
        );
        assert!(
            parse_wav(&wav_bytes(&tone(0.1, 16_000, 0.5), 16_000, 1))
                .unwrap_err()
                .to_string()
                .contains("short")
        );
        assert!(
            parse_wav(&wav_bytes(&vec![100; 16_000 * 61], 16_000, 1))
                .unwrap_err()
                .to_string()
                .contains("long")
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
