use std::{f32::consts::PI, io::Cursor};

use anyhow::{Context, Result};
use ndarray::{Array1, Array2, Array4, Axis};
use realfft::RealFftPlanner;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CODEC_TYPE_NULL, DecoderOptions},
    errors::Error as SymphoniaError,
    formats::FormatOptions,
    io::MediaSourceStream,
    meta::MetadataOptions,
    probe::Hint,
};

const TARGET_SAMPLE_RATE: usize = 48_000;
const DURATION_SECS: usize = 10;
const TARGET_SAMPLES: usize = TARGET_SAMPLE_RATE * DURATION_SECS;
const N_FFT: usize = 1024;
const HOP_LENGTH: usize = 480;
const N_MELS: usize = 64;
const F_MIN: f32 = 50.0;
const F_MAX: f32 = 14_000.0;

pub fn decode_to_mono(audio_bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let cursor = Cursor::new(audio_bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());

    let probed = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("File format not recognized")?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("No supported audio track found")?;

    let src_sample_rate = track
        .codec_params
        .sample_rate
        .context("Unknown sample rate")?;
    anyhow::ensure!(
        (1..=384_000).contains(&src_sample_rate),
        "Unsupported sample rate: {src_sample_rate} Hz"
    );
    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("Failed to create audio decoder")?;

    let max_src_samples = src_sample_rate as usize * DURATION_SECS + 1024;
    let mut mono_samples = Vec::with_capacity(max_src_samples);

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => return Err(err.into()),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(err) => return Err(err.into()),
        };

        let spec = *decoded.spec();
        let channels = spec.channels.count();

        let mut sample_buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        sample_buf.copy_interleaved_ref(decoded);

        for frame in sample_buf.samples().chunks(channels) {
            let avg = frame.iter().sum::<f32>() / channels as f32;
            mono_samples.push(avg);
        }

        if mono_samples.len() >= max_src_samples {
            break;
        }
    }

    Ok((mono_samples, src_sample_rate))
}

pub fn prepare_waveform(samples: Vec<f32>, src_sample_rate: u32) -> Result<Vec<f32>> {
    let mut resampled = if src_sample_rate as usize != TARGET_SAMPLE_RATE {
        let chunk_size = 1024;
        let params = SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: 0.95,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 256,
            window: WindowFunction::BlackmanHarris2,
        };

        let ratio = TARGET_SAMPLE_RATE as f64 / src_sample_rate as f64;
        let mut resampler = SincFixedIn::<f32>::new(ratio, 2.0, params, chunk_size, 1)?;

        let mut output =
            Vec::with_capacity((samples.len() as f64 * ratio).ceil() as usize + chunk_size);

        for chunk in samples.chunks(chunk_size) {
            let mut input_chunk = chunk.to_vec();
            if input_chunk.len() < chunk_size {
                input_chunk.resize(chunk_size, 0.0);
            }
            let out = resampler.process(&[input_chunk], None)?;
            output.extend_from_slice(&out[0]);
        }
        output
    } else {
        samples
    };

    if resampled.len() >= TARGET_SAMPLES {
        resampled.truncate(TARGET_SAMPLES);
        return Ok(resampled);
    }

    if resampled.is_empty() {
        return Ok(vec![0.0; TARGET_SAMPLES]);
    }

    let repeats = TARGET_SAMPLES / resampled.len();
    let mut padded = Vec::with_capacity(TARGET_SAMPLES);
    for _ in 0..repeats {
        padded.extend_from_slice(&resampled);
    }
    padded.resize(TARGET_SAMPLES, 0.0);

    Ok(padded)
}

pub fn compute_log_mel(waveform: &[f32]) -> Result<Array4<f32>> {
    let pad = N_FFT / 2;
    let mut padded = Vec::with_capacity(waveform.len() + 2 * pad);
    padded.resize(pad, 0.0);
    padded.extend_from_slice(waveform);
    padded.resize(padded.len() + pad, 0.0);

    let hann_window: Vec<f32> = (0..N_FFT)
        .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / N_FFT as f32).cos()))
        .collect();

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(N_FFT);
    let mut fft_in = r2c.make_input_vec();
    let mut fft_out = r2c.make_output_vec();

    let n_frames = (padded.len() - N_FFT) / HOP_LENGTH + 1;
    let n_freqs = N_FFT / 2 + 1;
    let mut power_spec = Array2::<f32>::zeros((n_frames, n_freqs));

    for frame_idx in 0..n_frames {
        let start = frame_idx * HOP_LENGTH;
        for i in 0..N_FFT {
            fft_in[i] = padded[start + i] * hann_window[i];
        }

        r2c.process(&mut fft_in, &mut fft_out)?;

        for (freq_idx, c) in fft_out.iter().enumerate() {
            power_spec[[frame_idx, freq_idx]] = c.norm_sqr();
        }
    }

    let mel_basis = build_mel_filterbank();
    let mel_spec = power_spec.dot(&mel_basis);

    let log_mel = mel_spec.mapv(|v| 10.0 * v.max(1e-10).log10());

    Ok(log_mel.insert_axis(Axis(0)).insert_axis(Axis(0)))
}

fn build_mel_filterbank() -> Array2<f32> {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp; // 15.0
    let logstep = 6.4_f32.ln() / 27.0;

    let hz_to_mel = |hz: f32| -> f32 {
        if hz < min_log_hz {
            hz / f_sp
        } else {
            min_log_mel + (hz / min_log_hz).ln() / logstep
        }
    };

    let mel_to_hz = |mel: f32| -> f32 {
        if mel < min_log_mel {
            mel * f_sp
        } else {
            min_log_hz * (logstep * (mel - min_log_mel)).exp()
        }
    };

    let mel_points = Array1::linspace(hz_to_mel(F_MIN), hz_to_mel(F_MAX), N_MELS + 2);
    let hz_points = mel_points.mapv(mel_to_hz);

    let n_freqs = N_FFT / 2 + 1;
    let fft_freqs = Array1::linspace(0.0, TARGET_SAMPLE_RATE as f32 / 2.0, n_freqs);

    let mut filterbank = Array2::<f32>::zeros((n_freqs, N_MELS));

    for m in 0..N_MELS {
        let left = hz_points[m];
        let center = hz_points[m + 1];
        let right = hz_points[m + 2];

        let enorm = 2.0 / (right - left);

        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower_slope = (freq - left) / (center - left);
            let upper_slope = (right - freq) / (right - center);
            let weight = lower_slope.min(upper_slope).max(0.0);
            filterbank[[k, m]] = weight * enorm;
        }
    }

    filterbank
}

#[cfg(test)]
mod tests {
    use super::*;

    // helper function to generate a simple WAV file with 16-bit PCM samples
    fn wav_16bit(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let block_align = channels * 2;
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        wav.extend_from_slice(&block_align.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        wav
    }

    #[test]
    fn computes_expected_log_mel_shape_for_sine_wave() {
        let sine: Vec<f32> = (0..(2 * TARGET_SAMPLE_RATE))
            .map(|i| (2.0 * PI * 440.0 * i as f32 / TARGET_SAMPLE_RATE as f32).sin())
            .collect();

        let prepared = prepare_waveform(sine, TARGET_SAMPLE_RATE as u32).unwrap();
        assert_eq!(prepared.len(), TARGET_SAMPLES);

        let log_mel = compute_log_mel(&prepared).unwrap();
        assert_eq!(log_mel.shape(), &[1, 1, 1001, 64]);
        assert!(!log_mel.iter().any(|x| x.is_nan()));
    }

    #[test]
    fn mel_filterbank_slaney_scale_and_normalization() {
        let expected = [
            (0, 2, 0.015_012),
            (10, 14, 0.014_263),
            (32, 50, 0.006_809),
            (63, 283, 0.001_313),
        ];
        let filterbank = build_mel_filterbank();

        for (band, peak_bin, peak_weight) in expected {
            let (bin, weight) = filterbank.column(band).iter().copied().enumerate().fold(
                (0, 0.0_f32),
                |best, (k, w)| if w > best.1 { (k, w) } else { best },
            );
            assert_eq!(bin, peak_bin, "band {band}");
            assert!((weight - peak_weight).abs() < 1e-6, "band {band}: {weight}");
        }
    }

    #[test]
    fn short_clip_padding() {
        let clip: Vec<f32> = (1..=3 * TARGET_SAMPLE_RATE).map(|i| i as f32).collect();
        let prepared = prepare_waveform(clip.clone(), TARGET_SAMPLE_RATE as u32).unwrap();

        assert_eq!(prepared.len(), TARGET_SAMPLES);
        assert_eq!(prepared[..9 * TARGET_SAMPLE_RATE], clip.repeat(3)[..]);
        assert!(prepared[9 * TARGET_SAMPLE_RATE..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn clip_cut_to_ten_seconds() {
        let clip: Vec<f32> = (0..12 * TARGET_SAMPLE_RATE).map(|i| i as f32).collect();
        let prepared = prepare_waveform(clip.clone(), TARGET_SAMPLE_RATE as u32).unwrap();

        assert_eq!(prepared, clip[..TARGET_SAMPLES]);
    }

    #[test]
    fn decodes_stereo_to_mono() {
        let frames: Vec<i16> = [8192, 24576].repeat(1000);
        let (mono, sample_rate) = decode_to_mono(&wav_16bit(44_100, 2, &frames)).unwrap();

        assert_eq!(sample_rate, 44_100);
        assert_eq!(mono.len(), 1000);
        assert!(mono.iter().all(|&v| (v - 0.5).abs() < 1e-4));
    }

    #[test]
    fn rejects_absurd_sample_rate_before_allocating() {
        let mut wav = wav_16bit(48_000, 1, &[0; 16]);
        // Bytes 24..28 of the WAV header hold the sample rate.
        wav[24..28].copy_from_slice(&4_000_000_000_u32.to_le_bytes());
        assert!(decode_to_mono(&wav).is_err());
    }

    #[test]
    fn rejects_bytes_that_are_not_audio() {
        assert!(decode_to_mono(b"definitely not an audio file").is_err());
    }
}
