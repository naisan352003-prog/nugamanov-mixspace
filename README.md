# Nugamanov MixSpace
**Offline spectral space for vocal and beat.** A small, reproducible audio-processing toolkit for artists, engineers and developers who want to make a stereo instrumental leave room for a voice without flattening its width or constantly ducking the whole beat.

**Version 0.1.0 — early release.** Inspired by practical mixing iterations. This project contains no source recordings, session files or artist-specific presets.

## What it does
- Frequency-selective mid/side processing on an existing stereo beat. Bass below the transition region stays outside the intended cut.
- Voice-driven, frequency-dependent center attenuation: the beat can recover in pauses.
- Harmonic/transient weighting, so a sustained melody gets more attention than short drum events.
- Optional gain to existing side information; does not invent stereo content from mono.
- An aligned premix with a safe sample-peak export trim, and JSON metrics for repeatable comparison.
- Tempo calculator for delay/pre-delay planning.
- Runs locally on WAV files, no API key or external audio service.

## Development in practice

MixSpace grew out of hands-on work on recorded rap songs. The workflow reviews techniques demonstrated in real studio mixing sessions, tests them on the artist's recordings, compares versions at matched loudness, and converts useful, repeatable processing into documented tools. This is practical DSP development, not neural-network training.

In one private test of the MixSpace module, the instrumental's 300–1500 Hz mid channel decreased about 2.6 dB while 30–150 Hz mid energy stayed essentially unchanged. This shows the intended behavior on one excerpt, not a general listening-quality guarantee. The project is new; there is no claimed external adoption yet.

The [authorized listening example](demo/README.md) compares an earlier reference export of Krovotok (December 26, 2026) with the selected Silk Sauce mix (December 31). It demonstrates the broader studio workflow, not the output of this single module. The music is excluded from MIT.

Planned development: collect reproducible cases and user feedback; improve compatibility and documentation; expand the toolkit carefully with tested features.

## Quick start (Python 3.10+)
Export beat and lead vocal **from the same timeline zero, with the same sample rate and duration**, as mono/stereo WAV. Align and clean the voice first in your DAW. Do not feed a finished song in as both inputs.

```sh
python -m pip install .
mixspace analyze beat.wav
mixspace tempo 120
mixspace mix --beat beat.wav --vocal lead.wav --out trial-a --dynamic-cut-db 4 --side-db 0
```

Without installation, in the checkout use `python -m mixspace` after installing NumPy and SciPy. On Windows, run the commands in PowerShell; quote paths with spaces.

The output directory must be new. It includes:
- `beat_processed.wav`: float32 WAV; optional side emphasis is not peak-limited. Import it at unity gain and gain-stage in the DAW.
- `premix.wav`: float32 WAV; a single global trim is applied only if needed to reach the selected sample-peak ceiling.
- `report.json`: settings plus input/output duration, RMS, sample peak and stereo correlation. Useful for comparing different versions and integrating with coding agents.

For stronger/softer experiments, create separate output folders. For example, try `--dynamic-cut-db 2` and `--dynamic-cut-db 6`. Use `--static-cut-db 0` to avoid always-on center attenuation, and leave `--side-db 0` by default. Change one parameter at a time; listen at matched volume, including mono. Use `mixspace mix --help` for all controls.

`--lower-hz` / `--upper-hz` define the main processing range with soft transitions; `--vocal-threshold-db` sets the soft trigger; `--vocal-gain-db` controls the vocal in the premix independently of beat clearance. The threshold is based on the vocal band RMS, not LUFS. The optional BPM calculator does not render reverb.

## Limitations
This is a targeted DSP building block, not a fully automated mixing engineer or an AI model. On a stereo instrumental it cannot recover isolated stems. Mid is not necessarily vocals/melody, Side is not necessarily instruments. Cuts can change instrument balance and mono compatibility; side gain cannot restore information that is absent. The software does not auto-align, resample, de-ess, master, or guarantee a release-ready mix. Measurements are not LUFS or oversampled true peak. Always listen and inspect the mix before distribution.

## Development
```sh
python -m unittest discover -s tests -v
```
Tests use synthetic non-musical sine signals. Only the separately authorized demonstration excerpts are distributed. A GitHub Actions workflow runs the test suite on Linux and Windows.

See [Russian guide](README.ru.md), [contributing](CONTRIBUTING.md) and [implementation notes](TECHNICAL.md). Code is licensed under the MIT license. The audio demonstrations are excluded from the MIT license; see the notice in [demo/](demo/README.md).
