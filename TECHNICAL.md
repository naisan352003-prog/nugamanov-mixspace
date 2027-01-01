# Technical design
The mid and side signals are (L+R)/2 and (L-R)/2. With a Hann-window STFT, the mid gets a smoothly band-limited gain derived from a median-based sustained/transient weighting, soft absolute vocal-band trigger and locally smoothed vocal spectrum. Side gain is independently adjustable within the same band. Inverse STFT reconstructs the channels. No time-based stereo widening or artificial phase offsets are introduced.

Processing chunks have contextual margins to bound memory while retaining continuous time-frequency estimates. The default 12-second central region and 2-second context are aligned to the hop. The implementation uses single-precision audio and frequency representations where supported. It does not claim perceptually transparent behavior for all inputs.

The JSON output is designed to let automation tools document decisions without transmitting private audio. It is not a standardized metering API. Sample peaks above full scale in the processed beat are preserved in float WAV for DAW gain staging; the premix receives a single global gain reduction.

Testing targets:
- bypass and silence with no permanent cut
- bass and existing side preservation
- reduction of a overlapping mid tone while a trigger is active
- independent side gain, no unexpected center change
- sample-peak safety, short inputs, input rejection, tempo math
- bounded chunk transitions and real CLI WAV round trip

Future work (not implemented): independent stems and routing, integrated loudness/true-peak meters, tempo-aligned ducked hall effects, audio-quality evaluation with consenting contributors, and a documented DAW integration. Do not claim support before it is tested.
