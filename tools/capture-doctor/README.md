# Capture Doctor

Use a second pass through your amp to find parts of a capture worth hearing again. Open [index.html](index.html) directly in a modern browser with Web Audio. Keep the four page files together. No installation, local server or account is required. Audio stays in the tab. The page makes no network requests and saves no files.

## Hear it in a minute

1. Choose **Try a demo**. The built-in synthetic riff includes two intentional changes at 2.00 and 5.50 seconds. All four signals are generated examples.
2. Select a time under **Check first**. Start at a low monitor level and press **Play loop**. The loop includes up to two seconds around the selected half-second.
3. Switch between **Gear**, **A** and **B** while the loop plays. Decide which sounds closer to Gear, then press **Reveal**. One is the repeat and one is the model. **Shuffle** reassigns A and B.
4. Choose **Full**, click the graph or use the slider to check another passage. Each selection stops playback and shuffles the comparison. **Exit demo** restores any files you had selected.

## Check a capture

Use a short, dry direct input (DI) recording that was left out of training. Include quiet notes, hard attacks and chords. Export from the same start and end markers on every track.

| Slot | What to export |
| --- | --- |
| Original rig | Reamp the DI through your real gear and record it. |
| Same rig again | Reamp that same DI a second time without changing any settings. A new performance or duplicate file defeats the comparison. |
| A2 Lite or A2 Full | Render the same DI through the corresponding model, in your DAW or from validation output. Use either slot or both. |

Match the input level, cabinet, clock and sample rate. Disable extra effects on playback. Include the same speaker or cabinet response exactly once on each path. The page compares rendered audio. It does not open a `.nam` model or train one.

Choose or drop one mono WAV per slot, then press **Compare takes**. Files can be 1–60 seconds each, up to 24 MiB. Use 44.1, 48, 88.2 or 96 kHz with 16/24/32-bit PCM or 32-bit float samples.

## Plan the next knob setting

Open **Smart Capture** and choose **Try a sweep** for a synthetic example. For a real session, clear the example and follow these steps.

1. Pick one knob, such as Gain. Reamp one short DI at the lowest and highest settings you want to explore. Keep the amp, other knobs, cabinet, mic and interface gain fixed. Export the same time range each time, using the WAV requirements above. Leave headroom and disable normalization.
2. Name the knob, choose **Add WAVs** and enter each measured position on a 0–10 scale in tenths. Use 2–12 distinct takes. Choose **Find next setting**. With only two takes, the suggestion splits the gap.
3. Set the knob to the recommended value and reamp the same DI. Add the new WAV, enter its actual position and run the check again. At 12 takes, remove a distant setting from the list to make room. Only loaded takes count toward the next calculation. The tool stays inside the measured interval and stops when every tenth there is filled. Add a new endpoint to explore further. Clear the sweep before changing amps or controls.

Smart Capture checks for full scale and rejects recordings below −80 dBFS RMS after DC removal. It aligns reamps to the middle take in dial order (the upper middle for even counts). A clean tone can differ greatly from a saturated one. If direct correlation is too low with four or more settings, the tool retries using adjacent pairs. Each pair must reach 0.75 correlation on the common overlap. The tool refines each delay within 16 samples using 32,768 probes, then sums the offsets toward the middle. Both individual and accumulated offsets must stay below 100 ms in magnitude. The result identifies the correlation reference. Check for timing drift, especially if several delays add up.

The tool removes DC over the shared overlap and preserves level differences. For each interior position it leaves out that recording, linearly interpolates its two neighbors sample by sample using their dial distances, then measures the prediction error energy relative to the omitted recording in dB. For example, the prediction at 4 between 0 and 6 uses one third of the recording at 0 and two thirds of the recording at 6. Endpoints have no held-out error.

The recommendation estimates where another take may help most. Under a local quadratic approximation, the RMS error scales with the product of the distances to the two neighbors. For each open gap, the tool divides each available endpoint's relative RMS error by its original distance product, takes the larger value and multiplies by the new midpoint's distance product. It ranks these estimates, rounding midpoint ties down to the nearest tenth. Errors below −80 dB contribute zero. Ties favor wider gaps, then lower settings. Without usable errors this simply splits the widest gap.

Only the held-out errors are measured. A new setting can behave differently from the estimate. Timing drift, noise and gain changes elsewhere in the rig can dominate this test. Recheck a surprising take before recording more. The tool cannot verify that the amp or DI stayed the same, predict a trained model's quality or account for interactions between multiple controls.

## Read the result

- **Blue** shows how much the hardware differed between passes. **Yellow** shows the model's difference from the first hardware pass. A higher point means a larger difference. Values are relative to the gear signal, so −40 dB is a smaller error than −20 dB.
- **Check first** lists up to three non-overlapping passages with the largest excess error. The graph and slider let you hear any other part of the take. A gap in the line means the gear was too quiet to score.
- **Alignment and playback levels** shows the overlap check, correlation and fixed trim. A positive offset means the take was late. If the repeat is noisy or unstable, record it again before drawing conclusions about the model.

### Measurement limits

Compare takes searches for a single integer delay within ±100 ms using 768 probes, then checks the correlation over the common overlap. It rejects correlations below 0.55, inverted polarity, identical gear passes and offsets at the search boundary. It cannot correct clock drift, fractional delay or moving microphone positions. Sustained periodic tones can give an ambiguous delay. Use a riff with distinct attacks.

Alignment ignores constant recording bias (DC offset). The tool subtracts each take's mean over the shared audio before measuring differences, matching root mean square (RMS) levels and playing the loop. It checks for clipping on the original samples. Both models use the same timeline. The loop applies common headroom and 10 ms fades to all three sources. RMS matching preserves local dynamics but cannot guarantee equal perceived loudness.

Half-second windows advance every 250 ms, with a final window ending at the last shared sample. For each window the tool measures the energy of the difference from the gear divided by the gear energy, expressed in dB. It skips gear windows below −80 dBFS RMS or 30 dB below the overall RMS. A window is flagged if model error exceeds −45 dB and rises more than 3 dB above repeat error. Ranking uses the difference of the two error ratios before conversion to dB. The thresholds are listening cues. A single repeat cannot establish a statistical noise floor, and a clean report cannot establish perceptual accuracy.

## Run the deterministic checks

From the repository root with Node.js 20 or newer, run `node --test tools/capture-doctor/analysis.test.cjs`. No packages are required. The tests cover WAV decoding, delay and gain recovery, local differences, noisy repeats, loop alignment, held-out errors, dial recommendations and invalid inputs.
