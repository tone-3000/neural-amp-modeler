# Fit a rig into one A2 Lite capture

Use this offline tool when your pedal can play one A2 Lite model but your sound needs several static stages. It learns a **fixed approximation** of the whole path and checks it against audio reserved for listening. The exported mono WaveNet has 1,871 weights and plays at 48 kHz. Keep the original rig to edit its knobs or change its routing.

## Try it

Run from the trainer repository root in an isolated Python environment. You can supply your own captures and IR. For the examples and tests, put [the plugin sources](https://github.com/tone-3000/tone3000-plugin/tree/39e00606870ef0532c8020a029fde9e1d922106f) in a sibling folder named `tone3000-plugin`. The tests also accept `T3K_FIXTURES` pointing to its `test/files` directory. Without these files, the tests are skipped. The reference run used Python 3.12, PyTorch 2.7.1, NumPy and SciPy. Training works on CPU. With a CUDA build of PyTorch and a compatible GPU, add `--cuda-graph` to lower the cost of the repeated training steps.

```sh
python -m pip install numpy scipy torch
python tools/rig_to_nam/distill.py ../tone3000-plugin/test/files/a2-amp-test.nam ../tone3000-plugin/test/files/cab-ir-test.wav -o Rig.nam --steps 3000 --proof Listen
```

Open `Listen/listen.html` locally. Switch between the reference and the fitted model on the same passage. The page uses a single attenuation for both sounds. The three float WAVs retain their original levels and may exceed full scale. Turn monitoring down before auditioning a raw WAV or model.

If the fit passes, start with a fresh, empty rig at low volume and load `Rig.nam` on its own. It already includes the cabinet when one was present. Swapping it into an existing amp slot can apply the other blocks, EQ and trims a second time and cause a sudden level change. Check the output meter before switching live. You can also import the model into a compatible pedal companion. This tool does not write to hardware. Use models and recordings you have permission to adapt and share.

## Choose a source

**Serial captures.** Supply files in signal order. This mode plays raw capture levels. It cannot see a preset's saved tier, gain, EQ, calibration or output settings. The following rig turns the first amp down by 24 dB before the second amp to control how hard it drives the input. That gain is part of the target sound. Set it to the value you use, or omit it for unity.

```sh
python tools/rig_to_nam/distill.py ../tone3000-plugin/test/files/a2-amp-test.nam ../tone3000-plugin/test/files/a2-am-test-2.nam ../tone3000-plugin/test/files/cab-ir-test.wav --between-db -24 --steps 35000 --cuda-graph -o Duo.nam --proof Compare
```

- Supply one to eight stages. The last may be a mono 48 kHz cab WAV. The tool uses raw NAM levels and applies the same attenuation between every pair of NAM stages. It attenuates the cab by the inverse of its energy norm, bounded between −48 dB and unity. It applies no other level correction or trimming.
- Use standard 48 kHz A2 models in NAM file version 0.7.0. With a Lite/Full container it plays Full and starts the fit from Lite. Standalone A2 WaveNets also work. At least one capture must supply Lite weights.
- An optional `--di dry.wav` replaces the synthetic plucks and double stops with your playing. Use 4–120 seconds of mono 48 kHz audio, with varied picking throughout. Avoid repeating a loop across the training and listening sections.
- Only short cabinet responses are supported. The tool refuses stereo, IRs over two seconds and IRs with more than 0.01% of their energy after tap 4,096. Delay, reverb, modulation, pitch processing, automation and parallel routing cannot be passed as stages.

**Mix export.** Use a T3K mix v1 file in place of the stage list. This plays the embedded captures in order and uses the raw impulse, without the monitor trim. The result can be much louder than the mix preview. The same mono and duration restrictions apply. Only the v1 stage fields `type`, `name` and `data` are supported. Extra fields such as bypass, gain or tier stop the export. Embedded names are never opened as paths.

```sh
python tools/rig_to_nam/distill.py Winner.mix.json -o Winner.nam --proof Audition
```

**Printed reference.** To reproduce the measured output of a saved preset, use a matched dry recording and its exact processed version. That recording includes the processor's applied levels, EQ and cab. Both files must have the same length and start on the same sample. Only the seed's Lite weights are used. The tool cannot infer or validate the effects inside a recording. Exclude long tails, timed effects, latency offsets and moving controls before printing.

If you have the optional RigBudget tool, its `--print-only` mode creates the three files below. Use 4–120 seconds of mono 48 kHz audio and a supported static preset with at least one active A2 Lite or Lite + Full capture. Keep dry and processed files in the indicated roles. Swapping them trains the reverse mapping.

```sh
RigBudget --print-only "My rig.t3kpreset" riff.wav Training
python tools/rig_to_nam/distill.py Training/seed.nam --di Training/dry.wav --teacher Training/teacher.wav -o Print.nam --proof Check
```

## What the check means

The first 70% trains the model. A linear solve initialises its output filter, then Adam updates the network on random crops with 6,346 samples of causal history. The next 10% picks the best weights, including the initial model as a baseline. The final 20% measures the reloaded export. Input history overlaps boundaries only as needed for continuous playback. Target samples from the final region never train or select weights.

The default gate requires error-to-signal ratio (ESR) at most 0.10 and peak output at most 1.5 times the reference peak. ESR is the sum of squared waveform errors divided by the sum of squared reference samples, without shifting or matching levels. Lower is better. A score of 0.10 means error energy is one tenth of reference energy. It does not measure perceived similarity. Use `--max-esr` to choose a limit between 0 and 0.25.

If the comparison fails, the process exits with code 2 and leaves no new model. A requested proof directory still contains the report and audio. Try more steps or more representative playing. Keep the original chain if the compressed sound falls short. Two heavily driven amps in series can exceed Lite's capacity.

The comparison checks the sound before the final save. Wait for the `Wrote` message to confirm publication. Existing files and proof folders are never overwritten. The model is staged on the destination volume and published in one operation. On macOS and Linux, choose a local destination that supports hard links before copying to removable media.

## Verify the export

```sh
python -m unittest discover -s tools/rig_to_nam -v
```

For an independent playback check, build the small C wrapper against the plugin checkout's initialized A2 SIMD submodule. From a Visual Studio Developer Command Prompt use the following commands.

```bat
set simd=..\tone3000-plugin\plugin\nam-a2-engine\engines\simd
cl /nologo /LD /O2 /I%simd%\a2lite /I%simd%\a2full tools\rig_to_nam\reference.c %simd%\a2lite\nam_a2lite.c %simd%\a2full\nam_a2full.c /Femodel.dll
python tools/rig_to_nam/verify.py model.dll Rig.nam Listen ../tone3000-plugin/test/files/a2-amp-test.nam ../tone3000-plugin/test/files/cab-ir-test.wav
```

On Linux use a shared object. On macOS use `-dynamiclib` and a dylib filename.

```sh
simd=../tone3000-plugin/plugin/nam-a2-engine/engines/simd
cc -std=c11 -O3 -fPIC -shared -I"$simd/a2lite" -I"$simd/a2full" tools/rig_to_nam/reference.c "$simd/a2lite/nam_a2lite.c" "$simd/a2full/nam_a2full.c" -lm -o model.so
python tools/rig_to_nam/verify.py model.so Rig.nam Listen ../tone3000-plugin/test/files/a2-amp-test.nam ../tone3000-plugin/test/files/cab-ir-test.wav
```

The checker needs the original stage arguments, proof directory and synthetic input. It renders with the native engine, checks the original and fitted signals, and times 20 interleaved runs at 64 frames per block. Timings cover A2 playback only, excluding IR convolution, the host and the audio device. Test the final model on your actual target before relying on its CPU budget.
