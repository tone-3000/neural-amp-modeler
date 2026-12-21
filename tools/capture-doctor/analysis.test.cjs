'use strict'
const { test } = require('node:test')
const assert = require('node:assert/strict')
const { readWav, analyze, loop, plan } = require('./analysis.js')

function wav(bits, floating = false, extended = false) {
  const size = extended ? 68 : 44
  const buffer = new ArrayBuffer(size + 48000 * bits / 8)
  const b = Buffer.from(buffer)
  b.write('RIFF')
  b.writeUInt32LE(buffer.byteLength - 8, 4)
  b.write('WAVEfmt ', 8)
  b.writeUInt32LE(extended ? 40 : 16, 16)
  b.writeUInt16LE(extended ? 65534 : floating ? 3 : 1, 20)
  b.writeUInt16LE(1, 22)
  b.writeUInt32LE(48000, 24)
  b.writeUInt32LE(48000 * bits / 8, 28)
  b.writeUInt16LE(bits / 8, 32)
  b.writeUInt16LE(bits, 34)
  if (extended) {
    b.writeUInt16LE(22, 36)
    b.writeUInt16LE(bits, 38)
    b.writeUInt32LE(floating ? 3 : 1, 44)
    b.set([0,0,16,0,128,0,0,170,0,56,155,113], 48)
  }
  b.write('data', size - 8)
  b.writeUInt32LE(buffer.byteLength - size, size - 4)
  if (floating) b.writeFloatLE(-.75, size)
  else b.writeIntLE(-.75 * 2 ** (bits - 1), size, bits / 8)
  return buffer
}

test('reads PCM including signed 24-bit and float, classic and extensible', () => {
  for (const ext of [true,false]) {
    for (const bits of [16,24,32]) {
      const t = readWav(wav(bits, false, ext))
      assert.equal(t.rate, 48000)
      assert.equal(t.samples.length, 48000)
      assert.equal(t.samples[0], -.75)
    }
    assert.equal(readWav(wav(32, true, ext)).samples[0], -.75)
  }
})

test('rejects compressed, stereo, invalid sizes and non-finite floats', () => {
  for (const [offset, value] of [[22,2],[20,6],[24,3],[40,222222]]) {
    const data = wav(16)
    Buffer.from(data).writeUInt32LE(value, offset)
    assert.throws(() => readWav(data))
  }
  const bad = wav(32, true)
  Buffer.from(bad).writeFloatLE(NaN, 44)
  assert.throws(() => readWav(bad), /Invalid/)
  assert.throws(() => readWav(wav(24).slice(0, -1)), /truncated/)
  assert.throws(() => readWav(new ArrayBuffer(16)), /WAV/)
})

function fixture(rate = 48000) {
  let seed = 41
  const noise = () => ((seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296 - .5)
  const gear = Float32Array.from({ length: 4 * rate }, (_, i) =>
    .21 * Math.sin(i * .05) + .17 * Math.sin(i * .13) + .22 * noise())
  const track = (lag, gain, error) => ({ rate, samples: Float32Array.from(gear, (_,i) =>
    gain * ((gear[i - lag] || 0) + error(i - lag))) })
  return { gear: { rate, samples: gear },
    repeat: track(316, .8, () => noise() * .004),
    Lite: track(-132, 1.4, i => i >= rate * 2 && i < rate * 2.5 ? noise() * .15 : 0),
    Full: track(512, .5, () => 0) }
}

test('integer delays and one global gain per track, same comparison window across tiers', () => {
  for (const rate of [44100,48000,96000]) {
    const [lite,full] = analyze(fixture(rate))
    assert.deepEqual(lite.audio.map(t => t.offset), [0,316,-132])
    assert.equal(full.audio[2].offset, 512)
    assert.equal(lite.start, 132)
    assert.equal(lite.length, 4 * rate - 644)
    assert.equal(lite.length, full.length)
    assert.equal(lite.audio[1], full.audio[1])
    assert.ok(Math.abs(lite.audio[1].gain - 1.25) < .001)
    assert.equal(full.audio[2].gain, 2)
    assert.ok(Math.abs((lite.picks[0].i + lite.start) / rate - 2) < .01)
    assert.deepEqual(full.picks, [])
    assert.ok(full.windows.every(w => w.residual === -120))
  }
})

test('an error that stays within repeat variability is not flagged', () => {
  const t = fixture()
  const [r] = analyze({ ...t, Lite: t.repeat, Full: null })
  assert.equal(r.label, 'Lite')
  assert.deepEqual(r.picks, [])
})

test('full alone works and loop uses the same content, headroom and edge taper on every path', () => {
  const [r] = analyze({ ...fixture(), Lite: null })
  assert.equal(r.label, 'Full')
  const excerpt = loop(r, r.windows.at(-1))
  assert.deepEqual(excerpt[0], excerpt[2])
  for (const signal of excerpt) {
    assert.equal(signal.length, 96000)
    assert.ok(signal[0] === 0 && signal.at(-1) === 0)
    assert.ok(signal.every(x => Math.abs(x) <= .600001))
  }
})

test('stale or invalid comparisons are rejected', () => {
  const data = fixture()
  assert.throws(() => analyze({}), /Choose/)
  assert.throws(() => analyze({ ...data, repeat: data.gear }), /identical/)
  assert.throws(() => analyze({ ...data, repeat: { ...data.gear, samples: data.gear.samples.map(x => x * .25) } }), /identical/)
  assert.throws(() => analyze({ ...data, Full: {rate:44100} }), /sample rate/)
  const replace = samples => analyze({ ...data, Lite: { rate:48000, samples } })
  assert.throws(() => replace(new Float32Array(40000)), /markers/)
  assert.throws(() => replace(data.gear.samples.map(x => -x)), /polarity/)
  assert.throws(() => replace(data.gear.samples.map(() => .25)), /quiet/)
  assert.throws(() => replace(data.gear.samples.map((_,i) => Math.sin(i * .08))), /Cannot align/)
  assert.throws(() => replace(data.gear.samples.map((_,i,a) => a[i - 4800] || 0)), /alignment limit/)
})

test('high level, large trim and a variable repeat are reported independently', () => {
  const data = fixture()
  data.repeat.samples = data.repeat.samples.map((x, i) => x + .08 * Math.sin(i * .031))
  data.Full.samples = data.Full.samples.map(x => x * 7)
  const [,r] = analyze(data)
  assert.ok(r.notes.some(s => s.includes('Full reaches full scale')))
  assert.ok(r.notes.some(s => s.includes('Full needs over 6 dB')))
  assert.ok(r.notes.some(s => s.includes('vary a lot')))
  assert.equal(r.picks.length, 0)
})

test('a 0.001 bias on a 0.1 RMS render leaves a matched loop and no flagged windows', () => {
  const data = fixture()
  data.Full.samples = data.Full.samples.map(x => x + .001)
  const [r] = analyze({ ...data, Lite: null })
  assert.equal(r.audio[2].offset, 512)
  assert.ok(r.windows.every(w => !w.flag && w.residual < -110), String(r.windows[0].residual))
  assert.ok(Math.abs(r.audio[2].gain - 2) < 1e-6)
  const [gear, , model] = loop(r, r.windows[2])
  assert.ok(model.every((x,j) => Math.abs(x - gear[j]) < 1e-7))
})

test('a shared recording bias cannot make unrelated takes pass alignment', () => {
  const data = fixture()
  data.gear.samples = data.gear.samples.map(x => x + .5)
  data.repeat.samples = data.repeat.samples.map(x => x + .5)
  data.Full.samples = data.Full.samples.map((_,i) => .5 + .13 * Math.sin(i * .08))
  assert.throws(() => analyze({ ...data, Lite: null }), /Cannot align Full/)
})

test('different DC offsets preserve real errors, delay estimates and original peak warnings', () => {
  const data = fixture()
  for (const [k, bias] of Object.entries({ gear: .4, repeat: -.5, Lite: .15, Full: .9 }))
    data[k].samples = data[k].samples.map(x => x + bias)
  const [lite,full] = analyze(data)
  assert.deepEqual(lite.audio.map(t => t.offset), [0,316,-132])
  assert.ok(Math.abs((lite.picks[0].i + lite.start) / lite.rate - 2) < .01)
  assert.equal(full.picks.length, 0)
  assert.ok(full.notes.some(s => s.includes('Full reaches full scale')))
})

const dry = fixture(44100).gear.samples.subarray(0, 44100)
function reamp(position, level, delay = 0, bias = 0) {
  const samples = Float32Array.from(dry, (_,i) => (dry[i - delay] || 0) * level + bias)
  return { position, rate: 44100, samples }
}

test('a measured bend outranks a wider gap, preserving level, delay and unequal spacing', () => {
  const takes = [reamp(0, .25, -31), reamp(4, .35, 7, .07), reamp(6, .45),
    reamp(8, .8, 41), reamp(10, .9, -50, -.12)]
  const result = plan(takes)
  assert.deepEqual(result, plan(takes.reverse()))
  assert.deepEqual(result.points.map(p => p.offset), [-31, 7, 0, 41, -50])
  assert.equal(result.points[0].error, null)
  assert.equal(result.points.at(-1).error, null)
  const expected = 20 * Math.log10(((.25 + .45 * 2) / 3 - .35) / .35)
  assert.ok(Math.abs(result.points[1].error - expected) < .001)
  assert.equal(result.next.witness.position, 6)
  assert.equal(result.next.position, 5)
  assert.deepEqual([result.next.left, result.next.right], [4, 6])
  // Same positions, a level response that varies linearly across the sweep.
  const linear = plan(takes.map(t => reamp(t.position, .25 + t.position * .05)))
  assert.equal(linear.next.position, 2)
  assert.equal(linear.next.witness, null)
})

test('waveform changes matter even when the signal level stays similar', () => {
  const takes = [1, 4, 6, 8, 10].map(x => reamp(x, .8 + x * .001))
  takes[2].samples = takes[2].samples.map((x, i) => x + .04 * Math.sin(i * .123))
  const result = plan(takes)
  assert.ok(result.points[2].error > -20)
  assert.equal(result.next.witness.position, 6)
  assert.equal(result.next.position, 5)
})

test('two positions give a midpoint only, including odd gaps and exhausted resolution', () => {
  const result = plan([reamp(1.2, .5), reamp(4.5, 1)])
  assert.equal(result.next.position, 2.8)
  assert.equal(result.next.witness, null)
  assert.ok(result.points.every(p => p.error === null))
  assert.equal(plan([reamp(7.8, .5), reamp(7.9, 1)]).next, null)
})

test('invalid sweeps fail before recommending another position', () => {
  const low = reamp(0, .4), high = reamp(8, .9)
  assert.throws(() => plan([low]), /2 to 12/)
  assert.throws(() => plan(Array(13).fill(low)), /2 to 12/)
  for (const position of [-1, 10.1, 1.01, NaN, undefined, null, '1'])
    assert.throws(() => plan([low, { ...high, position }]), /position/)
  assert.throws(() => plan([low, { ...high, position: 0 }]), /one take per position/)
  assert.throws(() => plan([low, high, reamp(10, .4, 18)]), /duplicates/)
  assert.throws(() => plan([low, reamp(7, 0)]), /quiet/)
  assert.throws(() => plan([low, reamp(7, 3)]), /full scale/)
  assert.throws(() => plan([low, reamp(7, -.5)]), /polarity/)
  assert.throws(() => plan([low, { ...high, rate: 48000 }]), /sample rate/)
  assert.throws(() => plan([low, { ...high, samples: dry.slice(0, 22050) }]), /markers/)
  assert.throws(() => plan([low, { ...high, samples: dry.map((_,i) => .2 * Math.sin(i * .03)) }]), /Cannot align/)
  const quiet = reamp(4, .0001, 0, .4)
  assert.throws(() => plan([low, quiet, high]), /Position 4.0 is too quiet/)
  quiet.samples[1000] = NaN
  assert.throws(() => plan([low, quiet, high]), /Position 4.0 contains invalid samples/)
  assert.throws(() => plan([low, { ...high, samples: null }]), /Position 8.0 needs/)
})

test('a dynamic riff can align from clean to saturated through verified neighbors', () => {
  const rate = 44100
  let seed = 41
  const guitar = Float32Array.from({ length: 2 * rate }, (_,i) => {
    const t = (i / rate) % .25
    const phase = 2 * Math.PI * (82 + Math.floor(i / rate * 4) * 11) * t
    seed = (1664525 * seed + 1013904223) >>> 0
    const attack = (seed / 4294967296 - .5) * Math.exp(-t * 60)
    const intensity = [.08, .1, 1, .05, .02, .08, .06, .04][Math.floor(i / rate * 4)]
    return intensity * Math.exp(-t * 19) * (Math.sin(phase) + .3 * Math.sin(phase * 2.01) + attack)
  })
  const sweep = [.5, 3, 15, 80, 120, 200, 320].map((gain, i) => ({
    position: i, rate, samples: guitar.map((_,j) => .45 * Math.tanh(gain * (guitar[j - 7 * i] || 0)))
  }))
  // The extreme is below the direct correlation limit. Compare and a
  // two-take sweep must both refuse it without bridging recordings.
  assert.throws(() => plan([sweep[0], sweep[3]]), /Cannot align/)
  assert.throws(() => analyze({ gear: sweep[3], repeat: sweep[4], Lite: sweep[0] }), /Cannot align Lite/)
  const result = plan(sweep)
  assert.equal(result.viaNeighbors, true)
  assert.deepEqual(result.points.map(p => p.offset), [-21, -14, -7, 0, 7, 14, 21])
  assert.ok(result.points.every(p => p.similarity >= .75))
  assert.equal(result.next.position, .5)
  const unrelated = { ...sweep[6], samples: guitar.map((_,i) => .2 * Math.sin(i * .137)) }
  assert.throws(() => plan([...sweep.slice(0, 6), unrelated]), /Cannot align Position 6.0/)
})

test('short pairwise delays cannot bypass the 100 ms cumulative limit', () => {
  let seed = 41
  const noise = Float32Array.from({ length: 44100 }, () =>
    ((seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296 - .5))
  const takes = [0, 0, 0, 2200, 4500].map((lag, position) => ({
    rate: 44100, position, samples: noise.map((_,j) => (noise[j - lag] || 0) * (.3 + position * .1))
  }))
  assert.throws(() => plan(takes), /Position 4.0 exceeds the alignment limit/)
})

test('a full sweep suggests an unrecorded setting inside its measured range', () => {
  const takes = Array.from({ length: 12 }, (_,i) => reamp(i / 2, .5 + i * .01))
  const result = plan(takes)
  assert.equal(result.viaNeighbors, false)
  assert.equal(result.next.position, .2)
  assert.equal(result.points.length, 12)
})
