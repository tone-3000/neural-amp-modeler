// Classic script so that the tool also works when opened directly from disk.
'use strict'
const Doctor = (() => {
  const maxBytes = 24 * 1024 * 1024
  const db = ratio => 10 * Math.log10(Math.max(1e-12, ratio))

  function readWav(bytes) {
    const v = new DataView(bytes)
    const word = i => v.getUint16(i, true)
    const size = i => v.getUint32(i, true)
    const tag = i => String.fromCharCode(...new Uint8Array(bytes, i, 4))
    if (v.byteLength < 44 || v.byteLength > maxBytes || tag(0) !== 'RIFF' || tag(8) !== 'WAVE')
      throw Error('Use an uncompressed mono WAV up to 24 MiB.')
    const end = size(4) + 8
    if (end > v.byteLength) throw Error('The WAV is truncated.')
    let data, length, format, step, rate
    for (let i = 12; i + 8 <= end;) {
      const n = size(i + 4)
      const p = i + 8
      if (p + n > end) throw Error('The WAV contains an incomplete chunk.')
      if (tag(i) === 'fmt ') {
        if (n < 16 || rate !== undefined) throw Error('Invalid WAV format header.')
        if (word(p + 2) !== 1) throw Error('Export a mono track, with no stereo processing.')
        format = word(p)
        if (format === 65534 && n >= 40 && word(p + 16) >= 22) {
          const guid = [0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]
          if (guid.every((x, j) => x === v.getUint8(p + 28 + j))) format = size(p + 24)
        }
        rate = size(p + 4)
        step = word(p + 14) / 8
        if (![44100, 48000, 88200, 96000].includes(rate)) throw Error('Use 44.1, 48, 88.2 or 96 kHz.')
        if (word(p + 12) !== step || !(format === 1 && [2,3,4].includes(step) || format === 3 && step === 4))
          throw Error('Export 16, 24 or 32-bit PCM or 32-bit float WAV.')
      } else if (tag(i) === 'data') {
        if (data !== undefined) throw Error('Use one continuous recording.')
        data = p
        length = n
      }
      i = p + n + n % 2
    }
    if (!rate || !length || length % step || length / step < rate || length / step > 60 * rate)
      throw Error('Choose a WAV between 1 and 60 seconds long.')
    const samples = new Float32Array(length / step)
    for (let i = 0, p = data; i < samples.length; i++, p += step) {
      const x = format === 3 ? v.getFloat32(p, true)
        : step === 2 ? v.getInt16(p, true) / 32768
        : step === 3 ? (v.getInt16(p + 1, true) * 256 + v.getUint8(p)) / 8388608
        : v.getInt32(p, true) / 2147483648
      if (!Number.isFinite(x) || Math.abs(x) > 16) throw Error('Invalid or excessively hot samples.')
      samples[i] = x
    }
    return { rate, samples }
  }

  // Spread the probes across the take. A regular stride can alias to silence.
  function findLag(reference, signal, rate, count, label, near) {
    const limit = Math.round(rate * 0.1)
    const start = [], values = []
    const probes = near === undefined ? 768 : 32768
    for (let k = 0; k < probes; ++k) {
      const i = limit + Math.floor((count - 2 * limit) * (k + (k * .618034 % 1)) / probes)
      start.push(i)
      values.push(reference[i])
    }
    // Center the probe set. The signal mean then cancels in the dot product,
    // but its energy still needs the DC contribution removed at every lag.
    const dc = mean(values)
    for (let k = 0; k < values.length; ++k) values[k] -= dc
    let best = -1, lag = 0
    const first = near === undefined ? -limit : Math.max(-limit, near - 16)
    const last = near === undefined ? limit : Math.min(limit, near + 16)
    for (let d = first; d <= last; d++) {
      let dot = 0, norm = 0, sum = 0
      for (let k = 0; k < start.length; ++k) {
        const y = signal[start[k] + d]
        dot += values[k] * y
        norm += y * y
        sum += y
      }
      norm -= sum * sum / start.length
      const score = norm > 0 ? Math.abs(dot) / Math.sqrt(norm) : 0
      if (score > best || (score === best && Math.abs(d) < Math.abs(lag))) {
        best = score
        lag = d
      }
    }
    if (Math.abs(lag) === limit) throw Error(label + ' is at the alignment limit. Trim the leading silence.')
    return lag
  }

  function mean(samples) {
    let sum = 0
    for (let j = 0; j < samples.length; ++j) sum += samples[j]
    return sum / samples.length
  }

  class LowCorrelation extends Error {}

  function align(tracks, keys, reference = 0, neighbors = false) {
    const { rate } = tracks[reference]
    if (tracks.some(t => t.rate !== rate)) throw Error('Export all takes at the same sample rate.')
    const count = Math.min(...tracks.map(t => t.samples.length))
    if (tracks.some(t => t.samples.length - count > rate * .2))
      throw Error('Use the same start and end markers on every track.')
    // On a retry, walk outwards from the middle. Accumulate pairwise delays
    // in the original sample coordinates before taking one shared overlap.
    const sources = tracks.map((_,i) => neighbors ? i + Math.sign(reference - i) : reference)
    const offsets = tracks.map((t,i) => {
      if (i === reference) return 0
      const source = tracks[sources[i]].samples
      const lag = findLag(source, t.samples, rate, count, keys[i])
      // Use denser probes locally before summing delays along a chain.
      return neighbors ? findLag(source, t.samples, rate, count, keys[i], lag) : lag
    })
    if (neighbors) {
      for (let i = reference - 1; i >= 0; --i) offsets[i] += offsets[i + 1]
      for (let i = reference + 1; i < tracks.length; ++i) offsets[i] += offsets[i - 1]
      const outside = offsets.findIndex(d => Math.abs(d) >= Math.round(rate * .1))
      if (outside >= 0) throw Error(keys[outside] + ' exceeds the alignment limit. Trim the leading silence.')
    }
    const start = -Math.min(...offsets)
    const end = Math.min(...tracks.map((t, i) => t.samples.length - offsets[i]))
    const length = end - start
    // Use one mean per aligned overlap so neither windowing nor audition
    // changes the residual. Keep the original buffers for clipping checks.
    const audio = tracks.map((t, i) => {
      const samples = t.samples.subarray(start + offsets[i], end + offsets[i])
      const dc = mean(samples)
      let energy = 0, peak = 0, rawPeak = 0
      for (let j = 0; j < length; j++) {
        const x = samples[j] - dc
        energy += x * x
        peak = Math.max(peak, Math.abs(x))
        rawPeak = Math.max(rawPeak, Math.abs(samples[j]))
      }
      if (!Number.isFinite(energy) || energy / length < 1e-10)
        throw Error(keys[i] + ' is too quiet. Check the export.')
      return { samples, dc, energy, rawPeak, peak, offset: offsets[i], similarity: 1 }
    })
    audio.forEach((take, i) => {
      if (i === reference) return
      const ref = audio[sources[i]]
      let dot = 0
      for (let j = 0; j < length; j++)
        dot += (take.samples[j] - take.dc) * (ref.samples[j] - ref.dc)
      take.similarity = dot / Math.sqrt(take.energy * ref.energy)
      if (take.similarity < -.5) throw Error(keys[i] + ' appears polarity inverted. Check the signal path.')
      if (take.similarity < (neighbors ? .75 : .55))
        throw new LowCorrelation('Cannot align ' + keys[i] + (neighbors ? ' with ' + keys[sources[i]] : '') +
          '. Check the same DI, clock and start markers.')
    })
    return { audio, start, rate }
  }

  function analyze(takes) {
    if (!takes.gear || !takes.repeat || !(takes.Lite || takes.Full))
      throw Error('Choose both gear passes and at least one model render.')
    const keys = ['gear', 'repeat', 'Lite', 'Full'].filter(k => takes[k])
    const { audio, start, rate } = align(keys.map(k => takes[k]), keys)
    if (audio[1].similarity >= 1 - 1e-10)
      throw Error('The gear takes are identical after matching. Reamp the same DI twice.')
    const refEnergy = audio[0].energy
    const notes = []
    audio.forEach((take, i) => {
      if (take.rawPeak >= .999) notes.push(keys[i] + ' reaches full scale. Check for clipping.')
      take.gain = Math.sqrt(refEnergy / take.energy)
      if (Math.abs(db(take.gain ** 2)) > 6) notes.push(keys[i] + ' needs over 6 dB of trim. Check input levels.')
    })
    // Both models use the exact same reference, repeat, trims and time range.
    return keys.slice(2).map((label, i) => measure(label, [audio[0], audio[1], audio[i + 2]],
      rate, start, refEnergy, notes.slice()))
  }

  function measure(label, audio, rate, start, refEnergy, notes) {
    const [gear, repeat, model] = audio
    const length = gear.samples.length
    const span = rate / 2, hop = span / 2
    const windows = []
    for (let i = 0; ; i += hop) {
      i = Math.min(i, length - span)
      let signal = 0, baseline = 0, error = 0
      for (let j = i; j < i + span; ++j) {
        const r = gear.samples[j] - gear.dc
        signal += r * r
        baseline += ((repeat.samples[j] - repeat.dc) * repeat.gain - r) ** 2
        error += ((model.samples[j] - model.dc) * model.gain - r) ** 2
      }
      // Ignore pauses, where dividing by a very small reference is misleading.
      const active = signal / span >= Math.max(1e-8, refEnergy / length * .001)
      const floor = db(baseline / (signal || 1))
      const residual = db(error / (signal || 1))
      const flag = active && residual > -45 && residual - floor > 3
      windows.push({ i, active, floor, residual, flag, excess: (error - baseline) / (signal || 1) })
      if (i + span === length) break
    }
    if (!windows.some(w => w.active)) throw Error('The gear signal is too quiet to review.')
    const ranked = windows.filter(w => w.flag).sort((a,b) => b.excess - a.excess)
    const picks = []
    for (const w of ranked) {
      if (picks.every(p => Math.abs(p.i - w.i) >= span)) picks.push(w)
      if (picks.length === 3) break
    }
    if (windows.some(w => w.active && w.floor > -15))
      notes.push('The two hardware passes vary a lot. Check timing, noise and modulation before judging the model.')
    return { label, rate, audio, start, span, length, windows, picks, notes }
  }

  // Each comparison uses one fixed trim over the whole riff. Leave headroom
  // on all three paths and apply the same taper to both ends of each loop.
  function loop(result, window) {
    const { audio, length, rate, span } = result
    const n = Math.min(rate * 2, length)
    const begin = Math.max(0, Math.min(length - n, window.i - (n - span) / 2))
    const scale = Math.min(.25, .6 / Math.max(...audio.map(t => t.peak * t.gain)))
    return audio.map(({samples, dc, gain}) => Float32Array.from(samples.subarray(begin, begin + n),
      (x, j) => (x - dc) * scale * gain * Math.min(1, j / (.01 * rate), (n - 1 - j) / (.01 * rate))))
  }

  // Hold out one measured position. Interpolate the actual waveforms in
  // proportion to dial distance, preserving any change in output level.
  function heldOutError(left, target, right, fraction) {
    let error = 0
    for (let j = 0; j < target.samples.length; ++j) {
      const a = left.samples[j] - left.dc
      const b = right.samples[j] - right.dc
      const predicted = a + fraction * (b - a)
      error += (predicted - (target.samples[j] - target.dc)) ** 2
    }
    return error / target.energy
  }

  function plan(takes) {
    if (takes.length < 2 || takes.length > 12) throw Error('Choose 2 to 12 reamps.')
    if (takes.some(({ position }) => !Number.isFinite(position) || position < 0 ||
      position > 10 || !Number.isInteger(position * 10)))
      throw Error('Enter every position from 0 to 10 in steps of 0.1.')
    const tracks = takes.slice().sort((a,b) => a.position - b.position)
    const ticks = tracks.map(t => t.position * 10)
    if (new Set(ticks).size !== ticks.length) throw Error('Use only one take per position.')
    const keys = tracks.map(t => 'Position ' + t.position.toFixed(1))
    // Reject bad input before lag estimation, especially a silent anchor
    // that would otherwise make every other take look like the problem.
    tracks.forEach(({ samples, rate }, i) => {
      if (rate !== tracks[0].rate) throw Error(keys[i] + ' must use the same sample rate as ' + keys[0] + '.')
      if (!(samples instanceof Float32Array) || !Number.isFinite(rate) || rate <= 0 ||
          samples.length < rate || samples.length > rate * 60)
        throw Error(keys[i] + ' needs a 1–60 second WAV. Check the export markers.')
      let sum = 0, squares = 0
      for (let j = 0; j < samples.length; ++j) {
        const x = samples[j]
        if (!Number.isFinite(x)) throw Error(keys[i] + ' contains invalid samples. Check the export.')
        if (Math.abs(x) >= .999) throw Error(keys[i] + ' reaches full scale. Re-record with headroom.')
        sum += x
        squares += x * x
      }
      if (squares / samples.length - (sum / samples.length) ** 2 < 1e-8)
        throw Error(keys[i] + ' is too quiet. Check the export.')
    })
    const reference = Math.floor(tracks.length / 2)
    let audio, viaNeighbors = false
    try {
      audio = align(tracks, keys, reference).audio
    } catch (error) {
      if (!(error instanceof LowCorrelation) || tracks.length < 4) throw error
      audio = align(tracks, keys, reference, true).audio
      viaNeighbors = true
    }
    const points = audio.map(({ samples, energy, offset, similarity }, i) => {
      if (energy / samples.length < 1e-8) throw Error(keys[i] + ' is too quiet. Check the export.')
      for (let k = 0; k < i; ++k) {
        if (samples.every((x,j) => x === audio[k].samples[j]))
          throw Error(keys[i] + ' duplicates ' + keys[k] + '. Record each setting separately.')
      }
      return { position: tracks[i].position, offset, similarity, error: null }
    })

    // For a locally quadratic response the interpolation residual scales
    // with the product of distances to the two bracketing positions.
    const curvature = ticks.map((x, i) => {
      if (!i || i === ticks.length - 1) return 0
      const left = x - ticks[i - 1], right = ticks[i + 1] - x
      const ratio = heldOutError(audio[i - 1], audio[i], audio[i + 1], left / (left + right))
      points[i].error = db(ratio)
      return ratio < 1e-8 ? 0 : Math.sqrt(ratio) / (left * right)
    })
    let next = null
    for (let i = 1; i < ticks.length; ++i) {
      const a = ticks[i - 1], b = ticks[i]
      if (b - a < 2) continue
      const mid = Math.floor((a + b) / 2)
      const witness = curvature[i - 1] >= curvature[i] ? i - 1 : i
      const score = curvature[witness] * (mid - a) * (b - mid)
      if (!next || score > next.score || (score === next.score && b - a > next.width)) {
        next = { position: mid / 10, left: a / 10, right: b / 10, width: b - a,
          score, witness: score ? points[witness] : null }
      }
    }
    return { points, next, viaNeighbors }
  }

  return { readWav, maxBytes, analyze, loop, db, plan }
})()

if (typeof module !== 'undefined') module.exports = Doctor
