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
  function findLag(reference, signal, rate, count, label) {
    const limit = Math.round(rate * 0.1)
    const start = [], values = []
    for (let k = 0; k < 768; ++k) {
      const i = limit + Math.floor((count - 2 * limit) * (k + (k * .618034 % 1)) / 768)
      start.push(i)
      values.push(reference[i])
    }
    // Center the probe set. The signal mean then cancels in the dot product,
    // but its energy still needs the DC contribution removed at every lag.
    const dc = mean(values)
    for (let k = 0; k < values.length; ++k) values[k] -= dc
    let best = -1, lag = 0
    for (let d = -limit; d <= limit; d++) {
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

  function analyze(takes) {
    if (!takes.gear || !takes.repeat || !(takes.Lite || takes.Full))
      throw Error('Choose both gear passes and at least one model render.')
    const rate = takes.gear.rate
    const keys = ['gear', 'repeat', 'Lite', 'Full'].filter(k => takes[k])
    const tracks = keys.map(k => takes[k])
    if (tracks.some(t => t.rate !== rate)) throw Error('Export all takes at the same sample rate.')
    const count = Math.min(...tracks.map(t => t.samples.length))
    if (tracks.some(t => t.samples.length - count > rate * .2))
      throw Error('Use the same start and end markers on every track.')
    const offsets = tracks.map((t, i) => i ? findLag(takes.gear.samples, t.samples, rate, count, keys[i]) : 0)
    const start = -Math.min(...offsets)
    const end = Math.min(...tracks.map((t, i) => t.samples.length - offsets[i]))
    const length = end - start
    // Use one mean per aligned overlap so neither windowing nor audition
    // changes the residual. Keep the original buffers for clipping checks.
    const ref = takes.gear.samples.subarray(start, end)
    const refMean = mean(ref)
    const notes = []
    let refEnergy
    const audio = tracks.map((t, i) => {
      const samples = t.samples.subarray(start + offsets[i], end + offsets[i])
      const dc = i ? mean(samples) : refMean
      let energy = 0, dot = 0, peak = 0, rawPeak = 0
      for (let j = 0; j < length; j++) {
        const x = samples[j] - dc, y = ref[j] - refMean
        energy += x * x
        dot += x * y
        peak = Math.max(peak, Math.abs(x))
        rawPeak = Math.max(rawPeak, Math.abs(samples[j]))
      }
      if (energy / length < 1e-10)
        throw Error(keys[i] + ' is too quiet. Check the export.')
      if (i === 0) refEnergy = energy
      const similarity = dot / Math.sqrt(energy * refEnergy)
      if (i === 1 && similarity >= 1 - 1e-10)
        throw Error('The gear takes are identical after matching. Reamp the same DI twice.')
      if (similarity < -0.5) throw Error(keys[i] + ' appears polarity inverted. Check the signal path.')
      if (similarity < .55) throw Error('Cannot align ' + keys[i] + '. Check the same DI, clock and start markers.')
      if (rawPeak >= .999) notes.push(keys[i] + ' reaches full scale. Check for clipping.')
      const gain = Math.sqrt(refEnergy / energy)
      if (Math.abs(db(gain * gain)) > 6) notes.push(keys[i] + ' needs over 6 dB of trim. Check input levels.')
      return { samples, dc, gain, peak, offset: offsets[i], similarity }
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

  return { readWav, maxBytes, analyze, loop, db }
})()

if (typeof module !== 'undefined') module.exports = Doctor
