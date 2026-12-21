'use strict'
const byId = id => document.getElementById(id)
const titles = { gear: 'Original rig', repeat: 'Same rig again', Lite: 'A2 Lite', Full: 'A2 Full' }
const guide = byId('guide').textContent
const slots = {}
let savedSlots, report, selected
let context, sources = [], order, channel = 0
let generation = 0

function reset() {
  ++generation
  stop()
  report = null
  byId('tiers').replaceChildren()
  byId('picks').replaceChildren()
  byId('results').hidden = true
  byId('status').textContent = ''
  byId('analyze').disabled = !(slots.gear.value && slots.repeat.value && (slots.Lite.value || slots.Full.value))
}

function setSlot(key, file) {
  const slot = slots[key]
  slot.value = file
  slot.file.classList.toggle('filled', !!file)
  slot.name.textContent = file ? file.name : '+ Choose WAV'
  slot.remove.hidden = !file || !!savedSlots
  slot.input.value = ''
}

function closeDemo() {
  const original = savedSlots
  savedSlots = null
  byId('guide').textContent = guide
  byId('demo').textContent = 'Try a demo'
  for (const k in slots) setSlot(k, original[k])
  reset()
}

function change(key, file) {
  if (savedSlots) closeDemo()
  setSlot(key, file)
  reset()
}

for (const [k, title] of Object.entries(titles)) {
  const box = document.createElement('div')
  box.className = 'slot'
  const role = k === 'gear' ? 'Reference' : k === 'repeat' ? 'Repeat' : 'Model render'
  box.innerHTML = '<label class="file"><small>' + role + '</small>' + title +
    '<span>+ Choose WAV</span><input type="file" accept=".wav" aria-label="Choose ' +
    title + ' WAV"></label><button type="button" class="remove" aria-label="Remove ' + title + '" hidden>×</button>'
  const file = box.querySelector('label')
  const input = box.querySelector('input')
  const remove = box.querySelector('button')
  slots[k] = { file, input, remove, name: box.querySelector('span') }
  remove.onclick = () => change(k, null)
  input.onchange = () => { if (input.files.length) change(k, input.files[0]) }
  file.ondragover = e => { e.preventDefault(); file.classList.add('drag') }
  file.ondragleave = () => file.classList.remove('drag')
  file.ondrop = e => {
    e.preventDefault()
    file.classList.remove('drag')
    if (e.dataTransfer.files.length === 1) change(k, e.dataTransfer.files[0])
    else byId('status').textContent = 'Drop one WAV at a time.'
  }
  byId('slots').append(box)
}

// Synthetic signals with known delays and two deliberately altered phrases.
// These are examples of the workflow, never evidence of model quality.
function demoTakes() {
  const rate = 48000
  const tracks = {}
  for (const k in slots) tracks[k] = { rate, name: k + '-demo.wav', samples: new Float32Array(8 * rate) }
  const riff = [0,7,12,10,5,0,3,7,0,7,12,10,14,12,7,3]
  let seed = 12
  for (let i = 0; i < 8 * rate - 100; ++i) {
    const t = i / rate
    const u = t % .5
    const phase = 2 * Math.PI * u * 55 * 2 ** (riff[Math.floor(t * 2)] / 12)
    seed = (1664525 * seed + 1013904223) >>> 0
    const noise = seed / 4294967296 - .5
    const env = Math.min(1, u * 380, (.5 - u) * 55) * Math.exp(-u * 6)
    const note = Math.sin(phase) + .42 * Math.sin(phase * 2) + .18 * Math.sin(phase * 3)
    const gear = .55 * Math.tanh(env * note * 2.8)
    const change = t >= 2 && t < 2.5 ? 1 : t >= 5.5 && t < 6 ? .65 : 0
    tracks.gear.samples[i] = gear
    tracks.repeat.samples[i + 31] = gear * .91 + noise * .009
    tracks.Lite.samples[i + 12] = gear * .8 + env * Math.sin(phase * 6) * change * .22
    tracks.Full.samples[i + 74] = gear * 1.1 + env * Math.sin(phase * 4) * change * .042
  }
  return tracks
}

byId('demo').onclick = () => {
  if (savedSlots) return closeDemo()
  savedSlots = Object.fromEntries(Object.entries(slots).map(([k, slot]) => [k, slot.value]))
  const tracks = demoTakes()
  for (const k in tracks) setSlot(k, tracks[k])
  reset()
  byId('guide').textContent = 'Synthetic demo with two deliberate changes. These sounds were generated for practice.'
  byId('demo').textContent = 'Exit demo'
  byId('form').requestSubmit()
}

byId('form').onsubmit = async e => {
  e.preventDefault()
  reset()
  const run = generation
  const inputs = Object.entries(slots).filter(([,s]) => s.value).map(([k,s]) => [k, s.value])
  const stale = () => run !== generation
  byId('status').textContent = 'Aligning takes…'
  byId('analyze').disabled = true
  try {
    await new Promise(resolve => setTimeout(resolve, 20))
    const takes = {}
    for (const [k,file] of inputs) {
      if (stale()) return
      if (file.size > Doctor.maxBytes) throw Error(titles[k] + ' exceeds 24 MiB.')
      try {
        takes[k] = savedSlots ? file : Doctor.readWav(await file.arrayBuffer())
      } catch (error) {
        throw Error(titles[k] + ' · ' + error.message)
      }
    }
    if (stale()) return
    const results = Doctor.analyze(takes)
    for (const result of results) {
      const button = document.createElement('button')
      button.textContent = result.label
      button.onclick = () => show(result)
      byId('tiers').append(button)
    }
    byId('status').textContent = ''
    byId('results').hidden = false
    show(results[0])
    byId('review').scrollIntoView({block: 'nearest'})
  } catch (error) {
    if (!stale()) byId('status').textContent = error.message
  } finally {
    if (!stale()) byId('analyze').disabled = false
  }
}

const seconds = frames => ((frames + report.start) / report.rate).toFixed(2) + ' s'
const db = value => value <= -120 ? '≤ −120 dB' : value.toFixed(1) + ' dB'

function show(result) {
  report = result
  for (const button of byId('tiers').children) button.setAttribute('aria-pressed', button.textContent === report.label)
  byId('label').textContent = report.label
  byId('warning').textContent = report.notes.join(' ')
  byId('position').max = report.windows.length - 1
  byId('axis').replaceChildren(...Array.from({ length: 5 }, (_,i) => {
    const label = document.createElement('span')
    label.textContent = seconds(i / 4 * report.length)
    return label
  }))
  const flagged = report.windows.filter(w => w.flag).length
  byId('markers').textContent = flagged ? 'Check first' : 'No windows above threshold'
  byId('picks').replaceChildren(...report.picks.map(w => {
    const button = document.createElement('button')
    button.textContent = seconds(w.i)
    button.onclick = () => select(w)
    return button
  }))
  byId('stats').textContent = flagged + ' of ' + report.windows.filter(w => w.active).length +
    ' active windows flagged. Check first lists up to three separate passages.\n' +
    report.audio.map((t,i) => [ 'Gear', 'Repeat', report.label ][i] +
    ' · ' + t.offset + ' samples offset · ' + db(Doctor.db(t.gain ** 2)) + ' trim · ' +
    t.similarity.toFixed(3) + ' correlation').join('\n')
  select(report.picks[0] || report.windows.find(w => w.active))
}

function select(w) {
  stop()
  selected = w
  order = Math.random() < .5 ? [0,1,2] : [0,2,1]
  byId('range').textContent = seconds(w.i) + ' – ' + seconds(w.i + report.span)
  byId('position').value = report.windows.indexOf(w)
  byId('position').setAttribute('aria-valuetext', byId('range').textContent)
  byId('difference').textContent = w.active
    ? 'Repeat ' + db(w.floor) + ' · ' + report.label + ' ' + db(w.residual)
    : 'Too quiet for a reliable comparison.'
  for (const [i, button] of [...byId('picks').children].entries())
    button.setAttribute('aria-pressed', report.picks[i] === w)
  byId('key').textContent = 'Compare A and B against Gear. One is the repeat, the other is the model.'
  byId('reveal').textContent = 'Reveal'
  switchSource(0)
  draw()
}

function draw() {
  if (!report) return
  const canvas = byId('chart')
  const g = canvas.getContext('2d')
  const width = canvas.clientWidth, height = canvas.clientHeight
  const ratio = window.devicePixelRatio || 1
  canvas.width = width * ratio
  canvas.height = height * ratio
  g.scale(ratio, ratio)
  const left = 40
  const x = t => left + (width - left) * t / report.length
  const y = level => (height - 8) * Math.min(1, Math.max(0, -level / 60)) + 4
  g.fillStyle = '#363329'
  g.fillRect(x(selected.i), 0, x(report.span) - left, height)
  for (const d of [0, -20, -40, -60]) {
    g.fillStyle = '#333336'
    g.fillRect(left, y(d), width - left, 1)
    g.fillStyle = '#bbbbbe'
    g.fillText(d + ' dB', 1, Math.min(height - 4, Math.max(10, y(d) + 3)))
  }
  for (const [key, color] of [['floor','#89bfff'], ['residual','#ffec44']]) {
    g.beginPath()
    g.strokeStyle = color
    g.lineWidth = 2
    let previous = false
    for (const w of report.windows) {
      if (w.active) {
        const center = x(w.i + report.span / 2)
        if (!previous) g.moveTo(center - 1, y(w[key]))
        g.lineTo(center, y(w[key]))
      }
      previous = w.active
    }
    g.stroke()
  }
}

byId('position').oninput = e => select(report.windows[e.target.value])
byId('chart').onclick = e => {
  const time = (e.offsetX - 40) / (e.target.clientWidth - 40) * report.length - report.span / 2
  select(report.windows.reduce((a,b) => Math.abs(a.i - time) <= Math.abs(b.i - time) ? a : b))
}
window.onresize = draw

function switchSource(i) {
  channel = i
  for (const [j,button] of [...byId('sources').children].entries()) button.setAttribute('aria-pressed', i === j)
  for (const [j,voice] of sources.entries())
    voice.gain.gain.setTargetAtTime(order[i] === j ? 1 : 0, context.currentTime, .005)
}

function stop() {
  for (const {node, gain} of sources) {
    gain.gain.setTargetAtTime(0, context.currentTime, .005)
    node.stop(context.currentTime + .03)
  }
  sources = []
  byId('play').textContent = 'Play loop'
}

for (const [i,button] of [...byId('sources').children].entries()) button.onclick = () => switchSource(i)
byId('play').onclick = async () => {
  if (sources.length) return stop()
  const w = selected
  try {
    context ||= new AudioContext()
    await context.resume()
    if (!report || selected !== w || sources.length) return
    sources = Doctor.loop(report, selected).map((samples, i) => {
      const node = context.createBufferSource()
      node.buffer = context.createBuffer(1, samples.length, report.rate)
      node.buffer.copyToChannel(samples, 0)
      node.loop = true
      const gain = context.createGain()
      gain.gain.value = i === order[channel] ? 1 : 0
      node.connect(gain).connect(context.destination)
      return { node, gain }
    })
    const start = context.currentTime + .03
    for (const { node } of sources) node.start(start)
    byId('play').textContent = 'Stop'
  } catch {
    byId('status').textContent = 'Audio playback failed. Check your output device and browser settings.'
  }
}
byId('reveal').onclick = () => {
  if (byId('reveal').textContent === 'Shuffle') return select(selected)
  const names = ['Gear','Repeat','A2 ' + report.label]
  byId('key').textContent = 'A is ' + names[order[1]] + '. B is ' + names[order[2]] + '.'
  byId('reveal').textContent = 'Shuffle'
}
window.onpagehide = stop

// Keep the sweep separate from the comparison, including demo files and
// pending reads. Only the File objects survive a real sweep calculation.
function setupSweep() {
  const knob = byId('knob'), add = byId('add'), plan = byId('plan')
  const headline = byId('recommendation'), reason = byId('reason')
  const hint = reason.textContent
  const notice = byId('notice')
  let inputs = [], example = false, revision = 0

  function sweepHint() {
    if (example) return 'Synthetic sweep. Clear it to use your own files.'
    return inputs.length === 12
      ? '12 takes loaded. To add another WAV, remove a take far from the setting you want to record.' : ''
  }

  function invalidate() {
    ++revision
    byId('clear').hidden = !inputs.length
    byId('example').hidden = !!inputs.length
    add.hidden = example || inputs.length === 12
    plan.disabled = inputs.length < 2
    headline.textContent = 'Next capture'
    reason.textContent = hint
    notice.textContent = sweepHint()
    byId('evidence').hidden = true
  }

  function append(file, position) {
    const row = document.createElement('div')
    row.className = 'row'
    row.innerHTML = '<label><span></span><input type="number" required min="0" max="10" step="0.1" placeholder="0–10"></label>' +
      '<button type="button">×</button>'
    const input = row.querySelector('input'), remove = row.querySelector('button')
    row.querySelector('span').textContent = file.name
    row.title = file.name
    if (position !== undefined) input.value = position
    remove.setAttribute('aria-label', 'Remove ' + file.name)
    remove.onclick = () => {
      inputs = inputs.filter(item => item.input !== input)
      if (!inputs.length) example = false
      row.remove()
      invalidate()
    }
    inputs.push({ input, file })
    byId('takes').append(row)
  }

  byId('clear').onclick = () => {
    inputs = []
    example = false
    byId('takes').replaceChildren()
    invalidate()
  }
  byId('wavs').onchange = e => {
    const files = Array.from(e.target.files)
    e.target.value = ''
    invalidate()
    if (inputs.length + files.length > 12) {
      notice.textContent = 'Add up to 12 reamps in total.'
      return
    }
    for (const file of files) append(file)
    invalidate()
  }
  byId('example').onclick = () => {
    example = true
    const { samples, rate } = demoTakes().gear
    for (const [position, drive] of [[0, .5], [4, .7], [6, .9], [8, 1.75], [10, 2]]) {
      append({ name: 'Synthetic ' + position, rate, samples: samples.map(x => .6 * Math.tanh(x * drive)) }, position)
    }
    invalidate()
    byId('sweep').requestSubmit()
  }

  function showPlan({ points, next, viaNeighbors }) {
    const middle = points[Math.floor(points.length / 2)].position.toFixed(1)
    byId('alignment').textContent = 'Offsets in samples from ' + middle + '. ' + (viaNeighbors
      ? 'Each correlation is with the next position toward ' + middle + '. Check timing across the sweep.'
      : 'Correlations use the same reference.')
    headline.textContent = next ? 'Record ' + knob.value.trim() + ' at ' + next.position.toFixed(1)
      : 'Covered from ' + points[0].position.toFixed(1) + ' to ' + points.at(-1).position.toFixed(1)
    if (!next) {
      reason.textContent = 'Every tenth in this interval is recorded. Add a take outside it to explore a wider range.'
    } else {
      const gap = next.left.toFixed(1) + ' and ' + next.right.toFixed(1)
      reason.textContent = next.witness
        ? 'The highest estimated midpoint error is between ' + gap + '. Holding out ' +
          next.witness.position.toFixed(1) + ' gave ' + db(next.witness.error) + ' of measured error.'
        : 'Split the widest gap between ' + gap + '. ' + (points.length === 2
          ? 'Two takes cannot measure interpolation error yet.' : 'No open gap has a neighboring error above −80 dB.')
    }
    byId('measurements').replaceChildren(...points.map(point => {
      const row = document.createElement('tr')
      for (const text of [point.position.toFixed(1), point.offset, point.similarity.toFixed(3),
        point.error === null ? '—' : db(point.error)]) row.insertCell().textContent = text
      return row
    }))
    byId('evidence').hidden = false
    headline.scrollIntoView({ block: 'nearest' })
  }

  byId('sweep').oninput = invalidate
  byId('sweep').onsubmit = async e => {
    e.preventDefault()
    invalidate()
    const run = revision
    plan.disabled = true
    notice.textContent = 'Aligning reamps…'
    try {
      await new Promise(resolve => setTimeout(resolve, 20))
      const tracks = []
      for (const { input, file } of inputs) {
        if (run !== revision) return
        try {
          if (file.size > Doctor.maxBytes) throw Error('File exceeds 24 MiB.')
          const track = example ? file : Doctor.readWav(await file.arrayBuffer())
          tracks.push({ ...track, position: input.valueAsNumber })
        } catch (error) {
          throw Error(file.name + ' · ' + error.message)
        }
      }
      if (run !== revision) return
      const result = Doctor.plan(tracks)
      notice.textContent = sweepHint()
      showPlan(result)
    } catch (error) {
      if (run === revision) notice.textContent = error.message
    } finally {
      if (run === revision) plan.disabled = false
    }
  }
}

setupSweep()
