// One animation loop for everything voice mode draws. It reads the live signal once per frame,
// smooths the level, and hands both to the drawers. It runs only while a drawer is registered,
// so it stops the moment voice mode ends and its components unmount.

import { getState, selectBusy } from './store'
import { getVoiceState, readVoiceSignal, voiceView } from './voice'
import type { VoiceView } from './voice'

export interface VoiceFrame {
  view: VoiceView
  level: number // 0 to 1, smoothed: fast up, slow down
  samples: Float32Array // the waveform to draw, roughly -1 to 1
  time: number
}

const samples = new Float32Array(1024)
const drawers = new Set<(frame: VoiceFrame) => void>()
let handle = 0
let level = 0

function tick(time: number): void {
  const view = voiceView(getVoiceState(), selectBusy(getState()))
  const raw = readVoiceSignal(view, samples, time)
  let target = 0
  if (raw !== null) {
    target = Math.min(1, Math.sqrt(raw / 0.1)) // speech sits around 0.02 to 0.15
  } else if (view === 'speaking') {
    // The browser's own speech synthesis gives no audio data: a calm, steady pulse instead.
    target = 0.55 + 0.25 * Math.sin(time / 520)
    for (let index = 0; index < samples.length; index += 1) {
      samples[index] = 0.05 * target * Math.sin((index / samples.length) * Math.PI * 6 - time / 260)
    }
  } else if (view === 'thinking') {
    // Almost flat, moving slowly.
    for (let index = 0; index < samples.length; index += 1) {
      samples[index] = 0.004 * Math.sin((index / samples.length) * Math.PI * 3 - time / 900)
    }
  } else {
    samples.fill(0)
  }
  level += (target - level) * (target > level ? 0.45 : 0.07)
  for (const draw of drawers) draw({ view, level, samples, time })
  handle = requestAnimationFrame(tick)
}

/** Draw on every frame while voice mode is on. Returns the function that stops it. */
export function onVoiceFrame(draw: (frame: VoiceFrame) => void): () => void {
  drawers.add(draw)
  if (!handle) handle = requestAnimationFrame(tick)
  return () => {
    drawers.delete(draw)
    if (!drawers.size) {
      cancelAnimationFrame(handle)
      handle = 0
      level = 0
    }
  }
}
