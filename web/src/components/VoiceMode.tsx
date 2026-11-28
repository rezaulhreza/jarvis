// Voice mode: an outline around the window that follows the voice, and the voice bar that takes
// the place of the message box. The accent colour is the only decoration.

import { useEffect, useRef, useSyncExternalStore } from 'react'
import clsx from 'clsx'
import { canUseCamera, toggleCamera, useCamera } from '../lib/camera'
import { selectBusy, useStore } from '../lib/store'
import { stopVoice, toggleMute, useVoice, voiceView } from '../lib/voice'
import type { VoiceView } from '../lib/voice'
import { onVoiceFrame } from '../lib/voiceFrames'

const LABELS: Record<VoiceView, string> = { listening: 'Listening', thinking: 'Thinking', speaking: 'Speaking', muted: 'Muted' }

function subscribeMotion(listener: () => void): () => void {
  const query = window.matchMedia('(prefers-reduced-motion: reduce)')
  query.addEventListener('change', listener)
  return () => query.removeEventListener('change', listener)
}
const useReducedMotion = () => useSyncExternalStore(subscribeMotion, () => window.matchMedia('(prefers-reduced-motion: reduce)').matches)

function subscribeResize(listener: () => void): () => void {
  window.addEventListener('resize', listener)
  return () => window.removeEventListener('resize', listener)
}
const useWindowWidth = () => useSyncExternalStore(subscribeResize, () => window.innerWidth)
const useWindowHeight = () => useSyncExternalStore(subscribeResize, () => window.innerHeight)

/** The line around the whole window while voice mode is on. It never takes a click. */
export function VoiceOutline() {
  const voice = useVoice()
  const busy = useStore(selectBusy)
  const reduced = useReducedMotion()
  const width = useWindowWidth()
  const height = useWindowHeight()
  const line = useRef<SVGRectElement>(null)
  const on = voice.handsFree
  const view = voiceView(voice, busy)

  useEffect(() => {
    if (!on || reduced) return
    return onVoiceFrame((frame) => {
      const quiet = frame.view === 'thinking' || frame.view === 'muted'
      line.current?.setAttribute('stroke-opacity', (quiet ? 0.22 : 0.5 + 0.5 * frame.level).toFixed(3))
    })
  }, [on, reduced])

  if (!on) return null
  const box = { x: 7, y: 7, width: Math.max(width - 14, 0), height: Math.max(height - 14, 0), rx: 14 }
  return (
    <svg aria-hidden className="pointer-events-none fixed inset-0 z-[60] text-accent" width={width} height={height}>
      <rect ref={line} {...box} pathLength={1000} fill="none" stroke="currentColor" strokeWidth={1.5} strokeOpacity={reduced ? 1 : 0.5} />
      {view === 'thinking' && !reduced && (
        <rect {...box} pathLength={1000} fill="none" stroke="currentColor" strokeWidth={1.5} strokeLinecap="round" strokeDasharray="70 930" className="voice-trace" />
      )}
    </svg>
  )
}

/** "Voice" in the chat header while voice mode is on. */
export function VoiceChip() {
  const on = useVoice().handsFree
  if (!on) return null
  return <span className="shrink-0 rounded-full border border-accent px-2 py-px text-[12px] text-accent">Voice</span>
}

/** One thin line drawn from the live signal: the microphone, Jarvis's voice, or almost nothing while it thinks. */
function Waveform({ reduced }: { reduced: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const element = canvas.current
    const context = element?.getContext('2d')
    if (!element || !context) return
    let colour = getComputedStyle(element).color
    let peak = 0.02
    let last: Float32Array | null = null

    function draw(samples: Float32Array | null) {
      if (!element || !context) return
      const ratio = window.devicePixelRatio || 1
      const { width, height } = element
      context.clearRect(0, 0, width, height)
      context.strokeStyle = colour
      context.lineWidth = 1.5 * ratio
      context.lineCap = 'round'
      context.lineJoin = 'round'
      context.beginPath()
      const middle = height / 2
      if (!samples) {
        context.moveTo(context.lineWidth, middle)
        context.lineTo(width - context.lineWidth, middle)
        context.stroke()
        return
      }
      // Average the samples in buckets: the line keeps the shape of the voice without the jitter.
      const points = Math.max(16, Math.floor(width / (4 * ratio)))
      const bucket = samples.length / points
      const values = new Array<number>(points)
      let framePeak = 0
      for (let point = 0; point < points; point += 1) {
        let sum = 0
        const start = Math.floor(point * bucket)
        const end = Math.max(start + 1, Math.floor((point + 1) * bucket))
        for (let index = start; index < end; index += 1) sum += samples[index]
        values[point] = sum / (end - start)
        framePeak = Math.max(framePeak, Math.abs(values[point]))
      }
      peak = Math.max(framePeak, peak * 0.985, 0.02)
      const gain = Math.min(12, 0.85 / peak)
      const room = middle - context.lineWidth
      for (let point = 0; point < points; point += 1) {
        // Taper the ends so the line starts and finishes on the middle.
        const taper = Math.sin((Math.PI * point) / (points - 1))
        const x = (point / (points - 1)) * (width - 2 * context.lineWidth) + context.lineWidth
        const y = middle - Math.max(-1, Math.min(1, values[point] * gain)) * room * taper
        if (point === 0) context.moveTo(x, y)
        else context.lineTo(x, y)
      }
      context.stroke()
    }

    function resize() {
      if (!element) return
      const ratio = window.devicePixelRatio || 1
      const box = element.getBoundingClientRect()
      element.width = Math.max(1, Math.round(box.width * ratio))
      element.height = Math.max(1, Math.round(box.height * ratio))
      colour = getComputedStyle(element).color
      draw(last)
    }
    resize()
    const observer = new ResizeObserver(resize)
    observer.observe(element)
    // The accent differs in light and dark: follow the theme setting and the system scheme.
    const themed = new MutationObserver(resize)
    themed.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class'] })
    const scheme = window.matchMedia('(prefers-color-scheme: dark)')
    scheme.addEventListener('change', resize)
    const release = () => { observer.disconnect(); themed.disconnect(); scheme.removeEventListener('change', resize) }
    if (reduced) return release // a still line; the state label carries the meaning

    const stop = onVoiceFrame((frame) => {
      last = frame.samples
      draw(frame.samples)
    })
    return () => { stop(); release() }
  }, [reduced])
  return <canvas ref={canvas} aria-hidden className="block h-12 w-full text-accent" />
}

/** The message box in voice mode: the words, the state, the live line, Mute and End. */
export function VoiceBar() {
  const voice = useVoice()
  const busy = useStore(selectBusy)
  const reduced = useReducedMotion()
  const bar = useRef<HTMLDivElement>(null)
  const view = voiceView(voice, busy)
  const cameraOpen = useCamera().open

  // The bar takes focus, so Space and Esc work at once.
  useEffect(() => {
    const active = document.activeElement
    if (!active || active === document.body || active.closest('[data-pane]')) bar.current?.focus()
  }, [])

  const heard = [voice.said, voice.pending].some(Boolean)
  const help = voice.error ?? (view === 'listening' ? 'Jarvis answers when you stop speaking.'
    : view === 'thinking' ? (voice.muted ? 'Unmute to add to your question.' : 'Speak to add to your question.')
      : view === 'speaking' ? (voice.muted ? 'Unmute to interrupt.' : 'Speak to interrupt.')
        : 'The microphone is off. Unmute to talk.')

  function onKeyDown(event: React.KeyboardEvent) {
    if (event.key === ' ') { event.preventDefault(); toggleMute() }
    if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); stopVoice() }
  }

  return (
    <div ref={bar} tabIndex={-1} role="group" aria-label="Voice mode. Space mutes, Esc ends." onKeyDown={onKeyDown}
      onKeyUp={(event) => { if (event.key === ' ') event.preventDefault() }} className="rounded-lg outline-none">
      <p className="min-h-[27px] text-[20px] leading-[1.35] [overflow-wrap:anywhere]">
        {view === 'speaking' ? voice.sentence
          : heard ? <>{voice.said}{voice.said && voice.pending ? ' ' : ''}<span className="text-muted">{voice.pending}</span></>
            : voice.phase === 'transcribing' ? <span className="text-muted">Writing down what you said</span>
              : view === 'listening' ? '' : <span className={clsx(view === 'muted' && 'text-muted')}>{voice.question}</span>}
      </p>
      <div className="mt-3.5 flex flex-wrap items-center gap-x-5 gap-y-3">
        <div className="flex min-w-[104px] items-center gap-[9px]">
          <span className={clsx('h-[7px] w-[7px] shrink-0 rounded-full', view === 'muted' ? 'bg-muted' : 'bg-accent')} aria-hidden />
          <span role="status" aria-live="polite" className="font-medium">{LABELS[view]}</span>
          {voice.demo && <span className="rounded border border-line px-1.5 text-[11px] text-muted" title="A test signal for development. The microphone is off.">Demo signal</span>}
        </div>
        <div className="min-w-0 flex-[1_1_280px]"><Waveform reduced={reduced} /></div>
        <div className="flex gap-2">
          {canUseCamera() && (
            <button type="button" aria-pressed={cameraOpen} onClick={toggleCamera} title="Each message you speak takes a picture while the camera is open"
              className={clsx('h-11 rounded-[9px] border px-4 hover:bg-sunken', cameraOpen ? 'border-accent text-accent' : 'border-line')}>
              Camera
            </button>
          )}
          <button type="button" aria-pressed={voice.muted} onClick={toggleMute}
            className={clsx('h-11 rounded-[9px] border px-4 hover:bg-sunken', voice.muted ? 'border-accent text-accent' : 'border-line')}>
            {voice.muted ? 'Unmute' : 'Mute'}
          </button>
          <button type="button" onClick={stopVoice} className="flex h-11 items-center gap-2 rounded-[9px] border border-line px-4 hover:bg-sunken">
            End <span className="mono text-[12px] text-muted">Esc</span>
          </button>
        </div>
      </div>
      <p className={clsx('mt-3.5 text-[12.5px]', voice.error ? 'text-danger' : 'text-muted')}>{help}</p>
    </div>
  )
}
