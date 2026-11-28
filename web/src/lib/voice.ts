// Voice in and out, built for short waits.
//
// In:  the microphone is watched by an energy detector, so recording ends when the
//      person stops talking. The audio goes to the server's speech-to-text model
//      (the built-in voice or a speech server). There is no browser speech service: with no
//      speech-to-text set up, the microphone says how to set it up.
// Out: the reply is spoken sentence by sentence while its text is still streaming.
//      Talking over Jarvis stops the speech (barge-in).
// Voice mode (hands-free) also exposes the live signal, so the screen can show it.

import { useSyncExternalStore } from 'react'
import { api, ApiError } from './api'
import { playWavStream } from './wavStream'
import type { Playback } from './wavStream'
import type { Capabilities } from './types'
import { captureFrame } from './camera'
import { actions, getState, onTurnEvent, selectBusy } from './store'

export type Phase = 'idle' | 'listening' | 'transcribing' | 'speaking'
/** What voice mode shows. Thinking lasts from the moment the words are sent until the first sentence is spoken. */
export type VoiceView = 'listening' | 'thinking' | 'speaking' | 'muted'

export interface VoiceState {
  phase: Phase
  handsFree: boolean // voice mode is on
  muted: boolean // voice mode keeps the microphone off
  heard: boolean // speech has started in the current recording
  interim: string // all the words recognised so far
  said: string // the confirmed part of them
  pending: string // the part the recogniser may still change
  question: string // the words last sent in voice mode
  sentence: string // the sentence Jarvis is speaking now
  error: string | null
  speakingKey: string | null // which message is being read aloud
  demo: VoiceView | null // development only: synthetic signal, see startDemo
}

const canRecord = () => Boolean(navigator.mediaDevices?.getUserMedia) && typeof MediaRecorder !== 'undefined'
const canSynthesise = () => 'speechSynthesis' in window && typeof SpeechSynthesisUtterance !== 'undefined'

export function voiceSupport(capabilities: Capabilities | undefined) {
  const serverStt = Boolean(capabilities?.stt) && canRecord()
  // Some embedded web views cannot record at all. Then there is nothing to offer, so no button.
  // Without speech-to-text set up the button stays: pressing it says how to set it up.
  return {
    listen: canRecord(),
    speak: Boolean(capabilities?.tts) || canSynthesise(),
    serverStt,
    serverTts: Boolean(capabilities?.tts),
  }
}

let state: VoiceState = {
  phase: 'idle', handsFree: false, muted: false, heard: false, interim: '', said: '', pending: '', question: '', sentence: '',
  error: null, speakingKey: null, demo: null,
}
const listeners = new Set<() => void>()
const MICROPHONE_BLOCKED = "The microphone is blocked for this page. Allow it in the browser's site settings, then press the microphone again."

let errorTimer = 0
function set(patch: Partial<VoiceState>): void {
  state = { ...state, ...patch }
  if (patch.error) {
    // A notice says what to do and then gets out of the way.
    window.clearTimeout(errorTimer)
    const shown = patch.error
    errorTimer = window.setTimeout(() => { if (state.error === shown) set({ error: null }) }, 8000)
  }
  for (const listener of listeners) listener()
}
export function useVoice(): VoiceState {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener) }, () => state)
}
export const getVoiceState = () => state

/** Hear every change of the voice state (used by the wake word). */
export function onVoiceChange(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export function voiceView(current: VoiceState, busy: boolean): VoiceView {
  if (current.demo) return current.demo
  if (current.sentence) return 'speaking'
  if (busy || current.phase === 'transcribing' || current.phase === 'speaking') return 'thinking'
  return current.muted ? 'muted' : 'listening'
}

let capabilities: Capabilities | undefined
let onTranscript: (text: string) => void = () => {}

/** Called by the composer: where a push-to-talk transcript goes, and what the server can do. */
export function configureVoice(current: Capabilities | undefined, handler: (text: string) => void): void {
  capabilities = current
  onTranscript = handler
}

// --- speaking --------------------------------------------------------------------

function speakable(text: string): string {
  return text
    .replace(/`([^`]+)`/g, '$1')
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/^\s{0,3}(#{1,6}|>|[-*+]|\d+\.)\s+/gm, '')
    .replace(/[*_~|]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
}

class Speaker {
  private buffer = ''
  private inCode = false
  private generation = 0
  private pending = 0
  private chain: Promise<void> = Promise.resolve()
  private abort: AbortController | null = null
  private audio: HTMLAudioElement | null = null
  private stream: Playback | null = null
  private flushed = true
  skipTurn = false // the person spoke as the answer began; the rest of this answer is not read
  playing: 'audio' | 'synth' | null = null
  onIdle: () => void = () => {}

  get active(): boolean { return this.pending > 0 }

  /** Add streamed text. Whole sentences are spoken as soon as they are complete. */
  feed(delta: string): void {
    if (this.skipTurn) return
    this.flushed = false
    for (const part of delta.split(/(```)/)) {
      if (part === '```') {
        if (!this.inCode) this.buffer += ' '
        this.inCode = !this.inCode
      } else if (!this.inCode) {
        this.buffer += part
      }
    }
    let match: RegExpExecArray | null
    const boundary = /[.!?。]+["')\]]*\s+|\n{1,}/g
    let cut = 0
    while ((match = boundary.exec(this.buffer))) {
      const end = match.index + match[0].length
      if (end - cut >= 24 || match[0].includes('\n')) {
        this.say(this.buffer.slice(cut, end))
        cut = end
      }
    }
    this.buffer = this.buffer.slice(cut)
  }

  /** The text is complete: speak what is left. */
  flush(): void {
    const rest = this.buffer
    this.buffer = ''
    this.inCode = false
    this.flushed = true
    if (rest.trim()) this.say(rest)
    else if (!this.pending) this.onIdle()
  }

  stop(): void {
    this.generation += 1
    this.buffer = ''
    this.inCode = false
    this.pending = 0
    this.flushed = true
    this.abort?.abort()
    this.abort = null
    this.audio?.pause()
    this.audio = null
    this.stream?.stop()
    this.stream = null
    this.playing = null
    if (canSynthesise()) window.speechSynthesis.cancel()
    this.chain = Promise.resolve()
    if (state.sentence) set({ sentence: '' })
  }

  /** A sentence starts to sound. Returns false when the person is talking, who then comes first. */
  private begin(text: string, kind: 'audio' | 'synth'): boolean {
    if (state.handsFree && state.phase === 'listening') {
      if (state.heard) {
        this.stop()
        this.skipTurn = true
        return false
      }
      abortListening() // nothing said yet: stop listening, so talking over Jarvis interrupts it
    }
    this.playing = kind
    set({ sentence: text, phase: 'speaking' })
    return true
  }

  private say(raw: string): void {
    const text = speakable(raw)
    if (!text) return
    const generation = this.generation
    this.pending += 1
    if (state.phase !== 'speaking' && state.phase !== 'listening') set({ phase: 'speaking' })
    const done = () => {
      if (generation !== this.generation) return
      this.pending -= 1
      if (!this.pending && this.flushed) this.onIdle()
    }
    if (capabilities?.tts) {
      this.abort ??= new AbortController()
      // Fetch at once, play in order: the next sentence is ready when the current one ends.
      const audio = api.speak(text, this.abort.signal).catch((error: unknown) => {
        if (generation === this.generation && !(error instanceof DOMException)) {
          set({ error: error instanceof ApiError ? error.message : 'Text-to-speech failed.' })
        }
        return null
      })
      this.chain = this.chain.then(async () => {
        const response = await audio
        if (response && generation === this.generation && this.begin(text, 'audio')) {
          // The built-in voice streams a WAV: it plays as it arrives. Other speech comes as one file.
          if ((response.headers.get('content-type') ?? '').includes('wav') && response.body) await this.playStream(response)
          else await this.play(await response.blob().catch(() => new Blob()))
        }
        done()
      })
    } else if (canSynthesise()) {
      // Only when the server has no speech: the browser's own voice.
      const utterance = new SpeechSynthesisUtterance(text)
      utterance.onstart = () => { if (generation === this.generation) this.begin(text, 'synth') }
      utterance.onend = done
      utterance.onerror = done
      window.speechSynthesis.speak(utterance)
    } else {
      done()
    }
  }

  private async playStream(response: Response): Promise<void> {
    const output = outputFor()
    if (!output) return
    this.stream = playWavStream(response, output.context, output.destination)
    await this.stream.done
    this.stream = null
  }

  private play(blob: Blob): Promise<void> {
    return new Promise((resolve) => {
      const url = URL.createObjectURL(blob)
      const audio = new Audio(url)
      this.audio = audio
      routeToAnalyser(audio)
      const finish = () => { URL.revokeObjectURL(url); resolve() }
      audio.onended = finish
      audio.onerror = finish
      audio.onpause = finish
      audio.play().catch(finish)
    })
  }
}

const speaker = new Speaker()
speaker.onIdle = () => {
  speaker.playing = null
  set({ speakingKey: null, sentence: '' })
  if (state.phase === 'speaking') set({ phase: 'idle' })
  if (state.handsFree && state.phase === 'idle' && !selectBusy(getState())) void listen()
}

// --- listening -------------------------------------------------------------------

const TICK_MS = 50
const START_TICKS = 2 // 100 ms of sound starts an utterance
const END_SILENCE_MS = 800
const MAX_UTTERANCE_MS = 60_000

let stream: MediaStream | null = null
let audioContext: AudioContext | null = null
let analyser: AnalyserNode | null = null
let monitor = 0
let recorder: MediaRecorder | null = null
let chunks: Blob[] = []
let noiseFloor = 0.01
let loudTicks = 0
let silentSince = 0
let startedAt = 0
let discard = false

async function microphone(): Promise<boolean> {
  if (stream) return true
  if (!navigator.mediaDevices?.getUserMedia) return false
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } })
  } catch {
    set({ error: MICROPHONE_BLOCKED, handsFree: false, phase: 'idle' })
    return false
  }
  audioContext = new AudioContext()
  analyser = audioContext.createAnalyser()
  analyser.fftSize = 1024
  audioContext.createMediaStreamSource(stream).connect(analyser)
  return true
}

function level(): number {
  if (!analyser) return 0
  const data = new Float32Array(analyser.fftSize)
  analyser.getFloatTimeDomainData(data)
  return rms(data)
}

// The sound Jarvis plays in voice mode goes through an analyser, so the screen can follow it.
let playbackContext: AudioContext | null = null
let playbackAnalyser: AnalyserNode | null = null

function analyserFor(context: AudioContext): AnalyserNode {
  if (!playbackAnalyser) {
    playbackAnalyser = context.createAnalyser()
    playbackAnalyser.fftSize = 1024
    playbackAnalyser.connect(context.destination)
  }
  return playbackAnalyser
}

function routeToAnalyser(audio: HTMLAudioElement): void {
  // A suspended context would play nothing, so then the audio plays the normal way.
  if (!state.handsFree || !playbackContext || playbackContext.state !== 'running') return
  try {
    playbackContext.createMediaElementSource(audio).connect(analyserFor(playbackContext))
  } catch { /* the audio plays without the analyser */ }
}

// Reading aloud outside voice mode streams through a context of its own, made on the first click.
let readContext: AudioContext | null = null

/** Where streamed speech goes: through the analyser in voice mode, so the screen follows the voice. */
function outputFor(): { context: AudioContext; destination: AudioNode } | null {
  if (state.handsFree && playbackContext) return { context: playbackContext, destination: analyserFor(playbackContext) }
  try {
    readContext ??= new AudioContext()
  } catch { return null }
  return { context: readContext, destination: readContext.destination }
}

function closePlayback(): void {
  void playbackContext?.close()
  playbackContext = null
  playbackAnalyser = null
}

function rms(data: Float32Array): number {
  let sum = 0
  for (const sample of data) sum += sample * sample
  return Math.sqrt(sum / data.length)
}

/**
 * The live signal for voice mode: fills `into` with time-domain samples of the microphone (listening)
 * or of Jarvis's voice (speaking) and returns their level. Null when there is no audio data, for
 * example when the browser's own speech synthesis speaks.
 */
export function readVoiceSignal(view: VoiceView, into: Float32Array<ArrayBuffer>, time: number): number | null {
  if (state.demo) return demoSignal(view, into, time)
  const source = view === 'listening' ? analyser : view === 'speaking' && speaker.playing === 'audio' ? playbackAnalyser : null
  if (!source || into.length > source.fftSize) return null
  source.getFloatTimeDomainData(into)
  return rms(into)
}

function releaseMicrophone(): void {
  window.clearInterval(monitor)
  monitor = 0
  stream?.getTracks().forEach((track) => track.stop())
  stream = null
  void audioContext?.close()
  audioContext = null
  analyser = null
}

function watch(): void {
  window.clearInterval(monitor)
  loudTicks = 0
  silentSince = 0
  monitor = window.setInterval(() => {
    const now = performance.now()
    const value = level()
    const speakingOut = state.phase === 'speaking'
    // While Jarvis speaks, some of its own voice reaches the microphone, so the bar is higher.
    const threshold = Math.max(0.02, noiseFloor * 3) * (speakingOut ? 2.2 : 1)
    const loud = value > threshold
    if (!loud && !state.heard) noiseFloor = noiseFloor * 0.95 + value * 0.05
    loudTicks = loud ? loudTicks + 1 : 0

    if (speakingOut) {
      if (state.handsFree && loudTicks >= 4) {
        // Barge-in: the person talks over Jarvis. Stop the speech and the turn, and listen.
        speaker.stop()
        if (selectBusy(getState())) actions.cancel()
        set({ phase: 'idle', speakingKey: null })
        void listen(true)
      }
      return
    }
    if (state.phase !== 'listening') return
    if (!state.heard) {
      if (loudTicks >= START_TICKS) { set({ heard: true }); silentSince = 0 }
      return
    }
    if (loud) silentSince = 0
    else if (!silentSince) silentSince = now
    if ((silentSince && now - silentSince > END_SILENCE_MS) || now - startedAt > MAX_UTTERANCE_MS) finishListening()
  }, TICK_MS)
}

function recorderType(): string {
  for (const type of ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg']) {
    if (MediaRecorder.isTypeSupported(type)) return type
  }
  return ''
}

async function deliver(text: string): Promise<void> {
  const clean = text.trim()
  set({ interim: '', said: '', pending: '' })
  if (!clean) {
    set({ phase: 'idle' })
    if (state.handsFree) void listen()
    else releaseMicrophone()
    return
  }
  if (state.handsFree) {
    set({ phase: 'idle', question: clean })
    // With the camera open, what it sees goes with the words, so "what is this?" works by showing the thing.
    const frame = captureFrame()
    if (!actions.send([...(frame ? [frame] : []), { type: 'text', text: clean }])) stopVoice()
    else void listen() // while Jarvis works, more words are added to the question
  } else {
    set({ phase: 'idle' })
    releaseMicrophone() // push-to-talk is over; do not keep the microphone open
    onTranscript(clean)
  }
}

/**
 * With no speech-to-text set up, say so in the server's own words (it names `jarvis voice setup`).
 * Jarvis answers that at once, from this computer; nothing tries a speech service that is not there.
 */
async function explainNoSpeechToText(): Promise<void> {
  let sentence = 'Speech-to-text is not set up. Run `jarvis voice setup` to install the built-in voice.'
  try {
    // One byte: an empty file gets "The file is empty." before the server checks what is set up.
    await api.transcribe(new Blob(['x'], { type: 'audio/webm' }), 'check.webm')
  } catch (error) {
    if (error instanceof ApiError && error.status === 400 && error.message) sentence = error.message
  }
  set({ phase: 'idle', handsFree: false, error: sentence })
}

/** Start listening. `heard` is true when speech was already detected (barge-in). */
export async function listen(heard = false): Promise<void> {
  if (state.phase === 'listening' || state.phase === 'transcribing') return
  if (state.handsFree && state.muted) return
  // In voice mode Jarvis may already be speaking (a recogniser that heard nothing asks to listen again).
  // Do not cut it off: talking over it interrupts it through the barge-in check instead.
  if (state.handsFree && !heard && (speaker.active || state.sentence)) return
  if (!capabilities?.stt) {
    await actions.refresh() // the voice may have finished downloading since the page asked
    capabilities = getState().app?.capabilities ?? capabilities
    if (!capabilities?.stt) {
      await explainNoSpeechToText()
      return
    }
    const now = state.phase as Phase // it may have changed while the page asked
    if (now === 'listening' || now === 'transcribing') return // a second press got here first
  }
  speaker.stop()
  set({ error: null, interim: '', said: '', pending: '', heard, speakingKey: null })
  const support = voiceSupport(capabilities)
  const hasMicrophone = canRecord() ? await microphone() : false
  if (canRecord() && !hasMicrophone) return
  startedAt = performance.now()
  discard = false

  if (support.serverStt && stream) {
    chunks = []
    const type = recorderType()
    recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined)
    recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data) }
    recorder.onstop = async () => {
      const blob = new Blob(chunks, { type: recorder?.mimeType || type || 'audio/webm' })
      recorder = null
      if (discard || blob.size < 1200) {
        if (state.phase === 'listening') set({ phase: 'idle' }) // speech may already have taken over
        if (state.handsFree && !discard) void listen()
        else if (!state.handsFree) releaseMicrophone()
        return
      }
      set({ phase: 'transcribing' })
      try {
        const extension = blob.type.includes('mp4') ? 'm4a' : blob.type.includes('ogg') ? 'ogg' : 'webm'
        const { text } = await api.transcribe(blob, `speech.${extension}`)
        await deliver(text)
      } catch (error) {
        set({ phase: 'idle', handsFree: false, error: error instanceof ApiError ? error.message : 'Speech-to-text failed.' })
        releaseMicrophone()
      }
    }
    recorder.start(250)
    set({ phase: 'listening' })
    watch()
    return
  }

}

/** Stop recording and use what was said. */
export function finishListening(): void {
  if (state.phase !== 'listening') return
  if (recorder && recorder.state !== 'inactive') recorder.stop()
}

/** Stop recording without using it, and keep the microphone open (for barge-in). */
function abortListening(): void {
  discard = true
  if (recorder && recorder.state !== 'inactive') recorder.stop()
  set({ phase: 'idle', heard: false, interim: '', said: '', pending: '' })
}

/** Stop everything: recording, speech and voice mode. */
export function stopVoice(): void {
  discard = true
  window.clearInterval(demoTimer)
  set({ handsFree: false, muted: false, interim: '', said: '', pending: '', question: '', speakingKey: null, demo: null })
  speaker.stop()
  speaker.skipTurn = false
  if (recorder && recorder.state !== 'inactive') recorder.stop()
  set({ phase: 'idle' })
  releaseMicrophone()
  closePlayback()
}

export function toggleHandsFree(): void {
  if (state.handsFree) {
    stopVoice()
    return
  }
  set({ handsFree: true, muted: false, question: '' })
  try {
    playbackContext = new AudioContext() // made during the click, so the browser lets it play
  } catch { playbackContext = null }
  void listen()
}

/** Voice mode: turn the microphone off and on again. Jarvis still answers and speaks. */
export function toggleMute(): void {
  if (!state.handsFree) return
  if (state.demo) {
    set({ muted: !state.muted, demo: state.muted ? demoStart : 'muted' })
    return
  }
  if (!state.muted) {
    set({ muted: true })
    if (state.phase === 'listening') abortListening()
    releaseMicrophone()
    return
  }
  set({ muted: false })
  if (state.sentence || speaker.active) {
    // Jarvis is speaking: open the microphone only to hear an interruption.
    void microphone().then((open) => { if (open) watch() })
  } else {
    void listen()
  }
}

export function togglePushToTalk(): void {
  if (state.phase === 'listening') finishListening()
  else if (state.phase === 'idle' || state.phase === 'speaking') void listen()
}

/** Say a short sentence in one voice, for the voice picker in Settings. Resolves when it has been said. */
export async function sampleVoice(voice: string): Promise<void> {
  speaker.stop()
  const response = await api.speak(`Hello, I am ${voice[0].toUpperCase()}${voice.slice(1)}. This is how I sound.`, undefined, voice)
  if ((response.headers.get('content-type') ?? '').includes('wav') && response.body) {
    const output = outputFor()
    if (output) await playWavStream(response, output.context, output.destination).done
    return
  }
  const url = URL.createObjectURL(await response.blob())
  const audio = new Audio(url)
  await new Promise<void>((resolve) => {
    audio.onended = () => resolve()
    audio.onerror = () => resolve()
    audio.play().catch(() => resolve())
  })
  URL.revokeObjectURL(url)
}

/** Read one message aloud, or stop if it is the one being read. */
export function readAloud(key: string, text: string): void {
  if (state.speakingKey === key) {
    speaker.stop()
    set({ speakingKey: null, phase: state.phase === 'speaking' ? 'idle' : state.phase })
    return
  }
  speaker.stop()
  set({ speakingKey: key, error: null })
  speaker.feed(text)
  speaker.flush()
}

export function dismissVoiceError(): void { set({ error: null }) }

// In hands-free mode the reply is spoken as it streams, and listening resumes after it.
onTurnEvent((event) => {
  if (!state.handsFree || state.demo) return
  if (event.type === 'turn.start' || event.type === 'turn.steer') speaker.skipTurn = false
  if (event.type === 'turn.start') speaker.stop()
  else if (event.type === 'text.delta') speaker.feed(event.text as string)
  else if (event.type === 'turn.end') speaker.flush()
})

// --- development demo ------------------------------------------------------------
//
// `?voicedemo=listening|thinking|speaking` on the dev server shows voice mode with a generated
// signal instead of the microphone and the speaker, so the visuals can be checked without audio.
// It does not exist in a production build.

let demoTimer = 0
let demoStart: VoiceView = 'listening'

function demoSignal(view: VoiceView, into: Float32Array, time: number): number | null {
  if (view !== 'listening' && view !== 'speaking') return null
  const t = time / 1000
  // Speech-like: syllables come and go, with pauses between phrases.
  const envelope = view === 'listening'
    ? (0.12 + 0.88 * Math.max(0, Math.sin(t * 1.7)) ** 2) * (0.6 + 0.4 * Math.sin(t * 9.3))
    : 0.35 + 0.3 * Math.max(0, Math.sin(t * 3.4)) * (0.6 + 0.4 * Math.sin(t * 7.7))
  const amplitude = 0.18 * envelope
  for (let index = 0; index < into.length; index += 1) {
    const at = t + index / 48_000
    into[index] = amplitude * (0.62 * Math.sin(2 * Math.PI * 180 * at) + 0.28 * Math.sin(2 * Math.PI * 410 * at + 1.3)
      + 0.1 * Math.sin(2 * Math.PI * 870 * at + 0.4))
  }
  return amplitude * 0.48
}

/** Start the demo from the page address. Called once by the app in development. */
export function startDemo(view: string | null, sentences: () => string[]): void {
  if (view !== 'listening' && view !== 'thinking' && view !== 'speaking') return
  demoStart = view
  set({ handsFree: true, demo: view, phase: view === 'listening' ? 'listening' : 'idle', question: 'What changed in the release this week?' })
  if (view === 'listening') set({ said: 'And what changed in the terminal', pending: 'since yester' })
  if (view === 'speaking') {
    // Walk through the last answer in the open chat, so the transcript shows which sentence is spoken.
    let index = 0
    const next = () => {
      const list = sentences()
      if (state.demo !== 'speaking') return
      set({ sentence: list.length ? list[index % list.length] : 'The desktop app starts in under two seconds.' })
      index += 1
    }
    window.setTimeout(next, 600)
    demoTimer = window.setInterval(next, 2800)
  }
}

/** Split an answer into the sentences the speaker would say. */
export function sentencesOf(text: string): string[] {
  return text.replace(/```[\s\S]*?```/g, '\n').split(/\n+/)
    .flatMap((line) => speakable(line).split(/(?<=[.!?])\s+/))
    .map((item) => item.trim()).filter((item) => /[a-z]{3}/i.test(item))
}
