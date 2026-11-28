// The wake word: saying "Jarvis" starts voice mode.
//
// It uses the browser's own speech recognition, and only when the browser can run it on this
// computer (processLocally). A browser that would send the audio to a speech service gets no wake
// word at all, so nothing leaves the computer while Jarvis only waits for the word. The microphone
// is released whenever the setting is off, the tab is hidden, or voice mode or dictation has it.

import { useSyncExternalStore } from 'react'
import { getVoiceState, onVoiceChange, toggleHandsFree } from './voice'

/** The word when the settings name none. The user's own word comes from the voice settings. */
export const DEFAULT_WAKE_WORD = 'jarvis'
const STORAGE_KEY = 'jarvis.wakeWord'

/** "yes": ready on this computer; "download": the browser must fetch its speech model first; "no": not offered. */
export type WakeSupport = 'checking' | 'yes' | 'download' | 'no'

export interface WakeState {
  support: WakeSupport
  enabled: boolean // the user's setting, remembered in this browser
  waiting: boolean // the recogniser runs now, waiting for the word
  error: string | null
  word: string // the wake word, as the user wrote it
}

interface LocalRecognition {
  lang: string; continuous: boolean; interimResults: boolean; processLocally: boolean
  onresult: ((event: { resultIndex: number; results: ArrayLike<{ 0: { transcript: string } }> }) => void) | null
  onerror: ((event: { error: string }) => void) | null
  onend: (() => void) | null
  start(): void; abort(): void
}
type Availability = 'available' | 'downloadable' | 'downloading' | 'unavailable'
interface RecognitionClass {
  new (): LocalRecognition
  available?: (options: { langs: string[]; processLocally: boolean }) => Promise<Availability>
  install?: (options: { langs: string[]; processLocally: boolean }) => Promise<boolean>
}

const recognitionClass = (): RecognitionClass | null => {
  const scope = window as unknown as { SpeechRecognition?: RecognitionClass; webkitSpeechRecognition?: RecognitionClass }
  return scope.SpeechRecognition ?? scope.webkitSpeechRecognition ?? null
}

function readEnabled(): boolean {
  try { return localStorage.getItem(STORAGE_KEY) === '1' } catch { return false }
}

let state: WakeState = { support: 'checking', enabled: readEnabled(), waiting: false, error: null, word: DEFAULT_WAKE_WORD }
const listeners = new Set<() => void>()
function set(patch: Partial<WakeState>): void {
  state = { ...state, ...patch }
  for (const listener of listeners) listener()
}

export function useWake(): WakeState {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener) }, () => state)
}

let lang = 'en-US'
let recognition: LocalRecognition | null = null
let restartTimer = 0
let failures = 0
let started = false

/** Find out whether this browser can recognise speech on this computer. Safe to call again. */
export async function checkWake(): Promise<WakeSupport> {
  const Recognizer = recognitionClass()
  if (!Recognizer?.available || !('processLocally' in Recognizer.prototype)) {
    set({ support: 'no' })
    return 'no'
  }
  let support: WakeSupport = 'no'
  for (const candidate of [navigator.language, 'en-US', 'en-GB']) {
    try {
      const answer = await Recognizer.available({ langs: [candidate], processLocally: true })
      if (answer === 'available') { lang = candidate; support = 'yes'; break }
      if ((answer === 'downloadable' || answer === 'downloading') && support === 'no') { lang = candidate; support = 'download' }
    } catch { /* this language is not known; try the next */ }
  }
  set({ support })
  update()
  return support
}

/** Turn the wake word on or off. Turning it on may download the browser's speech model first. */
export async function setWakeEnabled(enabled: boolean): Promise<void> {
  set({ error: null })
  if (enabled && state.support === 'download') {
    const Recognizer = recognitionClass()
    let installed = false
    try { installed = Boolean(await Recognizer?.install?.({ langs: [lang], processLocally: true })) } catch { installed = false }
    if (!installed) {
      set({ error: 'The browser could not get its speech model. Try again later.' })
      return
    }
    set({ support: 'yes' })
  }
  try { localStorage.setItem(STORAGE_KEY, enabled ? '1' : '0') } catch { /* storage is blocked */ }
  set({ enabled })
  update()
}

/** Whether the recogniser should run now. */
function shouldWait(): boolean {
  const voice = getVoiceState()
  return state.enabled && state.support === 'yes' && !document.hidden && !voice.handsFree && voice.phase === 'idle'
}

function stopWaiting(): void {
  window.clearTimeout(restartTimer)
  if (recognition) {
    recognition.onend = null
    recognition.abort() // releases the microphone
    recognition = null
  }
  if (state.waiting) set({ waiting: false })
}

/** Use the wake word from the settings (null for the default). */
export function setWakeWord(word: string | null | undefined): void {
  const clean = (word ?? '').trim() || DEFAULT_WAKE_WORD
  if (clean !== state.word) set({ word: clean })
}

function heard(text: string): boolean {
  const normal = (value: string) => value.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, ' ').replace(/\s+/g, ' ').trim()
  const word = normal(state.word)
  const words = ` ${normal(text)} `
  // The word on its own, or after a greeting ("hey jarvis"), as the old wake word worked.
  return Boolean(word) && [word, `hey ${word}`, `hi ${word}`, `ok ${word}`, `okay ${word}`].some((phrase) => words.includes(` ${phrase} `))
}

function startWaiting(): void {
  const Recognizer = recognitionClass()
  if (!Recognizer || recognition) return
  const current = new Recognizer()
  current.processLocally = true // never the speech service: the audio stays on this computer
  current.lang = lang
  current.continuous = true
  current.interimResults = true
  current.onresult = (event) => {
    for (let index = event.resultIndex; index < event.results.length; index += 1) {
      if (!heard(event.results[index][0].transcript)) continue
      stopWaiting()
      toggleHandsFree() // voice mode takes the microphone; waiting starts again when it ends
      return
    }
  }
  current.onerror = (event) => {
    if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
      set({ enabled: false, error: 'The microphone is blocked for this page. Allow it in the site settings, then turn this on again.' })
      try { localStorage.setItem(STORAGE_KEY, '0') } catch { /* storage is blocked */ }
    } else if (event.error === 'language-not-supported') {
      set({ support: 'no' })
    }
  }
  current.onend = () => {
    if (recognition !== current) return
    recognition = null
    set({ waiting: false })
    // The browser ends a recognition now and then; start again, slower after repeated failures.
    failures += 1
    restartTimer = window.setTimeout(update, Math.min(300 * 2 ** Math.min(failures, 5), 10_000))
  }
  try {
    current.start()
    recognition = current
    set({ waiting: true })
    window.setTimeout(() => { if (recognition === current) failures = 0 }, 5000)
  } catch {
    set({ waiting: false })
  }
}

/** Start or stop waiting for the word to match the setting, the tab and voice mode. */
function update(): void {
  if (shouldWait()) startWaiting()
  else stopWaiting()
}

/** Called once by the app. */
export function startWake(): void {
  if (started) return
  started = true
  document.addEventListener('visibilitychange', update)
  onVoiceChange(update)
  void checkWake()
}
