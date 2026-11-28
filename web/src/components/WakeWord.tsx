// The wake word in the interface: the quiet sign that Jarvis waits for the word, and its setting.

import { useEffect } from 'react'
import { Ear, X } from 'lucide-react'
import { checkWake, setWakeEnabled, useWake, WAKE_WORD } from '../lib/wake'

const WORD = WAKE_WORD[0].toUpperCase() + WAKE_WORD.slice(1)

/** Shown in the chat header while Jarvis waits for the wake word. */
export function WakeChip() {
  const wake = useWake()
  if (!wake.waiting) return null
  return (
    <span className="flex shrink-0 items-center gap-1 rounded-full border border-line py-px pl-2 pr-0.5 text-[12px] text-muted" title={`Say "${WORD}" to start talking`}>
      <Ear size={12} aria-hidden />
      <span className="max-sm:sr-only">Listening for "{WORD}"</span>
      <button type="button" className="icon-btn !h-5 !w-5" aria-label="Stop listening for the wake word" onClick={() => void setWakeEnabled(false)}>
        <X size={12} />
      </button>
    </span>
  )
}

/** The switch in Settings. Hidden when this browser cannot recognise speech on this computer. */
export function WakeSetting() {
  const wake = useWake()
  useEffect(() => { void checkWake() }, []) // the browser may have got its speech model since the app started
  if (wake.support === 'no' || wake.support === 'checking') return null
  return (
    <label className="flex cursor-pointer items-start gap-2.5 text-[13.5px]">
      <input type="checkbox" role="switch" className="mt-1" checked={wake.enabled} onChange={(event) => void setWakeEnabled(event.target.checked)} />
      <span>
        <span className="font-medium">Start talking when you say "{WORD}"</span>
        <span className="block text-muted">The word is heard on this computer. Nothing is sent until you say it.</span>
        {wake.support === 'download' && !wake.enabled && <span className="block text-muted">Turning it on gets a speech model for this browser.</span>}
        {wake.error && <span className="block text-danger">{wake.error}</span>}
      </span>
    </label>
  )
}
