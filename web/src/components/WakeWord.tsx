// The wake word in the interface: the quiet sign that Jarvis waits for the word, and its setting.

import { useEffect, useState } from 'react'
import { Ear, X } from 'lucide-react'
import { api } from '../lib/api'
import { actions, fail } from '../lib/store'
import { checkWake, setWakeEnabled, useWake } from '../lib/wake'

const shown = (word: string) => word[0].toUpperCase() + word.slice(1)

/** Shown in the chat header while Jarvis waits for the wake word. */
export function WakeChip() {
  const wake = useWake()
  if (!wake.waiting) return null
  const word = shown(wake.word)
  return (
    <span className="flex shrink-0 items-center gap-1 rounded-full border border-line py-px pl-2 pr-0.5 text-[12px] text-muted" title={`Say "${word}" to start talking`}>
      <Ear size={12} aria-hidden />
      <span className="max-sm:sr-only">Listening for "{word}"</span>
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
  const [draft, setDraft] = useState<string | null>(null)
  if (wake.support === 'no' || wake.support === 'checking') return null
  const word = shown(wake.word)
  async function saveWord() {
    if (draft === null) return
    const next = draft.trim()
    setDraft(null)
    if (next.toLowerCase() === wake.word.toLowerCase()) return
    try {
      await api.setSection('voice', { wake_word: next || null })
      await actions.refresh()
    } catch (error) { fail(error) }
  }
  return (
    <div className="space-y-2">
      <label className="flex cursor-pointer items-start gap-2.5 text-[13.5px]">
        <input type="checkbox" role="switch" className="mt-1" checked={wake.enabled} onChange={(event) => void setWakeEnabled(event.target.checked)} />
        <span>
          <span className="font-medium">Start talking when you say "{word}"</span>
          <span className="block text-muted">The word is heard on this computer. Nothing is sent until you say it.</span>
          {wake.support === 'download' && !wake.enabled && <span className="block text-muted">Turning it on gets a speech model for this browser.</span>}
          {wake.error && <span className="block text-danger">{wake.error}</span>}
        </span>
      </label>
      <label className="flex items-center gap-2 pl-6 text-[13px] text-muted">
        Wake word
        <input className="field !h-8 max-w-[12rem] !text-[13px]" value={draft ?? wake.word} aria-label="Wake word" spellCheck={false}
          onChange={(event) => setDraft(event.target.value)} onBlur={() => void saveWord()}
          onKeyDown={(event) => { if (event.key === 'Enter') (event.target as HTMLInputElement).blur() }} />
      </label>
    </div>
  )
}
