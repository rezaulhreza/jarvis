import { useState } from 'react'
import { Trash2, X } from 'lucide-react'
import { api } from '../lib/api'
import { actions, fail, useStore } from '../lib/store'

const SAMPLE = 'Um, I sent the the notes to the team, uh, this morning.'

/** The words settings of the voice: fillers, replacements, vocabulary, and a box to try them. */
export function VoiceWords() {
  const voice = useStore((state) => state.app?.sections.voice)
  const [saving, setSaving] = useState(false)
  if (!voice) return null
  const replace = voice.replace ?? {}
  const vocabulary = voice.vocabulary ?? []
  const fillers = voice.remove_fillers !== false

  /** True when saved, so a form clears itself only then. */
  async function save(fields: Parameters<typeof api.setSection>[1]): Promise<boolean> {
    setSaving(true)
    try {
      await api.setSection('voice', fields)
      await actions.refresh()
      return true
    } catch (error) {
      fail(error)
      return false
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="space-y-4">
      <label className="flex cursor-pointer items-start gap-2.5 text-[13.5px]">
        <input type="checkbox" role="switch" className="mt-1" checked={fillers} disabled={saving}
          onChange={(event) => void save({ remove_fillers: event.target.checked })} />
        <span>
          <span className="font-medium">Remove filler words</span>
          <span className="block text-muted">Takes out um, uh, erm and words said twice in a row. Made for English.</span>
        </span>
      </label>
      <Replacements replace={replace} saving={saving} onSave={(next) => save({ replace: next })} />
      <Vocabulary words={vocabulary} saving={saving} onSave={(next) => save({ vocabulary: next })} />
      {/* A new key clears an old result when the settings change. */}
      <TryWords key={JSON.stringify([replace, fillers])} />
    </div>
  )
}

function Replacements({ replace, saving, onSave }: {
  replace: Record<string, string>; saving: boolean; onSave: (next: Record<string, string>) => Promise<boolean>
}) {
  const [heard, setHeard] = useState('')
  const [written, setWritten] = useState('')
  const phrase = heard.trim().replace(/\s+/g, ' ')

  async function add(event: React.FormEvent) {
    event.preventDefault()
    // Matching ignores case, so a phrase typed again takes the place of the old one.
    const others = Object.entries(replace).filter(([old]) => old.toLowerCase() !== phrase.toLowerCase())
    if (await onSave(Object.fromEntries([...others, [phrase, written.trim()]]))) {
      setHeard('')
      setWritten('')
    }
  }

  return (
    <div>
      <span className="mb-1 block text-[13.5px] font-medium">Replace words</span>
      {Object.keys(replace).length > 0 && (
        <ul className="mb-2 divide-y divide-line rounded-md border border-line">
          {Object.entries(replace).map(([from, to]) => (
            <li key={from} className="flex items-center gap-2 py-0.5 pl-2.5 pr-1 text-[13px]">
              <span className="mono min-w-0 flex-1 break-words">{from}</span>
              <span className="text-muted" aria-label="is written as">→</span>
              <span className="mono min-w-0 flex-1 break-words">{to || <span className="text-muted">(removed)</span>}</span>
              <button type="button" className="icon-btn shrink-0" aria-label={`Remove the replacement for ${from}`} title="Remove" disabled={saving}
                onClick={() => void onSave(Object.fromEntries(Object.entries(replace).filter(([old]) => old !== from)))}>
                <Trash2 size={15} />
              </button>
            </li>
          ))}
        </ul>
      )}
      <form className="flex gap-2 max-sm:flex-col" onSubmit={(event) => void add(event)}>
        <input className="field mono !text-[13px]" value={heard} placeholder="What Jarvis hears" aria-label="What Jarvis hears" autoComplete="off" spellCheck={false}
          onChange={(event) => setHeard(event.target.value)} />
        <input className="field mono !text-[13px]" value={written} placeholder="How to write it" aria-label="How to write it" autoComplete="off" spellCheck={false}
          onChange={(event) => setWritten(event.target.value)} />
        <button type="submit" className="btn shrink-0" disabled={!phrase || !written.trim() || saving}>Add</button>
      </form>
      <span className="mt-1 block text-[13px] leading-snug text-muted">Matches whole words, in capitals or not.</span>
    </div>
  )
}

function Vocabulary({ words, saving, onSave }: { words: string[]; saving: boolean; onSave: (next: string[]) => Promise<boolean> }) {
  const [draft, setDraft] = useState('')

  async function add(event: React.FormEvent) {
    event.preventDefault()
    const added = draft.split(',').map((word) => word.trim()).filter(Boolean)
    if (await onSave([...new Set([...words, ...added])])) setDraft('')
  }

  return (
    <div>
      <span className="mb-1 block text-[13.5px] font-medium">Vocabulary</span>
      {words.length > 0 && (
        <ul className="mb-2 flex flex-wrap gap-1.5">
          {words.map((word) => (
            <li key={word} className="flex items-center gap-1 rounded-md border border-line bg-sunken py-0.5 pl-2 pr-1 text-[13px]">
              <span className="break-all">{word}</span>
              <button type="button" className="icon-btn !h-5 !w-5" aria-label={`Remove ${word}`} title="Remove" disabled={saving}
                onClick={() => void onSave(words.filter((old) => old !== word))}>
                <X size={13} />
              </button>
            </li>
          ))}
        </ul>
      )}
      <form className="flex gap-2" onSubmit={(event) => void add(event)}>
        <input className="field !text-[13px]" value={draft} placeholder="A name or word, or several with commas" aria-label="New vocabulary word" autoComplete="off" spellCheck={false}
          onChange={(event) => setDraft(event.target.value)} />
        <button type="submit" className="btn shrink-0" disabled={!draft.replace(/,/g, '').trim() || saving}>Add</button>
      </form>
      <span className="mt-1 block text-[13px] leading-snug text-muted">
        Names and special words a speech server should expect. The built-in voice does not use this list.
      </span>
    </div>
  )
}

/** The server does the clean-up, so the box shows exactly what a spoken sentence would become. */
function TryWords() {
  const [text, setText] = useState(SAMPLE)
  const [result, setResult] = useState<{ before: string; after: string } | null>(null)
  const [busy, setBusy] = useState(false)

  async function run(event: React.FormEvent) {
    event.preventDefault()
    setBusy(true)
    try {
      setResult({ before: text, after: (await api.cleanTranscript(text)).text })
    } catch (error) {
      fail(error)
    } finally {
      setBusy(false)
    }
  }

  return (
    <form onSubmit={(event) => void run(event)}>
      <span className="mb-1 block text-[13.5px] font-medium">Try</span>
      <div className="flex gap-2">
        <input className="field !text-[13px]" value={text} aria-label="Sample sentence" spellCheck={false}
          onChange={(event) => { setText(event.target.value); setResult(null) }} />
        <button type="submit" className="btn shrink-0" disabled={!text.trim() || busy}>Try</button>
      </div>
      {result && (
        <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[13px]" aria-live="polite">
          <dt className="text-muted">Before</dt>
          <dd className="min-w-0 break-words">{result.before}</dd>
          <dt className="text-muted">After</dt>
          <dd className="min-w-0 break-words font-medium">{result.after || <span className="font-normal text-muted">Nothing left</span>}</dd>
        </dl>
      )}
    </form>
  )
}
