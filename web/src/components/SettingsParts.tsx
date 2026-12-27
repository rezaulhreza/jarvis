import { useEffect, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { fail } from '../lib/store'

export function Field({ label, help, children }: { label: string; help?: React.ReactNode; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 block text-[13.5px] font-medium">{label}</span>
      {children}
      {help && <span className="mt-1 block text-[13px] leading-snug text-muted">{help}</span>}
    </label>
  )
}

export function Section({ title, intro, children }: { title: string; intro?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className="mb-7">
      <h3 className="text-[15px] font-semibold">{title}</h3>
      {intro && <p className="mt-0.5 text-[13.5px] text-muted">{intro}</p>}
      <div className="mt-3 space-y-3">{children}</div>
    </section>
  )
}

/** A text setting that saves when the field loses focus or Enter is pressed. */
export function SavedInput({ value, onSave, placeholder, type = 'text', label }: {
  value: string; onSave: (value: string) => Promise<unknown>; placeholder?: string; type?: string; label?: string
}) {
  const [draft, setDraft] = useState(value)
  const [saving, setSaving] = useState(false)
  useEffect(() => setDraft(value), [value])
  async function save() {
    if (draft.trim() === value.trim()) return
    setSaving(true)
    try {
      await onSave(draft.trim())
    } catch (error) {
      fail(error)
      setDraft(value)
    } finally {
      setSaving(false)
    }
  }
  return (
    <span className="relative block">
      <input className="field mono !text-[13px]" type={type} value={draft} placeholder={placeholder} aria-label={label} autoComplete="off" spellCheck={false}
        onChange={(event) => setDraft(event.target.value)} onBlur={() => void save()}
        onKeyDown={(event) => { if (event.key === 'Enter') (event.target as HTMLInputElement).blur() }} />
      {saving && <Loader2 size={14} className="spin absolute right-2.5 top-2.5 text-muted" aria-label="Saving" />}
    </span>
  )
}
