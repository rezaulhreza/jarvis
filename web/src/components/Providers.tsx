// Settings, AIs: the ones in use at the top, then every AI that can be added.

import { useMemo, useState } from 'react'
import { Check, ChevronDown, ExternalLink, Loader2, Search, Trash2 } from 'lucide-react'
import clsx from 'clsx'
import { listedAs, useListedAIs } from '../lib/ais'
import { api } from '../lib/api'
import { count } from '../lib/format'
import { actions, fail, toast, useStore } from '../lib/store'
import type { Checked, ListedAI, ModelRow, ProviderRow } from '../lib/types'
import { AILogo } from './AILogo'
import { Dialog } from './Dialog'
import { SavedInput } from './SettingsParts'

// One empty list while the app loads: a new array on every read would make React render again and again.
const NO_PROVIDERS: ProviderRow[] = []

const GROUPS: { id: ListedAI['group']; title: string }[] = [
  { id: 'own', title: 'Your plans and agents' },
  { id: 'local', title: 'On your computer' },
  { id: 'maker', title: 'From the makers' },
  { id: 'host', title: 'Fast and open models' },
  { id: 'router', title: 'Many AIs with one key' },
  { id: 'more', title: 'More providers' },
]

const CUSTOM: ListedAI = { id: '', name: 'Another server', about: 'Any OpenAI-compatible address', group: 'local' }
const host = (url?: string) => { try { return url ? new URL(url).host : '' } catch { return '' } }

// --- your AIs --------------------------------------------------------------------

function keyLine(row: ProviderRow): string {
  if (row.key_source?.startsWith('env:')) return `Uses the key in your environment (${row.key_source.slice(4)}).`
  if (row.key_source === 'settings') return 'Your key is saved on this computer.'
  return ''
}

function YourAI({ row, ai, inUse, model, onUse }: { row: ProviderRow; ai?: ListedAI; inUse: boolean; model?: string; onUse: () => void }) {
  const [open, setOpen] = useState(false)
  const [key, setKey] = useState('')
  const [saving, setSaving] = useState(false)
  const showKey = row.kind !== 'agent' && (row.needs_key || row.custom)
  const showUrl = row.kind !== 'agent' && (row.kind === 'local' || row.custom)
  const speech = !ai && row.kind === 'api' && !row.custom // Deepgram and ElevenLabs: no chat models

  async function run(task: () => Promise<unknown>, done: string) {
    setSaving(true)
    try {
      await task()
      await actions.refresh()
      toast(done)
    } catch (error) { fail(error) } finally { setSaving(false) }
  }

  const how = speech ? 'Speech only' : { subscription: 'Your plan', agent: 'Your agent', local: `On this computer, ${row.detail}`,
    api: row.custom && !ai ? host(row.base_url ?? undefined) : 'Your key' }[row.kind]
  const status = !row.ready ? row.detail : inUse && model ? `${model}, ${how.charAt(0).toLowerCase()}${how.slice(1)}` : how
  return (
    <li className={clsx('rounded-lg border', inUse ? 'border-accent' : 'border-line')}>
      <div className="flex items-center gap-3 px-3 py-2">
        <AILogo ai={ai} name={row.label} />
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span className="truncate font-medium leading-tight">{row.label}</span>
            {inUse && <span className="shrink-0 rounded-full bg-accent px-2 text-[11.5px] font-medium leading-[18px] text-accent-ink">In use</span>}
          </div>
          <div className={clsx('truncate text-[13px] leading-snug', row.ready ? 'text-muted' : 'text-warn')}>{status}</div>
        </div>
        {row.ready && !speech && <button type="button" className="btn btn-sm shrink-0" onClick={onUse}>{inUse ? 'Change' : 'Use'}</button>}
        <button type="button" className="icon-btn shrink-0" aria-expanded={open} aria-label={`Settings of ${row.label}`} title="Settings" onClick={() => setOpen(!open)}>
          <ChevronDown size={16} className={clsx('transition-transform', open && 'rotate-180')} />
        </button>
      </div>
      {open && (
        <div className="space-y-3 border-t border-line px-3 py-3 text-[13.5px]">
          {!row.ready && row.hint && <p className="[overflow-wrap:anywhere]">{row.hint}</p>}
          {row.kind === 'subscription' && (
            <label className="flex cursor-pointer items-start gap-2.5">
              <input type="checkbox" role="switch" className="mt-1" checked={Boolean(row.lean)} disabled={saving}
                onChange={(event) => void run(() => api.setProvider(row.id, { lean: event.target.checked }), 'Saved.')} />
              <span>
                <span className="font-medium">Fewer tools</span>
                <span className="block text-muted">{row.lean ? 'Uses a small set of tools and leaves more room for the chat.' : 'Uses all of its own tools and your plugins.'}</span>
              </span>
            </label>
          )}
          {showUrl && (
            <label className="block">
              <span className="mb-1 block font-medium">Address</span>
              <SavedInput value={row.base_url ?? ''} placeholder="http://localhost:11434/v1"
                onSave={async (value) => { await api.setProvider(row.id, { base_url: value || null }); await actions.refresh() }} />
            </label>
          )}
          {showKey && (
            <form onSubmit={(event) => {
              event.preventDefault()
              if (key.trim()) void run(() => api.setProvider(row.id, { api_key: key.trim() }), 'Key saved.').then(() => setKey(''))
            }}>
              <label htmlFor={`key-${row.id}`} className="mb-1 block font-medium">API key</label>
              <div className="flex gap-2">
                <input id={`key-${row.id}`} className="field mono !text-[13px]" type="password" autoComplete="off" value={key}
                  placeholder={row.key_source ? 'Paste a new key' : 'Paste the API key'} onChange={(event) => setKey(event.target.value)} />
                <button type="submit" className="btn shrink-0" disabled={!key.trim() || saving}>Save</button>
              </div>
              {keyLine(row) && <p className="mt-1 text-[13px] text-muted">{keyLine(row)}</p>}
            </form>
          )}
          {row.kind === 'agent' && <p className="text-muted">This agent has its own settings and its own sign-in.</p>}
          {(row.custom || row.key_source === 'settings') && (
            <button type="button" className="btn btn-danger btn-sm" disabled={saving}
              onClick={() => void run(() => api.deleteProvider(row.id), `${row.label} removed.`)}><Trash2 size={14} /> Remove</button>
          )}
        </div>
      )}
    </li>
  )
}

// --- add an AI -------------------------------------------------------------------

const refusal = (found: Checked | null): string => (found && !found.ok ? [found.error, found.hint].filter(Boolean).join(' ') : '')

/** The first step: a key, an address or a sign-in. It is tried before it is saved. */
function Connect({ ai, row, onDone }: { ai: ListedAI; row?: ProviderRow; onDone: (id: string, models: ModelRow[]) => void }) {
  const custom = !ai.id
  const local = ai.group === 'local'
  const [name, setName] = useState('')
  const [url, setUrl] = useState(custom ? '' : ai.url ?? '')
  const [key, setKey] = useState('')
  const [busy, setBusy] = useState(false)
  const [found, setFound] = useState<Checked | null>(null)
  const id = custom ? name.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') : ai.id
  const taken = useStore((state) => custom && Boolean(state.app?.providers.some((item) => item.id === id)))
  const valid = custom ? Boolean(id) && !taken && /^https?:\/\/.+/.test(url.trim()) : local || Boolean(key.trim())

  if (ai.group === 'own' || (!ai.url && !custom)) {
    return (
      <div className="space-y-4">
        <p className="[overflow-wrap:anywhere]">{row?.hint || row?.detail || 'Install it on this computer first.'}</p>
        <button type="button" className="btn btn-primary" disabled={busy} onClick={() => {
          setBusy(true)
          void actions.refresh().finally(() => setBusy(false))
        }}>{busy && <Loader2 size={14} className="spin" />} Check again</button>
      </div>
    )
  }

  async function save(models: ModelRow[]) {
    const fields: Record<string, string | null> = {}
    if (key.trim()) fields.api_key = key.trim()
    if (custom) Object.assign(fields, { base_url: url.trim(), label: name.trim() })
    else if (local && url.trim() !== ai.url) fields.base_url = url.trim()
    await api.setProvider(id, fields)
    await actions.refresh()
    onDone(id, models)
  }

  async function connect(event: React.FormEvent) {
    event.preventDefault()
    if (!valid || busy) return
    setBusy(true)
    setFound(null)
    try {
      const answer = await api.checkProvider(custom || local ? { id, base_url: url.trim(), api_key: key.trim(), label: name.trim() || ai.name } : { id, api_key: key.trim() })
      setFound(answer)
      if (answer.ok) await save(answer.models)
    } catch (error) { fail(error) } finally { setBusy(false) }
  }

  return (
    <form onSubmit={(event) => void connect(event)} className="space-y-4">
      {custom && (
        <label className="block">
          <span className="mb-1 block text-[13.5px] font-medium">Name</span>
          <input data-autofocus className="field" value={name} placeholder="My server" onChange={(event) => setName(event.target.value)} />
          {taken && <span className="mt-1 block text-[13px] text-danger">You already have an AI with this name.</span>}
        </label>
      )}
      {(custom || local) && (
        <label className="block">
          <span className="mb-1 block text-[13.5px] font-medium">Address</span>
          <input data-autofocus={custom ? undefined : true} className="field mono !text-[13px]" value={url} placeholder="https://host/v1" spellCheck={false}
            onChange={(event) => setUrl(event.target.value)} />
        </label>
      )}
      {(custom || !local) && (
        <div>
          <label htmlFor="new-key" className="mb-1 block text-[13.5px] font-medium">API key{custom && <span className="font-normal text-muted">, if it needs one</span>}</label>
          <input id="new-key" data-autofocus={custom ? undefined : true} className="field mono !text-[13px]" type="password" autoComplete="off" value={key}
            placeholder="Paste your key" onChange={(event) => { setKey(event.target.value); setFound(null) }} />
          <div className="mt-1.5 flex flex-wrap justify-between gap-x-4 text-[13px] text-muted">
            <span>It stays on this computer.</span>
            {ai.key_page && (
              <a href={ai.key_page} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-accent hover:underline">
                {ai.group === 'more' ? `Open ${ai.name}` : 'Get a key'} <ExternalLink size={12} aria-hidden />
              </a>
            )}
          </div>
        </div>
      )}
      {refusal(found) && <p role="alert" className="rounded-md bg-danger-soft px-3 py-2 text-[13.5px] text-danger [overflow-wrap:anywhere]">{refusal(found)}</p>}
      <div className="flex gap-2">
        <button type="submit" className="btn btn-primary" disabled={!valid || busy}>{busy && <Loader2 size={14} className="spin" />} {busy ? 'Connecting' : 'Connect'}</button>
        {/* Some servers have no list of models. A refused key is never saved this way. */}
        {found && !found.ok && found.kind !== 'auth' && (
          <button type="button" className="btn" disabled={busy} onClick={() => { setBusy(true); save([]).catch(fail).finally(() => setBusy(false)) }}>Add it anyway</button>
        )}
      </div>
    </form>
  )
}

const NOT_CHAT = /embed|whisper|tts|speech|transcri|rerank|moderation|dall-e|image|guard|ocr/i

/** The second step: a model. It answers once before it is used, because some servers list models with any key. */
function PickModel({ id, given, onClose }: { id: string; given: ModelRow[] | null; onClose: () => void }) {
  const chat = useStore((state) => state.app?.chat)
  const [models, setModels] = useState(given)
  const [error, setError] = useState('')
  const [query, setQuery] = useState('')
  const [chosen, setChosen] = useState(chat?.provider === id ? chat.model ?? '' : given?.length === 1 ? given[0].id : '')
  const [busy, setBusy] = useState(false)
  const [asked, setAsked] = useState(false)
  if (!models && !asked) {
    setAsked(true)
    api.models(id).then((answer) => { setModels(answer.models); setChosen((now) => now || answer.default || '') },
      (problem) => { setModels([]); setError(problem instanceof Error ? problem.message : 'The list of models did not load.') })
  }
  const needle = query.trim().toLowerCase()
  const chats = useMemo(() => (models ?? []).filter((model) => !NOT_CHAT.test(model.id)), [models])
  const shown = useMemo(() => chats.filter((model) => `${model.id} ${model.name}`.toLowerCase().includes(needle)), [chats, needle])
  const typed = query.trim()

  async function use() {
    setBusy(true)
    setError('')
    try {
      const answer = await api.tryModel(id, chosen)
      if (!answer.ok) { setError(refusal(answer)); return }
      await api.setChat({ provider: id, model: chosen })
      await actions.refresh()
      toast(`New chats use ${models?.find((model) => model.id === chosen)?.name ?? chosen}.`)
      onClose()
    } catch (problem) { fail(problem) } finally { setBusy(false) }
  }

  return (
    <div className="space-y-3">
      <div className="relative">
        <Search size={15} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted" aria-hidden />
        <input data-autofocus className="field !pl-8" placeholder={chats.length ? `Find one of ${count(chats.length, 'model')}` : 'Type the name of a model'} aria-label="Find a model"
          value={query} onChange={(event) => setQuery(event.target.value)} />
      </div>
      <div role="radiogroup" aria-label="Model" className="h-60 overflow-y-auto rounded-lg border border-line p-1">
        {!models && <div className="flex items-center gap-2 p-2 text-[13.5px] text-muted"><Loader2 size={14} className="spin" /> Reading the models</div>}
        {shown.slice(0, 300).map((model) => (
          <button key={model.id} type="button" role="radio" aria-checked={chosen === model.id} onClick={() => setChosen(model.id)}
            className={clsx('flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left', chosen === model.id ? 'bg-accent-soft' : 'hover:bg-sunken')}>
            <span className="flex h-4 w-4 shrink-0 items-center justify-center text-accent">{chosen === model.id && <Check size={14} />}</span>
            <span className="min-w-0 flex-1 truncate text-[13.5px]">{model.id === 'default' ? model.label : model.name}</span>
            {model.id !== 'default' && model.id !== model.name && <span className="mono hidden max-w-[50%] shrink-0 truncate text-[12px] text-muted sm:block">{model.id}</span>}
          </button>
        ))}
        {models && !shown.length && (typed
          ? <button type="button" className="btn btn-ghost" onClick={() => setChosen(typed)}>{chosen === typed ? <Check size={14} /> : null} Use the name “{typed}”</button>
          : <p className="p-2 text-[13.5px] text-muted">This AI gives no list. Type the name of a model above.</p>)}
      </div>
      {error && <p role="alert" className="rounded-md bg-danger-soft px-3 py-2 text-[13.5px] text-danger [overflow-wrap:anywhere]">{error}</p>}
      <div className="flex gap-2">
        <button type="button" className="btn btn-primary" disabled={!chosen || busy} onClick={() => void use()}>{busy && <Loader2 size={14} className="spin" />} {busy ? 'Trying it' : 'Use for new chats'}</button>
        <button type="button" className="btn" onClick={onClose}>Not now</button>
      </div>
    </div>
  )
}

interface Chosen { ai: ListedAI; id?: string; models?: ModelRow[]; added?: boolean }

function AddDialog({ start, onClose }: { start: Chosen; onClose: () => void }) {
  const [now, setNow] = useState(start)
  const row = useStore((state) => state.app?.providers.find((item) => item.id === (now.id ?? now.ai.id)))
  // A plan or an agent is ready as soon as it is signed in.
  const id = now.id ?? (now.ai.group === 'own' && row?.ready ? now.ai.id : undefined)
  const name = row?.label ?? now.ai.name
  return (
    <Dialog title={id ? (now.added ? `${name} is connected` : name) : `Add ${now.ai.id ? name : 'a server'}`} onClose={onClose} className="w-[30rem]">
      <div className="max-h-[calc(100dvh-6rem)] overflow-y-auto p-5">
        <div className="mb-5 flex items-center gap-3">
          <AILogo ai={now.ai} name={now.id || now.ai.id ? name : '+'} size={44} />
          <div className="min-w-0">
            <div className="truncate text-[16px] font-semibold">{name}</div>
            <div className="truncate text-[13.5px] text-muted">{id ? 'Pick the model for new chats' : now.ai.about ?? host(now.ai.url)}</div>
          </div>
        </div>
        {id ? <PickModel key={id} id={id} given={now.models?.length ? now.models : null} onClose={onClose} />
          : <Connect ai={now.ai} row={row} onDone={(added, models) => setNow({ ai: now.ai, id: added, models, added: true })} />}
      </div>
    </Dialog>
  )
}

export function Providers() {
  const providers = useStore((state) => state.app?.providers ?? NO_PROVIDERS)
  const chat = useStore((state) => state.app?.chat)
  const list = useListedAIs()
  const [query, setQuery] = useState('')
  const [chosen, setChosen] = useState<Chosen | null>(null)

  const mine = useMemo(() => providers.filter((row) => row.ready || row.custom || row.key_source === 'settings' || row.id === chat?.provider)
    .sort((a, b) => Number(b.id === chat?.provider) - Number(a.id === chat?.provider) || Number(b.ready) - Number(a.ready)), [providers, chat?.provider])
  const groups = useMemo(() => {
    const have = new Set(mine.map((row) => row.id))
    const needle = query.trim().toLowerCase()
    // The speech services are providers too, but they are not in the list of AIs.
    const speech = providers.filter((row) => list.length && !row.custom && !list.some((item) => item.id === row.id))
      .map((row): ListedAI => ({ id: row.id, name: row.label, about: 'Speech only', group: 'more', url: row.base_url ?? 'speech' }))
    const all = [...list, ...speech, CUSTOM].filter((item) => !have.has(item.id)
      && (!needle || `${item.name} ${item.about ?? ''} ${item.id} ${host(item.url)}`.toLowerCase().includes(needle)))
    return GROUPS.map((group) => ({ ...group, items: all.filter((item) => item.group === group.id) })).filter((group) => group.items.length)
  }, [list, mine, providers, query])

  return (
    <>
      <h3 className="text-[15px] font-semibold">Your AIs</h3>
      {mine.length ? (
        <ul className="mb-6 mt-3 space-y-1.5">
          {mine.map((row) => {
            const ai = listedAs(list, row.id, row)
            return <YourAI key={row.id} row={row} ai={ai} inUse={row.id === chat?.provider} model={chat?.model_name || chat?.model || undefined}
              onUse={() => setChosen({ ai: ai ?? { ...CUSTOM, name: row.label }, id: row.id })} />
          })}
        </ul>
      ) : <p className="mb-8 mt-1 text-[13.5px] text-muted">None yet. Pick one below.</p>}

      <div className="sticky -top-4 z-10 -mx-5 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 bg-surface px-5 py-3 shadow-[0_-4px_0_var(--surface)]">
        <h3 className="text-[15px] font-semibold">Add an AI</h3>
        <div className="relative w-full sm:w-64">
          <Search size={15} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted" aria-hidden />
          <input type="search" className="field !pl-8" placeholder={list.length ? `Search ${list.length} AIs` : 'Search'} aria-label="Search AIs" value={query} onChange={(event) => setQuery(event.target.value)} />
        </div>
      </div>
      {groups.map((group) => (
        <section key={group.id} className="mb-5">
          <h4 className="mb-2 text-[13px] font-medium text-muted">{group.title}</h4>
          <ul className="grid gap-2 sm:grid-cols-2 md:grid-cols-3">
            {group.items.map((item) => (
              <li key={item.id || 'custom'} className="ai-tile">
                <button type="button" onClick={() => setChosen({ ai: item })}
                  className="flex h-[52px] w-full items-center gap-2.5 rounded-lg border border-line px-2.5 text-left hover:border-line-strong hover:bg-sunken focus-visible:-outline-offset-2">
                  <AILogo ai={item} name={item.id ? item.name : '+'} size={30} />
                  <span className="min-w-0">
                    <span className="block truncate text-[13.5px] font-medium leading-tight">{item.name}</span>
                    <span className="block truncate text-[12.5px] leading-tight text-muted">{item.about ?? host(item.url)}</span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      ))}
      {list.length > 0 && !groups.length && (
        <p className="py-4 text-[13.5px] text-muted">No AI called “{query.trim()}”.{' '}
          <button type="button" className="text-accent hover:underline" onClick={() => setChosen({ ai: CUSTOM })}>Add it by its address</button></p>
      )}
      {chosen && <AddDialog start={chosen} onClose={() => setChosen(null)} />}
    </>
  )
}
