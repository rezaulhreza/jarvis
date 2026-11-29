import { useEffect, useRef, useState } from 'react'
import { Copy, Loader2, Trash2, Upload } from 'lucide-react'
import clsx from 'clsx'
import { api, ApiError } from '../lib/api'
import { BUILT_IN_COMMANDS } from '../lib/commands'
import type { BuiltinConnector, Connector, Skill } from '../lib/api'
import { compactNumber, count, exactTime, KIND_LABELS, relativeTime, untilTime } from '../lib/format'
import { actions, fail, toast, useStore } from '../lib/store'
import type { SettingsTab } from '../lib/store'
import type { Limits, ProviderRow, UsageTotal, Workflow } from '../lib/types'
import { Dialog } from './Dialog'
import { WakeSetting } from './WakeWord'
import { LocalVoiceSettings } from './LocalVoice'
import { VoiceWords } from './VoiceWords'
import { sampleVoice } from '../lib/voice'

// One empty list while the app loads: a new array on every read would make React render again and again.
const NO_PROVIDERS: ProviderRow[] = []

const TABS: { id: SettingsTab; label: string }[] = [
  { id: 'models', label: 'Models' },
  { id: 'routing', label: 'Routing' },
  { id: 'voice', label: 'Voice and images' },
  { id: 'web', label: 'Web tools' },
  { id: 'computer', label: 'Computer use' },
  { id: 'connectors', label: 'Connectors' },
  { id: 'skills', label: 'Skills' },
  { id: 'workflows', label: 'Workflows' },
  { id: 'knowledge', label: 'Documents' },
  { id: 'memory', label: 'Memory' },
  { id: 'usage', label: 'Usage' },
]

function Field({ label, help, children }: { label: string; help?: React.ReactNode; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 block text-[13.5px] font-medium">{label}</span>
      {children}
      {help && <span className="mt-1 block text-[13px] leading-snug text-muted">{help}</span>}
    </label>
  )
}

function Section({ title, intro, children }: { title: string; intro?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className="mb-7">
      <h3 className="text-[15px] font-semibold">{title}</h3>
      {intro && <p className="mt-0.5 text-[13.5px] text-muted">{intro}</p>}
      <div className="mt-3 space-y-3">{children}</div>
    </section>
  )
}

/** A text setting that saves when the field loses focus or Enter is pressed. */
function SavedInput({ value, onSave, placeholder, type = 'text', label }: {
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

// --- models ----------------------------------------------------------------------

function keyLine(row: ProviderRow): string {
  if (row.key_source?.startsWith('env:')) return `Key from your environment (${row.key_source.slice(4)}).`
  if (row.key_source === 'settings') return 'A key is saved in settings.'
  if (row.needs_key) return row.key_env ? `No key. Paste one here, or set ${row.key_env}.` : 'No key.'
  return ''
}

function ProviderCard({ row }: { row: ProviderRow }) {
  const [key, setKey] = useState('')
  const [saving, setSaving] = useState(false)
  const agent = row.kind === 'agent' // another agent app: nothing to fill in here
  const showKey = !agent && (row.needs_key || row.custom)
  const showUrl = !agent && (row.kind === 'local' || row.custom)

  async function run(task: () => Promise<unknown>, done: string) {
    setSaving(true)
    try {
      await task()
      await actions.refresh()
      toast(done)
    } catch (error) {
      fail(error)
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="rounded-lg border border-line px-3.5 py-3">
      <div className="flex items-start gap-2">
        <span className={clsx('mt-[7px] h-2 w-2 shrink-0 rounded-full', row.ready ? 'bg-ok' : 'bg-line-strong')} aria-hidden />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-baseline gap-x-2">
            <span className="font-medium">{row.label}</span>
            <span className={clsx('text-[13px]', row.ready ? 'text-ok' : 'text-muted')}>{row.ready ? `Ready. ${row.detail}` : row.detail}</span>
          </div>
          {!row.ready && row.hint && <div className="text-[13.5px] text-ink-2 [overflow-wrap:anywhere]">{row.hint}</div>}
          {/* With no key at all, the hint above already says where a key goes. */}
          {keyLine(row) && !(!row.ready && row.hint && !row.key_source) && <div className="text-[13px] text-muted">{keyLine(row)}</div>}
        </div>
        {row.custom && (
          <button type="button" className="icon-btn shrink-0" aria-label={`Remove ${row.label}`} title="Remove this server" disabled={saving}
            onClick={() => void run(() => api.deleteProvider(row.id), 'Server removed.')}><Trash2 size={15} /></button>
        )}
      </div>
      {row.kind === 'subscription' && (
        <label className="mt-2.5 flex cursor-pointer items-start gap-2.5 pl-4 text-[13.5px]">
          <input type="checkbox" role="switch" className="mt-1" checked={Boolean(row.lean)} disabled={saving}
            onChange={(event) => void run(() => api.setProvider(row.id, { lean: event.target.checked }), 'Saved.')} />
          <span>
            <span className="font-medium">Fewer tools</span>
            <span className="block text-muted">{row.lean ? 'Uses a small set of tools and leaves more room for the chat.' : 'Uses all of its own tools and your plugins.'}</span>
          </span>
        </label>
      )}
      {(showKey || showUrl) && (
        <div className="mt-2.5 grid gap-2 pl-4 sm:grid-cols-2">
          {showUrl && (
            <SavedInput value={row.base_url ?? ''} label={`${row.label} address`} placeholder="http://localhost:11434/v1"
              onSave={async (value) => { await api.setProvider(row.id, { base_url: value || null }); await actions.refresh() }} />
          )}
          {showKey && (
            <form className="flex gap-2" onSubmit={(event) => {
              event.preventDefault()
              if (key.trim()) void run(() => api.setProvider(row.id, { api_key: key.trim() }), 'Key saved.').then(() => setKey(''))
            }}>
              <input className="field mono !text-[13px]" type="password" autoComplete="off" value={key} aria-label={`${row.label} API key`}
                placeholder={row.key_source ? 'Paste a new key' : 'Paste the API key'} onChange={(event) => setKey(event.target.value)} />
              <button type="submit" className="btn shrink-0" disabled={!key.trim() || saving}>Save</button>
              {row.key_source === 'settings' && (
                <button type="button" className="btn shrink-0" disabled={saving}
                  onClick={() => void run(() => api.setProvider(row.id, { api_key: null }), 'Key removed.')}>Clear</button>
              )}
            </form>
          )}
        </div>
      )}
    </div>
  )
}

function AddServer() {
  const [id, setId] = useState('')
  const [url, setUrl] = useState('')
  const [key, setKey] = useState('')
  const [saving, setSaving] = useState(false)
  const valid = /^[a-z0-9][a-z0-9_-]*$/i.test(id) && /^https?:\/\/.+/.test(url.trim())
  async function add(event: React.FormEvent) {
    event.preventDefault()
    if (!valid) return
    setSaving(true)
    try {
      await api.setProvider(id, { base_url: url.trim(), api_key: key.trim() || null })
      await actions.refresh()
      setId(''); setUrl(''); setKey('')
      toast('Server added.')
    } catch (error) {
      fail(error)
    } finally {
      setSaving(false)
    }
  }
  return (
    <form onSubmit={add} className="grid gap-2 rounded-lg border border-dashed border-line-strong p-3.5 sm:grid-cols-[9rem_1fr]">
      <input className="field mono !text-[13px]" placeholder="name" aria-label="Server name" value={id} onChange={(event) => setId(event.target.value.trim())} />
      <input className="field mono !text-[13px]" placeholder="https://host/v1" aria-label="Server address" value={url} onChange={(event) => setUrl(event.target.value)} />
      <input className="field mono !text-[13px] sm:col-span-2" type="password" autoComplete="off" placeholder="API key, if the server needs one" aria-label="Server API key"
        value={key} onChange={(event) => setKey(event.target.value)} />
      <div className="sm:col-span-2"><button type="submit" className="btn" disabled={!valid || saving}>Add server</button></div>
    </form>
  )
}

function Models() {
  const providers = useStore((state) => state.app?.providers ?? NO_PROVIDERS)
  return (
    <>
      {(['local', 'subscription', 'api', 'agent'] as const).map((kind) => providers.some((row) => row.kind === kind) || kind === 'api' ? (
        <Section key={kind} title={KIND_LABELS[kind]}
          intro={kind === 'local' ? 'Models on this computer. Nothing leaves it.'
            : kind === 'subscription' ? 'Sign in with the official app. Jarvis never sees your password.'
              : kind === 'agent' ? 'Agent apps on this computer that you can chat with here.'
                : 'A key from your environment is used before one saved here.'}>
          {providers.filter((row) => row.kind === kind).map((row) => <ProviderCard key={row.id} row={row} />)}
          {kind === 'api' && (
            <div>
              <div className="mb-1.5 mt-4 text-[13.5px] font-medium">Add an OpenAI-compatible server</div>
              <AddServer />
            </div>
          )}
        </Section>
      ) : null)}
    </>
  )
}

// --- routing, voice, web ---------------------------------------------------------

const ROUTE_HELP = 'Write it as provider/model, for example ollama/llava.'

/** A route is provider/model. The server stores any text, so a typing mistake is caught here. */
function route(value: string): string | null {
  if (!value) return null
  if (!/^[\w.-]+\/\S+$/.test(value)) throw new ApiError(`"${value}" is not a route. Write it as provider/model.`, 400)
  return value
}

function Routing() {
  const app = useStore((state) => state.app)
  if (!app) return null
  const chat = app.chat
  const save = async (fields: Parameters<typeof api.setChat>[0]) => { await api.setChat(fields); await actions.refresh() }
  return (
    <>
      <Section title="Routes" intro="Leave a field empty to use the chat model.">
        <Field label="Vision model" help={`Describes images for models that cannot see them. ${ROUTE_HELP}`}>
          <SavedInput value={chat.vision ?? ''} placeholder="provider/model" onSave={(value) => save({ vision: route(value) })} />
        </Field>
        <Field label="Fast model" help={`Writes the summary when a long chat is shortened. ${ROUTE_HELP}`}>
          <SavedInput value={chat.fast ?? ''} placeholder="provider/model" onSave={(value) => save({ fast: route(value) })} />
        </Field>
        <Field label="Fallbacks" help="Tried in order when the chat model fails. Separate them with commas.">
          <SavedInput value={chat.fallbacks.join(', ')} placeholder="provider/model, provider/model"
            onSave={(value) => save({ fallbacks: value.split(',').map((item) => item.trim()).filter(Boolean).map((item) => route(item) as string) })} />
        </Field>
      </Section>
      <Section title="Persona" intro="How Jarvis talks and behaves in new chats.">
        <select className="field" aria-label="Persona" value={chat.persona}
          onChange={(event) => void save({ persona: event.target.value }).catch(fail)}>
          {(app.personas.includes(chat.persona) ? app.personas : [chat.persona, ...app.personas]).map((name) => <option key={name} value={name}>{name}</option>)}
        </select>
      </Section>
    </>
  )
}

function Voice() {
  const sections = useStore((state) => state.app?.sections)
  const capabilities = useStore((state) => state.app?.capabilities)
  if (!sections) return null
  const save = (section: string, key: string) => async (value: string) => {
    // "local" is the built-in voice; anything else is a speech server written as provider/model.
    const builtIn = (key === 'stt' || key === 'tts') && value.trim().toLowerCase() === 'local'
    await api.setSection(section, { [key]: key === 'voice' ? value || null : builtIn ? 'local' : route(value) })
    await actions.refresh()
  }
  const builtIn = capabilities?.stt_engine === 'local' || capabilities?.tts_engine === 'local'
  const nothing = !capabilities?.stt && !capabilities?.tts
  const voices = capabilities?.voices ?? []
  return (
    <>
      <Section title="Voice" intro={builtIn ? 'Jarvis uses its built-in voice, on this computer.'
        : nothing ? 'To talk with Jarvis, set up the voice on this computer, or set a speech server below.'
          : 'Jarvis uses the speech server set below.'}>
        <LocalVoiceSettings />
        <WakeSetting />
        <Field label="Speech-to-text model" help="Write it as provider/model, for example groq/whisper-large-v3-turbo, deepgram/nova-3 or elevenlabs/scribe_v2.">
          <SavedInput value={sections.voice.stt ?? ''} placeholder="local, or provider/model" onSave={save('voice', 'stt')} />
        </Field>
        <Field label="Text-to-speech model" help="Write it as provider/model, for example deepgram/flux-haley-en or elevenlabs/eleven_flash_v2_5.">
          <SavedInput value={sections.voice.tts ?? ''} placeholder="local, or provider/model" onSave={save('voice', 'tts')} />
        </Field>
        {voices.length ? <VoicePicker voices={voices} current={capabilities?.voice ?? voices[0]} /> : (
          <Field label="Voice name" help="The voice the speech server should use.">
            <SavedInput value={sections.voice.voice ?? ''} placeholder="alloy" onSave={save('voice', 'voice')} />
          </Field>
        )}
      </Section>
      <Section title="Words" intro="How Jarvis writes what it hears.">
        <VoiceWords />
      </Section>
      <Section title="Images" intro="Set a model and Jarvis can make images when you ask.">
        <Field label="Image model" help="Write it as provider/model.">
          <SavedInput value={sections.media.image ?? ''} placeholder="provider/model" onSave={save('media', 'image')} />
        </Field>
      </Section>
    </>
  )
}

/** "bf_emma" as "Emma (British, woman)". The first letter is the accent, the second a woman or a man. */
function voiceLabel(voice: string): string {
  const match = /^([ab])([fm])_(.+)$/.exec(voice)
  if (!match) return voice
  const name = match[3].charAt(0).toUpperCase() + match[3].slice(1)
  return `${name} (${match[1] === 'b' ? 'British' : 'American'}, ${match[2] === 'f' ? 'woman' : 'man'})`
}

/** The built-in voices, with a short sample of the chosen one. */
function VoicePicker({ voices, current }: { voices: string[]; current: string }) {
  const [playing, setPlaying] = useState(false)
  async function choose(voice: string) {
    try {
      await api.setSection('voice', { voice })
      await actions.refresh()
    } catch (error) { fail(error) }
  }
  async function play() {
    setPlaying(true)
    try { await sampleVoice(current) } catch (error) { fail(error) } finally { setPlaying(false) }
  }
  return (
    <div>
      <span className="mb-1 block text-[13.5px] font-medium">Voice</span>
      <div className="flex gap-2">
        <select className="field max-w-[16rem]" aria-label="Voice" value={current} onChange={(event) => void choose(event.target.value)}>
          {voices.map((voice) => <option key={voice} value={voice}>{voiceLabel(voice)}</option>)}
        </select>
        <button type="button" className="btn shrink-0" disabled={playing} onClick={() => void play()}>{playing ? 'Playing' : 'Play'}</button>
      </div>
    </div>
  )
}

function Web() {
  const web = useStore((state) => state.app?.sections.web)
  const [key, setKey] = useState('')
  if (!web) return null
  const save = (field: string) => async (value: string) => { await api.setSection('web', { [field]: value || null }); await actions.refresh() }
  async function saveKey(value: string | null) {
    try {
      await save('firecrawl_api_key')(value ?? '')
      setKey('')
      toast(value ? 'Key saved.' : 'Key removed.')
    } catch (error) { fail(error) }
  }
  return (
    <Section title="Web tools" intro="Web search works without setup. Add your own services to keep searches private.">
      <Field label="SearXNG address" help="Your own search service. Its settings must allow the JSON format.">
        <SavedInput value={web.searxng_url ?? ''} placeholder="http://localhost:8888" onSave={save('searxng_url')} />
      </Field>
      <Field label="Firecrawl address" help="Reads web pages. Leave it empty to use the Firecrawl cloud with a key.">
        <SavedInput value={web.firecrawl_url ?? ''} placeholder="http://localhost:3002" onSave={save('firecrawl_url')} />
      </Field>
      <Field label="Firecrawl API key" help={web.firecrawl_api_key ? 'A key is saved.' : 'Only needed for the Firecrawl cloud.'}>
        <span className="flex gap-2">
          <input className="field mono !text-[13px]" type="password" autoComplete="off" value={key} placeholder={web.firecrawl_api_key ? 'Paste a new key' : 'Paste the API key'}
            onChange={(event) => setKey(event.target.value)}
            onKeyDown={(event) => { if (event.key === 'Enter' && key.trim()) { event.preventDefault(); void saveKey(key.trim()) } }} />
          <button type="button" className="btn shrink-0" disabled={!key.trim()} onClick={() => void saveKey(key.trim())}>Save</button>
          {web.firecrawl_api_key && <button type="button" className="btn shrink-0" onClick={() => void saveKey(null)}>Clear</button>}
        </span>
      </Field>
    </Section>
  )
}

// --- computer use ----------------------------------------------------------------

/** Computer use: Jarvis sees the screen and uses the mouse and keyboard. Shown only when the server offers it. */
function Computer() {
  const computer = useStore((state) => state.app?.sections.computer)
  const [saving, setSaving] = useState(false)
  if (!computer) return null
  async function toggle(enabled: boolean) {
    setSaving(true)
    try {
      await api.setSection('computer', { enabled })
      await actions.refresh()
    } catch (error) {
      fail(error)
    } finally {
      setSaving(false)
    }
  }
  return (
    <Section title="Computer use">
      <label className="flex cursor-pointer items-start gap-2.5 text-[13.5px]">
        <input type="checkbox" role="switch" className="mt-1" checked={Boolean(computer.enabled)} disabled={saving}
          onChange={(event) => void toggle(event.target.checked)} />
        <span>
          <span className="font-medium">Let Jarvis use this computer</span>
          <span className="block text-muted">Jarvis can see your screen and use the mouse and keyboard.</span>
          <span className="block text-muted">It asks before each action, unless you chose Never ask.</span>
        </span>
      </label>
    </Section>
  )
}

// --- connectors ------------------------------------------------------------------

type Preset = { label: string; url: string; description: string }

/** Ready-made connectors, offered until they are added. */
function Presets({ added, onAdded }: { added: string[]; onAdded: () => void }) {
  const [presets, setPresets] = useState<Record<string, Preset>>({})
  const [busy, setBusy] = useState<string | null>(null)
  useEffect(() => { api.connectorPresets().then((data) => setPresets(data.presets), () => setPresets({})) }, [])
  const open = Object.entries(presets).filter(([name]) => !added.includes(name))
  if (!open.length) return null
  async function add(name: string, preset: Preset) {
    setBusy(name)
    try {
      await api.saveConnector(name, { url: preset.url })
      toast(`${preset.label} added.`)
      onAdded()
    } catch (error) {
      fail(error)
    } finally {
      setBusy(null)
    }
  }
  return (
    <div className="space-y-2">
      {open.map(([name, preset]) => (
        <div key={name} className="flex items-start gap-3 rounded-lg border border-line px-3.5 py-3">
          <div className="min-w-0 flex-1">
            <div className="font-medium">{preset.label}</div>
            <div className="text-[13.5px] text-ink-2">{preset.description}</div>
            {name === 'browser' && <div className="text-[13px] text-muted">The {preset.label} extension must be loaded in Chrome.</div>}
          </div>
          <button type="button" className="btn btn-sm shrink-0" disabled={busy !== null} onClick={() => void add(name, preset)}>
            {busy === name ? 'Adding' : 'Add'}
          </button>
        </div>
      ))}
    </div>
  )
}

/** Telegram, Google Workspace and other connectors that ship with Jarvis. They are set up from the command line. */
function BuiltinConnectors() {
  const [rows, setRows] = useState<BuiltinConnector[] | null>(null)
  useEffect(() => { api.builtinConnectors().then((data) => setRows(data.connectors), () => setRows([])) }, [])
  if (!rows?.length) return null
  async function copy(command: string) {
    try {
      await navigator.clipboard.writeText(command)
      toast('Command copied. Run it in a terminal.')
    } catch (error) { fail(error) }
  }
  return (
    <div className="space-y-2">
      <div className="text-[13.5px] font-medium">Built in</div>
      {rows.map((row) => (
        <div key={row.id} className="rounded-lg border border-line px-3.5 py-3">
          <div className="flex items-start gap-2">
            <span className={clsx('mt-[7px] h-2 w-2 shrink-0 rounded-full', row.state === 'ready' ? 'bg-ok' : row.state === 'attention' ? 'bg-warn' : 'bg-line-strong')} aria-hidden />
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-baseline gap-x-2">
                <span className="font-medium">{row.label}</span>
                <span className={clsx('text-[13px]', row.state === 'ready' ? 'text-ok' : 'text-muted')}>
                  {row.state === 'ready' ? 'Ready' : row.state === 'attention' ? 'Needs setup' : 'Not set up'}
                </span>
              </div>
              <div className="text-[13.5px] text-ink-2">{row.description}</div>
              <div className="text-[13px] text-muted">{row.message}</div>
              {row.services.length > 0 && <div className="text-[13px] text-muted">Available: {row.services.join(', ')}</div>}
              <div className="mt-1.5 flex flex-wrap items-center gap-2">
                <code className="mono rounded bg-sunken px-1.5 py-0.5 text-[12.5px]">{row.command}</code>
                <button type="button" className="icon-btn" aria-label={`Copy ${row.command}`} onClick={() => void copy(row.command)}><Copy size={14} /></button>
                <a className="text-[13px] text-accent underline-offset-2 hover:underline" href={row.guide} target="_blank" rel="noreferrer">Guide</a>
              </div>
            </div>
          </div>
        </div>
      ))}
    </div>
  )
}

function parseArgs(text: string): string[] {
  return text.match(/"[^"]*"|'[^']*'|\S+/g)?.map((part) => part.replace(/^["']|["']$/g, '')) ?? []
}

function parsePairs(text: string): Record<string, string> {
  const out: Record<string, string> = {}
  for (const line of text.split('\n')) {
    const index = line.indexOf('=')
    if (index > 0) out[line.slice(0, index).trim()] = line.slice(index + 1).trim()
  }
  return out
}

/** The start error of a connector, in words a person can act on. */
function connectorError(row: Connector): string {
  if (row.command && /Errno 2\b|No such file or directory/.test(row.error)) {
    return `Jarvis cannot find the command "${row.command}". Check that it is installed.`
  }
  return row.error
}

function ConnectorForm({ existing, onDone }: { existing?: Connector; onDone: () => void }) {
  const [name, setName] = useState(existing?.name ?? '')
  const [target, setTarget] = useState(existing?.url ?? [existing?.command, ...(existing?.args ?? [])].filter(Boolean).join(' '))
  const [secrets, setSecrets] = useState('')
  const [saving, setSaving] = useState(false)
  const remote = /^https?:\/\//.test(target.trim())
  const stored = existing ? (remote ? existing.headers : existing.env) : []
  const valid = /^[a-z0-9][a-z0-9_-]*$/i.test(name) && target.trim().length > 0

  async function save(event: React.FormEvent) {
    event.preventDefault()
    if (!valid) return
    const body: Record<string, unknown> = { enabled: existing?.enabled ?? true }
    if (remote) body.url = target.trim()
    else {
      const [command, ...args] = parseArgs(target)
      body.command = command
      body.args = args
    }
    // Leaving the box empty keeps the values that are stored; they are never sent back to this page.
    if (secrets.trim()) body[remote ? 'headers' : 'env'] = parsePairs(secrets)
    setSaving(true)
    try {
      const saved = (await api.saveConnector(name, body)).connectors.find((row) => row.name === name)
      if (saved?.enabled && saved.error) toast(`${name} is saved but did not start: ${connectorError(saved)}`, 'error')
      else toast('Connector saved.')
      if (!existing) { setName(''); setTarget(''); setSecrets('') }
      onDone()
    } catch (error) {
      fail(error)
    } finally {
      setSaving(false)
    }
  }

  return (
    <form onSubmit={save} className="space-y-2 rounded-lg border border-dashed border-line-strong p-3.5">
      <div className="grid gap-2 sm:grid-cols-[10rem_1fr]">
        <input className="field mono !text-[13px]" placeholder="name" aria-label="Connector name" value={name} disabled={Boolean(existing)}
          onChange={(event) => setName(event.target.value.trim())} />
        <input className="field mono !text-[13px]" placeholder="npx -y some-mcp-server   or   https://host/mcp" aria-label="Command or address"
          value={target} onChange={(event) => setTarget(event.target.value)} />
      </div>
      <textarea className="field mono !text-[13px]" rows={2} spellCheck={false} value={secrets} onChange={(event) => setSecrets(event.target.value)}
        aria-label={remote ? 'Headers' : 'Environment variables'}
        placeholder={`${remote ? 'Headers' : 'Environment variables'}, one NAME=value per line${stored.length ? `. Stored now: ${stored.join(', ')}. Leave empty to keep them.` : ''}`} />
      <div className="flex gap-2">
        <button type="submit" className="btn btn-primary" disabled={!valid || saving}>{existing ? 'Save' : 'Add connector'}</button>
        {existing && <button type="button" className="btn" onClick={onDone}>Cancel</button>}
      </div>
    </form>
  )
}

function Connectors() {
  const [data, setData] = useState<{ connectors: Connector[]; tool_names: string[] } | null>(null)
  const [editing, setEditing] = useState<string | null>(null)
  const reload = () => api.connectors().then(setData, fail)
  useEffect(() => { void reload() }, [])

  async function toggle(row: Connector) {
    try {
      await api.saveConnector(row.name, { ...(row.url ? { url: row.url } : { command: row.command, args: row.args }), enabled: !row.enabled })
      await reload()
    } catch (error) { fail(error) }
  }

  return (
    <Section title="Connectors" intro="Connect Jarvis to other apps, and add MCP servers to give it more tools.">
      <BuiltinConnectors />
      {!data ? <div className="text-muted">Loading</div> : (
        <>
          <div className="mt-2 text-[13.5px] font-medium">MCP servers</div>
          {data.connectors.map((row) => editing === row.name ? (
            <ConnectorForm key={row.name} existing={row} onDone={() => { setEditing(null); void reload() }} />
          ) : (
            <div key={row.name} className="rounded-lg border border-line px-3.5 py-3">
              <div className="flex items-start gap-2">
                <span className={clsx('mt-[7px] h-2 w-2 shrink-0 rounded-full', row.ready ? 'bg-ok' : row.enabled && row.error ? 'bg-danger' : 'bg-line-strong')} aria-hidden />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-baseline gap-x-2">
                    <span className="font-medium">{row.name}</span>
                    <span className={clsx('text-[13px]', row.ready ? 'text-ok' : 'text-muted')}>
                      {!row.enabled ? 'Off' : row.ready ? `Ready. ${count(row.tools, 'tool')}` : row.error ? 'Not available' : 'Starting'}
                    </span>
                  </div>
                  <div className="mono truncate text-[12.5px] text-muted">{row.url ?? [row.command, ...row.args].join(' ')}</div>
                  {row.enabled && row.error && <div className="text-[13px] text-danger [overflow-wrap:anywhere]">{connectorError(row)}</div>}
                </div>
                <button type="button" className="btn btn-sm shrink-0" onClick={() => void toggle(row)}>{row.enabled ? 'Turn off' : 'Turn on'}</button>
                <button type="button" className="btn btn-sm shrink-0" onClick={() => setEditing(row.name)}>Edit</button>
                <button type="button" className="icon-btn shrink-0" aria-label={`Remove ${row.name}`}
                  onClick={() => void api.deleteConnector(row.name).then(reload, fail)}><Trash2 size={15} /></button>
              </div>
            </div>
          ))}
          <Presets added={data.connectors.map((row) => row.name)} onAdded={() => void reload()} />
          {!data.connectors.length && <div className="text-[13.5px] text-muted">No connectors yet.</div>}
          <div>
            <div className="mb-1.5 mt-2 text-[13.5px] font-medium">Add a connector</div>
            <ConnectorForm onDone={() => void reload()} />
          </div>
        </>
      )}
    </Section>
  )
}

// --- skills ----------------------------------------------------------------------

function SkillEditor({ skill, onDone }: { skill?: Skill; onDone: (saved: Skill[] | null) => void }) {
  const [name, setName] = useState(skill?.name ?? '')
  const [description, setDescription] = useState(skill?.description ?? '')
  const [body, setBody] = useState(skill?.body ?? '')
  const [saving, setSaving] = useState(false)
  const valid = /^[a-z0-9][a-z0-9-]{1,48}$/.test(name) && description.trim().length > 0 && body.trim().length > 0
  async function save(event: React.FormEvent) {
    event.preventDefault()
    if (!valid) return
    setSaving(true)
    try {
      const { skills } = await api.saveSkill(name, { description, body })
      toast('Skill saved.')
      onDone(skills)
    } catch (error) {
      fail(error)
    } finally {
      setSaving(false)
    }
  }
  return (
    <form onSubmit={save} className="space-y-2 rounded-lg border border-dashed border-line-strong p-3.5">
      <input className="field mono !text-[13px]" placeholder="name, for example deploy-site" aria-label="Skill name" value={name} disabled={Boolean(skill)}
        onChange={(event) => setName(event.target.value.trim().toLowerCase())} />
      <input className="field" placeholder="What it does and when to use it" aria-label="Skill description" value={description}
        onChange={(event) => setDescription(event.target.value)} />
      <textarea className="field mono !text-[13px]" rows={9} spellCheck={false} aria-label="Skill steps" value={body}
        placeholder="The steps, in Markdown" onChange={(event) => setBody(event.target.value)} />
      <div className="flex gap-2">
        <button type="submit" className="btn btn-primary" disabled={!valid || saving}>Save skill</button>
        <button type="button" className="btn" onClick={() => onDone(null)}>Cancel</button>
      </div>
    </form>
  )
}

function Skills() {
  const [skills, setSkills] = useState<Skill[] | null>(null)
  const [editing, setEditing] = useState<string | null>(null) // a skill name, or "+" for a new one
  const [open, setOpen] = useState<string | null>(null)
  const reload = () => api.skills().then((data) => setSkills(data.skills), fail)
  useEffect(() => { void reload() }, [])
  const done = (saved: Skill[] | null) => { setEditing(null); if (saved) setSkills(saved) }

  return (
    <Section title="Skills" intro="Steps Jarvis follows for a task that comes up often. Jarvis can write them too.">
      {!skills ? <div className="text-muted">Loading</div> : (
        <>
          {skills.map((skill) => editing === skill.name ? <SkillEditor key={skill.name} skill={skill} onDone={done} /> : (
            <div key={skill.name} className="rounded-lg border border-line px-3.5 py-2.5">
              <div className="flex items-start gap-2">
                <button type="button" className="min-w-0 flex-1 text-left" aria-expanded={open === skill.name} onClick={() => setOpen(open === skill.name ? null : skill.name)}>
                  <span className="mono text-[13px] font-medium">{skill.name}</span>
                  {!skill.own && <span className="ml-2 rounded border border-line px-1.5 text-[11px] text-muted">built in</span>}
                  <span className="block text-[13.5px] text-muted">{skill.description}</span>
                </button>
                {skill.own && <button type="button" className="btn btn-sm shrink-0" onClick={() => setEditing(skill.name)}>Edit</button>}
                {skill.own && (
                  <button type="button" className="icon-btn shrink-0" aria-label={`Delete ${skill.name}`}
                    onClick={() => void api.deleteSkill(skill.name).then(reload, fail)}><Trash2 size={15} /></button>
                )}
              </div>
              {open === skill.name && <pre className="mono mt-2 max-h-72 overflow-auto whitespace-pre-wrap rounded-md border border-line bg-sunken px-3 py-2 text-[12.5px] leading-[1.5]">{skill.body}</pre>}
            </div>
          ))}
          {!skills.length && editing !== '+' && <div className="text-[13.5px] text-muted">No skills yet.</div>}
          {editing === '+' ? <SkillEditor onDone={done} /> : <div><button type="button" className="btn" onClick={() => setEditing('+')}>Write a skill</button></div>}
          <SkillSearch onInstalled={() => void reload()} />
        </>
      )}
    </Section>
  )
}

type SkillResult = Awaited<ReturnType<typeof api.searchSkills>>['results'][number]

function SkillSearch({ onInstalled }: { onInstalled: () => void }) {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<SkillResult[] | null>(null)
  const [busy, setBusy] = useState<string | null>(null) // "search", or the url being installed
  async function search(event: React.FormEvent) {
    event.preventDefault()
    if (!query.trim()) return
    setBusy('search')
    try {
      setResults((await api.searchSkills(query.trim())).results)
    } catch (error) {
      fail(error)
    } finally {
      setBusy(null)
    }
  }
  async function install(result: SkillResult) {
    setBusy(result.url)
    try {
      await api.installSkill(result.url)
      toast(`${result.name} installed.`)
      onInstalled()
    } catch (error) {
      fail(error)
    } finally {
      setBusy(null)
    }
  }
  return (
    <div className="border-t border-line pt-4">
      <div className="text-[13.5px] font-medium">Find skills other people published</div>
      <p className="mt-0.5 text-[13px] text-warn">A skill is instructions from someone else. Read it before you let Jarvis use it.</p>
      <form onSubmit={search} className="mt-2 flex gap-2">
        <input className="field" placeholder="Search skills" aria-label="Search skills" value={query} onChange={(event) => setQuery(event.target.value)} />
        <button type="submit" className="btn shrink-0" disabled={!query.trim() || busy === 'search'}>
          {busy === 'search' && <Loader2 size={14} className="spin" aria-hidden />} Search
        </button>
      </form>
      {results && (results.length ? (
        <ul className="mt-2 divide-y divide-line rounded-lg border border-line">
          {results.map((result) => (
            <li key={result.url} className="flex items-start gap-2 px-3 py-2 text-[13.5px]">
              <span className="min-w-0 flex-1">
                <a href={result.url} target="_blank" rel="noreferrer noopener" className="mono text-[13px] font-medium underline-offset-2 hover:underline">{result.name}</a>
                {result.stars > 0 && <span className="ml-2 text-[12px] text-muted">{result.stars} stars</span>}
                <span className="block text-muted [overflow-wrap:anywhere]">{result.description}</span>
              </span>
              <button type="button" className="btn btn-sm shrink-0" disabled={busy !== null} onClick={() => void install(result)}>
                {busy === result.url ? 'Installing' : 'Install'}
              </button>
            </li>
          ))}
        </ul>
      ) : <div className="mt-2 text-[13.5px] text-muted">Nothing found.</div>)}
    </div>
  )
}

// --- workflows -------------------------------------------------------------------

function WorkflowEditor({ workflow, onDone }: { workflow?: Workflow; onDone: (saved: boolean) => void }) {
  const [name, setName] = useState(workflow?.name ?? '')
  const [description, setDescription] = useState(workflow?.description ?? '')
  const [body, setBody] = useState(workflow?.body ?? '')
  const [saving, setSaving] = useState(false)
  const reserved = !workflow && BUILT_IN_COMMANDS.includes(name)
  const valid = /^[a-z0-9][a-z0-9_-]*$/.test(name) && !reserved && body.trim().length > 0
  async function save(event: React.FormEvent) {
    event.preventDefault()
    if (!valid) return
    setSaving(true)
    try {
      await api.saveWorkflow(name, { description, body })
      toast('Workflow saved.')
      onDone(true)
    } catch (error) {
      fail(error)
    } finally {
      setSaving(false)
    }
  }
  return (
    <form onSubmit={save} className="space-y-2 rounded-lg border border-dashed border-line-strong p-3.5">
      <input className="field mono !text-[13px]" placeholder="name, typed after / in the message box" aria-label="Workflow name" value={name} disabled={Boolean(workflow)}
        onChange={(event) => setName(event.target.value.trim().toLowerCase())} />
      {reserved && <div className="text-[13px] text-danger">/{name} is a built-in command. Choose another name.</div>}
      <input className="field" placeholder="What it does" aria-label="Workflow description" value={description}
        onChange={(event) => setDescription(event.target.value)} />
      <textarea className="field mono !text-[13px]" rows={7} spellCheck={false} aria-label="Workflow prompt" value={body}
        placeholder="The message to send. $ARGUMENTS becomes what you type after the name." onChange={(event) => setBody(event.target.value)} />
      <div className="flex gap-2">
        <button type="submit" className="btn btn-primary" disabled={!valid || saving}>Save workflow</button>
        <button type="button" className="btn" onClick={() => onDone(false)}>Cancel</button>
      </div>
    </form>
  )
}

function Workflows() {
  const workflows = useStore((state) => state.workflows)
  const [editing, setEditing] = useState<string | null>(null) // a workflow name, or "+" for a new one
  useEffect(() => { void actions.loadWorkflows() }, [])
  const done = (saved: boolean) => { setEditing(null); if (saved) void actions.loadWorkflows() }
  return (
    <Section title="Workflows" intro="A message you send often, saved under a name. Type / and the name to send it.">
      {workflows.map((workflow) => editing === workflow.name ? <WorkflowEditor key={workflow.name} workflow={workflow} onDone={done} /> : (
        <div key={workflow.name} className="flex items-start gap-2 rounded-lg border border-line px-3.5 py-2.5">
          <span className="min-w-0 flex-1">
            <span className="mono text-[13px] font-medium">/{workflow.name}</span>
            <span className="block text-[13.5px] text-muted [overflow-wrap:anywhere]">{workflow.description || workflow.body.slice(0, 120)}</span>
          </span>
          <button type="button" className="btn btn-sm shrink-0" onClick={() => setEditing(workflow.name)}>Edit</button>
          <button type="button" className="icon-btn shrink-0" aria-label={`Delete ${workflow.name}`}
            onClick={() => void api.deleteWorkflow(workflow.name).then(() => actions.loadWorkflows(), fail)}><Trash2 size={15} /></button>
        </div>
      ))}
      {!workflows.length && editing !== '+' && <div className="text-[13.5px] text-muted">No workflows yet.</div>}
      {editing === '+' ? <WorkflowEditor onDone={done} /> : <div><button type="button" className="btn" onClick={() => setEditing('+')}>Write a workflow</button></div>}
    </Section>
  )
}

// --- knowledge and memory --------------------------------------------------------

type KnowledgeData = Awaited<ReturnType<typeof api.knowledge>>

function Knowledge() {
  const embeddings = useStore((state) => state.app?.sections.knowledge.embeddings)
  const [data, setData] = useState<KnowledgeData | null>(null)
  const [busy, setBusy] = useState(false)
  const picker = useRef<HTMLInputElement>(null)

  const reload = () => api.knowledge().then(setData, fail)
  useEffect(() => { void reload() }, [])

  async function add(files: File[]) {
    setBusy(true)
    for (const file of files) {
      try {
        const result = await api.addKnowledge(file)
        toast(result.warning ? `${file.name} added. ${result.warning}` : `${file.name}: ${result.status}, ${count(result.chunks, 'part')}.`)
      } catch (error) {
        fail(error)
      }
    }
    setBusy(false)
    void reload()
  }

  const stats = data?.stats as { sources?: number; chunks?: number; needs_embedding?: number } | undefined
  return (
    <>
      <Section title="Documents" intro="Jarvis can search these files in any chat. They stay on this computer.">
        <div className="flex flex-wrap items-center gap-3">
          <input ref={picker} type="file" multiple hidden onChange={(event) => { void add(Array.from(event.target.files ?? [])); event.target.value = '' }} />
          <button type="button" className="btn" disabled={busy} onClick={() => picker.current?.click()}>
            {busy ? <Loader2 size={14} className="spin" aria-hidden /> : <Upload size={14} aria-hidden />} Add files
          </button>
          {stats && <span className="text-[13px] text-muted">{count(stats.sources ?? 0, 'document')}, {count(stats.chunks ?? 0, 'part')}{stats.needs_embedding ? `, ${stats.needs_embedding} not yet embedded` : ''}</span>}
        </div>
        {data && (data.sources.length ? (
          <ul className="divide-y divide-line rounded-lg border border-line">
            {data.sources.map((source) => (
              <li key={source.source} className="flex items-center gap-2 px-3 py-2 text-[13.5px]">
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-medium">{source.title || source.source}</span>
                  <span className="mono block truncate text-[12px] text-muted">{source.source}</span>
                </span>
                <span className="shrink-0 text-[12.5px] text-muted">{count(source.chunks, 'part')}</span>
                <button type="button" className="icon-btn shrink-0" aria-label={`Remove ${source.title || source.source}`}
                  onClick={() => void api.removeKnowledge(source.source).then(reload, fail)}><Trash2 size={15} /></button>
              </li>
            ))}
          </ul>
        ) : <div className="text-[13.5px] text-muted">No documents yet.</div>)}
      </Section>
      <Section title="Search by meaning" intro="Add an embedding model to find text by meaning as well as by word.">
        <Field label="Embedding model" help="Write it as provider/model, for example ollama/nomic-embed-text.">
          <SavedInput value={embeddings ?? ''} placeholder="provider/model"
            onSave={async (value) => { await api.setSection('knowledge', { embeddings: route(value) }); await actions.refresh() }} />
        </Field>
      </Section>
    </>
  )
}

const LIMITS = { user: 4000, memory: 6000 }

function MemoryEditor({ target, title, intro, initial }: { target: 'user' | 'memory'; title: string; intro: string; initial: string }) {
  const [saved, setSaved] = useState(initial)
  const [draft, setDraft] = useState(initial)
  const [saving, setSaving] = useState(false)
  const over = draft.length > LIMITS[target]
  async function save() {
    setSaving(true)
    try {
      const next = await api.setMemory({ [target]: draft })
      setSaved(next[target])
      setDraft(next[target])
      toast('Saved.')
    } catch (error) {
      fail(error)
    } finally {
      setSaving(false)
    }
  }
  return (
    <Section title={title} intro={intro}>
      <textarea className="field mono !text-[13px]" rows={8} value={draft} aria-label={title} spellCheck={false} onChange={(event) => setDraft(event.target.value)} />
      <div className="flex items-center gap-3">
        <button type="button" className="btn btn-primary" disabled={saving || over || draft === saved} onClick={() => void save()}>Save</button>
        {draft !== saved && <button type="button" className="btn" onClick={() => setDraft(saved)}>Discard changes</button>}
        <span className={clsx('ml-auto text-[12.5px]', over ? 'text-danger' : 'text-muted')}>{draft.length} of {LIMITS[target]} characters</span>
      </div>
    </Section>
  )
}

function Memory() {
  const [data, setData] = useState<Awaited<ReturnType<typeof api.memory>> | null>(null)
  useEffect(() => { api.memory().then(setData, fail) }, [])
  if (!data) return <div className="text-muted">Loading</div>
  return (
    <>
      <MemoryEditor target="user" title="About you" initial={data.user}
        intro="What Jarvis knows about you. It reads this in every chat." />
      <MemoryEditor target="memory" title="Jarvis's notes" initial={data.memory}
        intro="Notes Jarvis keeps for itself." />
    </>
  )
}

// --- usage -----------------------------------------------------------------------

function Usage() {
  const [data, setData] = useState<{ limits: Limits[]; totals: UsageTotal[] } | null>(null)
  useEffect(() => { api.usage(true).then(setData, fail) }, [])
  if (!data) return <div className="text-muted">Loading</div>
  return (
    <>
      <Section title="Subscription limits" intro="How much of each subscription you have used.">
        {data.limits.length ? data.limits.map((item) => (
          <div key={item.provider} className="rounded-lg border border-line px-3.5 py-3">
            <div className="flex flex-wrap items-baseline gap-x-2">
              <span className="font-medium">{item.label ?? item.provider}</span>
              {item.plan && <span className="rounded border border-line px-1.5 text-[11.5px] text-muted">{item.plan}</span>}
              {item.at ? <span className="ml-auto text-[12.5px] text-muted" title={exactTime(item.at)}>as of {relativeTime(item.at)}{relativeTime(item.at) === 'now' ? '' : ' ago'}</span> : null}
            </div>
            <div className="mt-2 space-y-1.5">
              {item.windows.map((window) => {
                const percent = Math.min(Math.round(window.used * 100), 100)
                return (
                  <div key={window.name} className="flex items-center gap-3 text-[13.5px]">
                    <span className="w-20 shrink-0 truncate text-ink-2 sm:w-28">{window.name}</span>
                    <span className="block h-1 min-w-12 flex-1 overflow-hidden rounded-full bg-line" role="img" aria-label={`${percent}% used`}>
                      <span className={clsx('block h-full rounded-full', window.used >= 0.9 ? 'bg-danger' : window.used >= 0.7 ? 'bg-warn' : 'bg-accent')}
                        style={{ width: `${Math.max(percent, 1)}%` }} />
                    </span>
                    <span className="mono w-10 shrink-0 text-right text-[12.5px]">{percent}%</span>
                    <span className="shrink-0 text-right text-[12.5px] text-muted sm:w-32" title={window.resets_at ? exactTime(window.resets_at) : undefined}>
                      {window.resets_at ? `resets ${untilTime(window.resets_at)}` : ''}
                    </span>
                  </div>
                )
              })}
              {!item.windows.length && <div className="text-[13.5px] text-muted">No limits reported.</div>}
            </div>
          </div>
        )) : <div className="text-[13.5px] text-muted">Limits show after your first chat with a subscription.</div>}
      </Section>
      <Section title="Used through Jarvis" intro="From the chats on this computer.">
        {data.totals.length ? (
          <div className="overflow-x-auto rounded-lg border border-line">
            <table className="w-full text-left text-[13px]">
              <thead className="bg-sunken text-muted">
                <tr>
                  <th className="px-3 py-1.5 font-medium">Provider</th><th className="px-3 py-1.5 font-medium">Model</th>
                  <th className="px-3 py-1.5 text-right font-medium">Turns</th><th className="px-3 py-1.5 text-right font-medium">Input</th>
                  <th className="px-3 py-1.5 text-right font-medium">Output</th><th className="px-3 py-1.5 text-right font-medium">Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {data.totals.map((row) => (
                  <tr key={`${row.provider}/${row.model}`}>
                    <td className="px-3 py-1.5">{row.label}</td>
                    <td className="px-3 py-1.5" title={row.model}>{row.model_name || row.model}</td>
                    <td className="mono px-3 py-1.5 text-right text-[12.5px]">{row.turns}</td>
                    <td className="mono px-3 py-1.5 text-right text-[12.5px]" title="Includes cached input">{compactNumber(row.input + row.cache_read + row.cache_write)}</td>
                    <td className="mono px-3 py-1.5 text-right text-[12.5px]">{compactNumber(row.output)}</td>
                    <td className="mono px-3 py-1.5 text-right text-[12.5px]">{row.cost_usd > 0 ? `$${row.cost_usd.toFixed(2)}` : ''}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <div className="text-[13.5px] text-muted">Nothing yet.</div>}
      </Section>
    </>
  )
}

export function SettingsDialog() {
  const tab = useStore((state) => state.settings) ?? 'models'
  const hasComputer = useStore((state) => Boolean(state.app?.sections.computer))
  return (
    <Dialog title="Settings" onClose={() => actions.openSettings(null)} className="w-[56rem]">
      <div className="flex h-[min(42rem,calc(100dvh-5rem))] max-sm:h-full max-sm:flex-col">
        <div role="tablist" aria-label="Settings sections" aria-orientation="vertical"
          className="flex shrink-0 gap-0.5 overflow-x-auto border-line p-2 max-sm:border-b sm:w-44 sm:flex-col sm:border-r">
          {TABS.filter((item) => item.id !== 'computer' || hasComputer).map((item) => (
            <button key={item.id} type="button" role="tab" aria-selected={tab === item.id} onClick={() => actions.openSettings(item.id)}
              className={clsx('whitespace-nowrap rounded-md px-2.5 py-1.5 text-left text-[13.5px]', tab === item.id ? 'bg-accent-soft font-medium' : 'hover:bg-sunken')}>
              {item.label}
            </button>
          ))}
        </div>
        <div role="tabpanel" className="min-h-0 min-w-0 flex-1 overflow-y-auto px-5 py-4">
          {tab === 'models' && <Models />}
          {tab === 'routing' && <Routing />}
          {tab === 'voice' && <Voice />}
          {tab === 'web' && <Web />}
          {tab === 'computer' && <Computer />}
          {tab === 'connectors' && <Connectors />}
          {tab === 'skills' && <Skills />}
          {tab === 'workflows' && <Workflows />}
          {tab === 'knowledge' && <Knowledge />}
          {tab === 'memory' && <Memory />}
          {tab === 'usage' && <Usage />}
        </div>
      </div>
    </Dialog>
  )
}
