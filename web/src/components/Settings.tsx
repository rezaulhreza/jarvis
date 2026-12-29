import { useEffect, useRef, useState } from 'react'
import { Copy, Loader2, Trash2, Upload } from 'lucide-react'
import clsx from 'clsx'
import { api, ApiError } from '../lib/api'
import { BUILT_IN_COMMANDS } from '../lib/commands'
import type { BuiltinConnector, Connector, Skill } from '../lib/api'
import { count } from '../lib/format'
import { actions, fail, toast, useStore } from '../lib/store'
import type { SettingsTab } from '../lib/store'
import type { Workflow } from '../lib/types'
import { Dialog } from './Dialog'
import { Providers } from './Providers'
import { Field, SavedInput, Section } from './SettingsParts'
import { UsagePage } from './UsagePage'
import { WakeSetting } from './WakeWord'
import { LocalVoiceSettings } from './LocalVoice'
import { VoiceWords } from './VoiceWords'
import { sampleVoice } from '../lib/voice'

const TABS: { id: SettingsTab; label: string }[] = [
  { id: 'models', label: 'AIs' },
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

/** An API key of a web service. The server never sends a saved key back, only that there is one. */
function WebKey({ label, field, saved, help }: { label: string; field: string; saved?: boolean; help: string }) {
  const [key, setKey] = useState('')
  async function save(value: string | null) {
    try {
      await api.setSection('web', { [field]: value })
      await actions.refresh()
      setKey('')
      toast(value ? 'Key saved.' : 'Key removed.')
    } catch (error) { fail(error) }
  }
  return (
    <Field label={label} help={saved ? 'A key is saved.' : help}>
      <span className="flex gap-2">
        <input className="field mono !text-[13px]" type="password" autoComplete="off" value={key} placeholder={saved ? 'Paste a new key' : 'Paste the API key'}
          onChange={(event) => setKey(event.target.value)}
          onKeyDown={(event) => { if (event.key === 'Enter' && key.trim()) { event.preventDefault(); void save(key.trim()) } }} />
        <button type="button" className="btn shrink-0" disabled={!key.trim()} onClick={() => void save(key.trim())}>Save</button>
        {saved && <button type="button" className="btn shrink-0" onClick={() => void save(null)}>Clear</button>}
      </span>
    </Field>
  )
}

function Web() {
  const web = useStore((state) => state.app?.sections.web)
  if (!web) return null
  const save = (field: string) => async (value: string) => { await api.setSection('web', { [field]: value || null }); await actions.refresh() }
  return (
    <Section title="Web tools" intro="Web search works without setup. Add a service of your own for better or more private searches.">
      <Field label="SearXNG address" help="Your own search service. Its settings must allow the JSON format.">
        <SavedInput value={web.searxng_url ?? ''} placeholder="http://localhost:8888" onSave={save('searxng_url')} />
      </Field>
      <WebKey label="Tavily API key" field="tavily_api_key" saved={web.tavily_api_key} help="Searches with Tavily when no SearXNG address is set." />
      <Field label="Firecrawl address" help="Reads web pages. Leave it empty to use the Firecrawl cloud with a key.">
        <SavedInput value={web.firecrawl_url ?? ''} placeholder="http://localhost:3002" onSave={save('firecrawl_url')} />
      </Field>
      <WebKey label="Firecrawl API key" field="firecrawl_api_key" saved={web.firecrawl_api_key} help="Only needed for the Firecrawl cloud." />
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
          {tab === 'models' && <Providers />}
          {tab === 'routing' && <Routing />}
          {tab === 'voice' && <Voice />}
          {tab === 'web' && <Web />}
          {tab === 'computer' && <Computer />}
          {tab === 'connectors' && <Connectors />}
          {tab === 'skills' && <Skills />}
          {tab === 'workflows' && <Workflows />}
          {tab === 'knowledge' && <Knowledge />}
          {tab === 'memory' && <Memory />}
          {tab === 'usage' && <UsagePage />}
        </div>
      </div>
    </Dialog>
  )
}
