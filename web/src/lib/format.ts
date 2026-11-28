import type { RunState, Session, ToolItem } from './types'

/** Read what can be read from JSON that is still being streamed. */
export function partialJson(text: string): Record<string, unknown> | null {
  if (!text.trim()) return null
  try {
    const value = JSON.parse(text)
    return value && typeof value === 'object' && !Array.isArray(value) ? value : null
  } catch { /* still streaming: pull out the string fields that are complete so far */ }
  const found: Record<string, unknown> = {}
  const pattern = /"([^"\\]+)"\s*:\s*"((?:[^"\\]|\\.)*)("?)/g
  let match: RegExpExecArray | null
  while ((match = pattern.exec(text))) {
    try {
      found[match[1]] = JSON.parse(`"${match[2].replace(/\\$/, '')}"`)
    } catch {
      found[match[1]] = match[2]
    }
  }
  return Object.keys(found).length ? found : null
}

const SUMMARY_KEYS = ['command', 'path', 'file_path', 'pattern', 'query', 'url', 'name', 'prompt', 'description', 'text']

/** One line that says what a tool call is doing. */
export function toolSummary(tool: ToolItem): string {
  const input = tool.input ?? partialJson(tool.inputText)
  if (!input) return ''
  for (const key of SUMMARY_KEYS) {
    const value = input[key]
    if (typeof value === 'string' && value.trim()) return oneLine(value)
  }
  if (Array.isArray(input.changes)) {
    return input.changes.map((change) => (change as { path?: string })?.path ?? '').filter(Boolean).join(', ')
  }
  const first = Object.values(input).find((value) => typeof value === 'string' && value.trim())
  return typeof first === 'string' ? oneLine(first) : ''
}

export function oneLine(text: string, limit = 160): string {
  const flat = text.replace(/\s+/g, ' ').trim()
  return flat.length > limit ? `${flat.slice(0, limit - 1)}…` : flat
}

const TOOL_LABELS: Record<string, string> = {
  read_file: 'Read', Read: 'Read', write_file: 'Write', Write: 'Write', edit_file: 'Edit', Edit: 'Edit',
  list_dir: 'List', glob: 'Find files', Glob: 'Find files', grep: 'Search', Grep: 'Search',
  bash: 'Run', Bash: 'Run', shell: 'Run', run_code: 'Run script', apply_patch: 'Change files',
  web_search: 'Web search', WebSearch: 'Web search', web_fetch: 'Fetch page', WebFetch: 'Fetch page',
  memory: 'Memory', search_history: 'Search past chats', search_knowledge: 'Search documents',
  delegate: 'Helpers', Agent: 'Helpers', Task: 'Helpers', skill: 'Load skill', skill_manage: 'Save skill', generate_image: 'Create image', image_generation: 'Create image',
}

const SHELLS = new Set(['bash', 'Bash', 'shell'])

/** Computer use: each action in words. */
const COMPUTER_ACTIONS: Record<string, string> = {
  screenshot: 'Look at the screen', click: 'Click', double_click: 'Double-click', right_click: 'Right-click', move: 'Move the pointer',
  drag: 'Drag', type: 'Type', key: 'Press', scroll: 'Scroll', wait: 'Wait',
}

/**
 * What a tool card says: a label, a summary, and an optional second line.
 * `plain` is true when the summary is words for a person rather than a command or a path.
 */
export function toolTitle(tool: ToolItem): { label: string; summary: string; detail: string; plain: boolean } {
  const input = tool.input ?? partialJson(tool.inputText) ?? {}
  const text = (key: string) => (typeof input[key] === 'string' ? (input[key] as string).trim() : '')
  if (SHELLS.has(tool.name) && text('description')) {
    return { label: toolLabel(tool.name), summary: text('description'), detail: oneLine(text('command')), plain: true }
  }
  if ((tool.name === 'Agent' || tool.name === 'Task') && text('description')) {
    return { label: toolLabel(tool.name), summary: text('description'), detail: '', plain: true }
  }
  if (tool.name === 'job') {
    return { label: 'Background command', summary: input.stop ? 'Stopped it' : 'Read its new output', detail: '', plain: true }
  }
  if (tool.name === 'computer') {
    const action = text('action')
    const what = text('label') || (action === 'key' ? text('keys') : '')
    return { label: COMPUTER_ACTIONS[action] ?? 'Use the computer', summary: what, detail: '', plain: true }
  }
  return { label: toolLabel(tool.name), summary: toolSummary(tool), detail: '', plain: false }
}

export function toolLabel(name: string): string {
  return TOOL_LABELS[name] ?? (name || 'Tool')
}

export function duration(ms?: number): string {
  if (ms === undefined || ms === null) return ''
  if (ms < 1000) return `${ms} ms`
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`
  return `${Math.floor(ms / 60_000)} min ${Math.round((ms % 60_000) / 1000)} s`
}

export function compactNumber(value: number): string {
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(value >= 10_000_000 ? 0 : 1).replace(/\.0$/, '')}M`
  if (value >= 1000) return `${(value / 1000).toFixed(value >= 10_000 ? 0 : 1).replace(/\.0$/, '')}k`
  return String(value)
}

/** When something in the future happens, in words: "in 2 h 10 min". */
export function untilTime(seconds: number): string {
  const delta = seconds - Date.now() / 1000
  if (delta <= 0) return 'now'
  if (delta < 3600) return `in ${Math.max(Math.round(delta / 60), 1)} min`
  if (delta < 86_400) return `in ${Math.floor(delta / 3600)} h ${Math.round((delta % 3600) / 60)} min`
  return `in ${Math.floor(delta / 86_400)} d ${Math.round((delta % 86_400) / 3600)} h`
}

export const exactTime = (seconds: number): string =>
  new Date(seconds * 1000).toLocaleString(undefined, { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })

export function relativeTime(seconds: number): string {
  const delta = Date.now() / 1000 - seconds
  if (delta < 60) return 'now'
  if (delta < 3600) return `${Math.floor(delta / 60)} min`
  if (delta < 86_400) return `${Math.floor(delta / 3600)} h`
  if (delta < 7 * 86_400) return `${Math.floor(delta / 86_400)} d`
  return new Date(seconds * 1000).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })
}

const MODES: Record<string, { label: string; detail: string }> = {
  auto: {
    label: 'Ask when needed',
    detail: 'Jarvis works in this folder and asks before anything else.',
  },
  bypass: {
    label: 'Never ask',
    detail: 'Jarvis does everything without asking. Use it only where a mistake costs little.',
  },
}

/** Words for a permission mode. The list of modes comes from the server; an unknown one shows by its name. */
export function modeInfo(mode: string): { label: string; detail: string; risky: boolean } {
  const known = MODES[mode]
  return { label: known?.label ?? mode, detail: known?.detail ?? '', risky: mode === 'bypass' }
}

export const KIND_LABELS: Record<string, string> = { local: 'Local AI', subscription: 'Subscriptions', api: 'APIs', agent: 'Other agents' }

/** A path with the home folder written as ~. */
export function shortPath(path: string): string {
  return path.replace(/^\/(Users|home)\/[^/]+/, '~')
}

// The server makes the model names (llm/names.py). Each answer that carries one is kept here,
// so a place that holds only the provider and the model id can show the name too.
const modelNames = new Map<string, string>()

export function learnModelName(provider: string | null | undefined, model: string | null | undefined, name: string | null | undefined): void {
  if (provider && model && name) modelNames.set(`${provider}/${model}`, name)
}

/** The name to show for a route. An agent's own choice with no known name shows the agent's name. */
export function modelName(providers: { id: string; label: string; kind: string }[] | undefined, provider: string | null | undefined, model: string | null | undefined): string | null {
  const known = modelNames.get(`${provider}/${model}`)
  if (known) return known
  const row = providers?.find((item) => item.id === provider)
  if (row?.kind === 'agent' && (!model || model === 'default')) return row.label
  return model ?? null
}

/** "1 part", "3 parts". */
export function count(number: number, word: string): string {
  return `${number} ${word}${number === 1 ? '' : 's'}`
}

/** "owner/repo #12" for a pull request link. */
export function pullRequestName(url: string): string {
  const [owner, repo, , number] = url.split('/').slice(3)
  return `${owner}/${repo} #${number}`
}
const RUN_LABEL: Record<RunState, string> = { running: 'Running', waiting: 'Needs you', done: 'Done', error: 'Failed', stopped: 'Stopped' }

/** The words for the state of a session another chat started. */
export const runLabel = (run: RunState): string => RUN_LABEL[run]

/**
 * The dot of a side session (in its sidebar row and on its card) or of a chat. Not used for side chats. Grey while it runs, amber while it needs the
 * user, red for an error, blue when the user marked it unread, green for a finished turn the user has not opened.
 * No dot once the user has seen it.
 */
export type ChatDotKind = 'running' | 'waiting' | 'error' | 'unread' | 'done'

export function chatDot(session: Session | undefined, busy: boolean): ChatDotKind | null {
  if (session?.run === 'waiting' || (busy && session?.waiting)) return 'waiting'
  if (busy || session?.run === 'running') return 'running'
  if (!session) return null
  const news = (session.finished_at ?? 0) > (session.seen_at ?? 0)
  if (news && (session.ended === 'error' || session.run === 'error')) return 'error'
  if (session.unread) return 'unread'
  return news ? 'done' : null
}
