import { learnModelName } from './format'
import type { AppState, Block, ChatMarks, ChatSettings, Checked, FolderList, Limits, ListedAI, LocalVoice, MemoryChange, ModelRow, Project, ProviderRow, RewindResult, Section, Session, StoredMessage, UndoResult, UsageReport, Workflow } from './types'

/** One folder of a project in the Files pane. Paths are relative to the root. */
export interface FileTree { root: string; path: string; entries: { name: string; path: string; dir: boolean; size: number | null }[]; more: number }
export interface FileText { path: string; size: number; binary: boolean; text: string; truncated: boolean }

/** The info panel: where the chat works, its context use (estimated parts) and the connectors. */
export interface ChatInfo {
  folder: string; project: string | null; branch: string | null; provider: string | null; model: string | null
  context: { used: number | null; window: number | null; measured: boolean; parts: { messages: number; system: number; tools: number; memory: number } }
  connectors: { name: string; ready: boolean; tools: number; error: string }[]
}

export interface Skill { name: string; description: string; body: string; own: boolean }

export interface Connector {
  name: string
  command: string | null
  args: string[]
  url: string | null
  enabled: boolean
  env: string[]
  headers: string[]
  ready: boolean
  tools: number
  error: string
}

export type VoiceAction = 'download' | 'unload' | 'disable' | 'enable' | 'reinstall'
export interface BuiltinConnector {
  id: string
  label: string
  description: string
  state: 'ready' | 'attention' | 'off'
  message: string
  services: string[]
  command: string
  guide: string
}

export class ApiError extends Error {
  hint?: string
  status: number
  constructor(message: string, status: number, hint?: string) {
    super(message)
    this.status = status
    this.hint = hint
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch {
    throw new ApiError('Jarvis is not reachable. Is the server running?', 0)
  }
  if (!response.ok) {
    let detail = `The server answered ${response.status}.`
    let hint: string | undefined
    try {
      const body = await response.json()
      if (typeof body.detail === 'string') detail = body.detail
      if (typeof body.hint === 'string' && body.hint) hint = body.hint
    } catch { /* the body was not JSON; keep the status line */ }
    throw new ApiError(detail, response.status, hint)
  }
  return response.json() as Promise<T>
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: body === undefined ? undefined : JSON.stringify(body),
})

function upload(file: File): RequestInit {
  const form = new FormData()
  form.append('file', file, file.name)
  return { method: 'POST', body: form }
}

/** Keep the model names an answer carries (see format.ts). */
function named<T>(answer: Promise<T>, learn: (value: T) => void): Promise<T> {
  return answer.then((value) => { learn(value); return value })
}

const learnRoute = (row: { provider?: string | null; model?: string | null; model_name?: string }) =>
  learnModelName(row.provider, row.model, row.model_name)

export const api = {
  state: () => named(request<AppState>('/api/state'), (app) => learnRoute(app.chat)),
  usage: (refresh = false) => request<{ limits: Limits[] }>(`/api/usage${refresh ? '?refresh=1' : ''}`),
  usageReport: (days: number, provider: string | null) =>
    request<UsageReport>(`/api/usage/report?days=${days}${provider ? `&provider=${encodeURIComponent(provider)}` : ''}`),
  catalog: () => request<{ providers: ListedAI[] }>('/api/catalog'),
  checkProvider: (fields: { id?: string; api_key?: string; base_url?: string; label?: string }) => request<Checked>('/api/providers/check', json('POST', fields)),
  tryModel: (id: string, model: string) => request<Checked>(`/api/providers/${encodeURIComponent(id)}/try`, json('POST', { model })),
  setChat: (fields: Partial<ChatSettings>) => named(request<ChatSettings>('/api/chat', json('PUT', fields)), learnRoute),
  setSection: (section: string, fields: Record<string, string | boolean | string[] | Record<string, string> | null>) =>
    request<Record<string, unknown>>(`/api/settings/${section}`, json('PUT', fields)),
  models: (provider: string) =>
    named(request<{ models: ModelRow[]; default: string | null }>(`/api/providers/${encodeURIComponent(provider)}/models`),
      ({ models }) => models.forEach((model) => learnModelName(provider, model.id, model.id === 'default' ? model.current : model.name))),
  setProvider: (id: string, fields: Record<string, string | boolean | null>) =>
    request<ProviderRow>(`/api/providers/${encodeURIComponent(id)}`, json('PUT', fields)),
  deleteProvider: (id: string) => request<{ ok: boolean }>(`/api/providers/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  sessions: (query = '', project: string | null = null) =>
    named(request<{ sessions: Session[] }>(`/api/sessions?q=${encodeURIComponent(query)}${project ? `&project=${encodeURIComponent(project)}` : ''}`),
      ({ sessions }) => sessions.forEach(learnRoute)),
  session: (id: string) => named(request<{ session: Session; messages: StoredMessage[] }>(`/api/sessions/${id}`),
    ({ session }) => learnRoute(session)),
  renameSession: (id: string, title: string) => request<Session>(`/api/sessions/${id}`, json('PATCH', { title })),
  markSession: (id: string, marks: ChatMarks) => request<Session>(`/api/sessions/${id}`, json('PATCH', marks)),
  duplicateSession: (id: string) => request<Session>(`/api/sessions/${id}/duplicate`, { method: 'POST' }),
  sections: () => request<{ sections: Section[] }>('/api/sections'),
  createSection: (name: string) => request<Section>('/api/sections', json('POST', { name })),
  deleteSection: (id: string) => request<{ ok: boolean }>(`/api/sections/${id}`, { method: 'DELETE' }),
  deleteSession: (id: string) => request<{ ok: boolean }>(`/api/sessions/${id}`, { method: 'DELETE' }),
  rewind: (id: string, messageId: number, restoreFiles: boolean) =>
    request<RewindResult>(`/api/sessions/${id}/rewind`, json('POST', { message_id: messageId, restore_files: restoreFiles })),
  undo: (id: string) => request<UndoResult>(`/api/sessions/${id}/undo`, { method: 'POST' }),
  compact: (id: string) => request<{ message: string }>(`/api/sessions/${id}/compact`, { method: 'POST' }),
  createSession: (cwd: string | null = null) => request<Session>('/api/sessions', json('POST', cwd ? { cwd } : {})),

  projects: () => request<{ projects: Project[] }>('/api/projects'),
  openProject: (path: string) => request<Project>('/api/projects', json('POST', { path })),
  removeProject: (path: string) => request<{ ok: boolean }>(`/api/projects?path=${encodeURIComponent(path)}`, { method: 'DELETE' }),
  hideRecentProject: (path: string) => request<{ ok: boolean }>(`/api/projects/recent?path=${encodeURIComponent(path)}`, { method: 'DELETE' }),
  folders: (path: string | null = null) =>
    request<FolderList>(`/api/fs/dirs${path ? `?path=${encodeURIComponent(path)}` : ''}`),
  setGoal: (id: string, goal: string | null) => request<Session>(`/api/sessions/${id}`, json('PATCH', { goal })),

  workflows: () => request<{ workflows: Workflow[] }>('/api/workflows'),
  saveWorkflow: (name: string, fields: { description: string; body: string }) =>
    request<unknown>(`/api/workflows/${encodeURIComponent(name)}`, json('PUT', fields)),
  deleteWorkflow: (name: string) => request<unknown>(`/api/workflows/${encodeURIComponent(name)}`, { method: 'DELETE' }),

  searchSkills: (query: string) =>
    request<{ results: { name: string; description: string; stars: number; url: string }[] }>(`/api/skills/search?q=${encodeURIComponent(query)}`),
  installSkill: (url: string) => request<unknown>('/api/skills/install', json('POST', { url })),

  info: (session: string | null, folder: string | null) =>
    request<ChatInfo>(`/api/info?session=${encodeURIComponent(session ?? '')}&folder=${encodeURIComponent(folder ?? '')}`),
  stopSession: (id: string) => request<{ ok: boolean }>(`/api/sessions/${id}/stop`, { method: 'POST' }),
  fileTree: (root: string, path = '') =>
    request<FileTree>(`/api/fs/tree?root=${encodeURIComponent(root)}&path=${encodeURIComponent(path)}`),
  readFile: (root: string, path: string) =>
    request<FileText>(`/api/fs/read?root=${encodeURIComponent(root)}&path=${encodeURIComponent(path)}`),
  fileKey: (root: string) => request<{ key: string }>(`/api/fs/key?root=${encodeURIComponent(root)}`),
  fork: (id: string) => request<Session>(`/api/sessions/${id}/fork`, { method: 'POST' }),
  seen: (id: string) => request<Session>(`/api/sessions/${id}/seen`, { method: 'POST' }),

  skills: () => request<{ skills: Skill[] }>('/api/skills'),
  saveSkill: (name: string, fields: { description: string; body: string }) =>
    request<{ skills: Skill[] }>(`/api/skills/${encodeURIComponent(name)}`, json('PUT', fields)),
  deleteSkill: (name: string) => request<{ ok: boolean }>(`/api/skills/${encodeURIComponent(name)}`, { method: 'DELETE' }),

  connectorPresets: () => request<{ presets: Record<string, { label: string; url: string; description: string }> }>('/api/connectors/presets'),
  builtinConnectors: () => request<{ connectors: BuiltinConnector[] }>('/api/connectors/builtin'),
  connectors: () => request<{ connectors: Connector[]; tool_names: string[] }>('/api/connectors'),
  saveConnector: (name: string, fields: Record<string, unknown>) =>
    request<{ connectors: Connector[]; tool_names: string[] }>(`/api/connectors/${encodeURIComponent(name)}`, json('PUT', fields)),
  deleteConnector: (name: string) => request<unknown>(`/api/connectors/${encodeURIComponent(name)}`, { method: 'DELETE' }),

  memory: () => request<{ user: string; memory: string; skills: { name: string; description: string }[] }>('/api/memory'),
  setMemory: (fields: { user?: string; memory?: string }) =>
    request<{ user: string; memory: string; skills: { name: string; description: string }[] }>('/api/memory', json('PUT', fields)),

  undoMemoryChange: (id: string) =>
    request<{ change: MemoryChange }>(`/api/memory/changes/${encodeURIComponent(id)}/undo`, { method: 'POST' }),

  knowledge: () =>
    request<{ stats: Record<string, unknown>; sources: { source: string; title: string; kind: string; chunks: number; updated_at: number }[] }>('/api/knowledge'),
  addKnowledge: (file: File) =>
    request<{ source: string; chunks: number; status: string; warning: string | null }>('/api/knowledge', upload(file)),
  removeKnowledge: (source: string) =>
    request<{ ok: boolean }>(`/api/knowledge?source=${encodeURIComponent(source)}`, { method: 'DELETE' }),

  attach: (file: File) => request<Block>('/api/attachments', upload(file)),
  transcribe: (audio: Blob, filename: string) => {
    const form = new FormData()
    form.append('file', audio, filename)
    return request<{ text: string }>('/api/voice/transcribe', { method: 'POST', body: form })
  },
  cleanTranscript: (text: string) => request<{ text: string }>('/api/voice/clean', json('POST', { text })),
  /** The spoken text as a response whose body may still be streaming (a WAV from the built-in voice). */
  speak: async (text: string, signal?: AbortSignal, voice?: string): Promise<Response> => {
    let response: Response
    try {
      response = await fetch('/api/voice/speak', { ...json('POST', voice ? { text, voice } : { text }), signal })
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') throw error
      throw new ApiError('Jarvis is not reachable. Is the server running?', 0)
    }
    if (!response.ok) {
      const body = await response.json().catch(() => ({}))
      throw new ApiError(typeof body.detail === 'string' ? body.detail : 'Text-to-speech failed.', response.status)
    }
    return response
  },
  localVoice: () => request<LocalVoice>('/api/voice/local'),
  localVoiceAction: (action: VoiceAction) => request<LocalVoice>(`/api/voice/local/${action}`, { method: 'POST' }),
  fileUrl: (path: string) => `/api/files?path=${encodeURIComponent(path)}`,
}
