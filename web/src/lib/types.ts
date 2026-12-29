// Shapes shared with the Python server (jarvis/server/app.py, jarvis/runtime/agent.py).

export type Block =
  | { type: 'text'; text: string }
  | { type: 'thinking'; text: string }
  | { type: 'image'; media_type: string; data: string; name?: string }
  | { type: 'document'; name: string; text: string; kind?: string }
  | { type: 'tool_use'; id: string; name: string; input: Record<string, unknown>; origin?: Origin; invalid?: string }
  | { type: 'tool_result'; tool_use_id: string; output: string; is_error: boolean; origin?: Origin; meta?: ToolMeta; images?: ToolImage[] }
  | { type: 'opaque' }

export type Origin = 'client' | 'provider'

/** A picture a tool returned: a screenshot, a page from the browser, an image file it read. Base64 data. */
export interface ToolImage { media_type: string; data: string }

export interface ToolMeta {
  diff?: string
  image_path?: string
  exit_code?: number | null
  duration_ms?: number
  path?: string
  url?: string
  via?: string
  runs?: RunItem[] // delegate: one entry per sub-agent run
  session_id?: string // start_session: the session it started
  title?: string
}

/** A sub-agent run inside a delegate call, with the tool calls it made. */
export interface RunItem { run: number; label: string; status: 'running' | 'ok' | 'error'; report: string; steps: RunStep[] }
export interface RunStep { id: string; name: string; summary: string; status: 'running' | 'ok' | 'error'; output: string }

/** The state of a session another chat started. waiting: it needs the user (an approval or a question). */
export type RunState = 'running' | 'waiting' | 'done' | 'error' | 'stopped'

export interface TurnError { kind: string; message: string; hint?: string; status?: number | null }
/** How a turn is paid for (llm/pricing.py): a local runtime, a subscription, an API with a known price, or not known. */
export type Billing = 'free' | 'subscription' | 'metered' | 'unknown'
export interface Usage { input: number; output: number; cache_read: number; cache_write: number; cost_usd: number | null; billing?: Billing | null }
export interface Context { used?: number; window?: number | null }

export interface StoredMessage {
  id: number
  role: 'user' | 'assistant'
  content: Block[]
  meta: {
    provider?: string; model?: string; model_name?: string; usage?: Usage; stop?: string; error?: TurnError; origin?: MessageOrigin; checkpoint?: boolean
    memory?: MemoryChange[]; reports?: ReportRef[]
  }
  created_at: number
}

export interface Session {
  id: string
  title: string
  cwd: string | null
  provider: string | null
  model: string | null
  model_name?: string
  created_at: number
  updated_at: number
  context: Context | null
  compacted: boolean
  busy: boolean
  goal?: string | null
  todos?: Todo[]
  side_of?: string | null // on a side chat: the chat it was copied from
  side?: string | null // on a chat: its one side chat
  parent?: string | null // on a session another chat started: that chat
  children?: string[] // on a chat: the sessions it started
  run?: RunState | null // on a session another chat started: what it is doing
  activity?: string | null // while such a session runs: its latest tool call, "Reading app.py"
  totals?: Usage | null // tokens and cost of the whole chat so far; null before the first answer
  pinned?: boolean
  unread?: boolean // the user marked it as unread
  archived?: boolean
  section_id?: string | null // the user's own section of the chat list
  pull_requests?: string[] // links found in the chat's messages and tool output
  waiting?: boolean // its turn waits for the user: an approval or a question
  finished_at?: number // when its latest turn ended; 0 before the first one
  ended?: 'end' | 'error' | 'cancelled' | null // how that turn ended
  seen_at?: number // when the user last opened it; a turn that ended after this is news
}

/** A section the user made in the chat list. */
export interface Section { id: string; name: string }

export type ChatMarks = Partial<Pick<Session, 'pinned' | 'unread' | 'archived' | 'section_id'>>

/** A folder opened as a project. New chats in it work in that folder. */
export interface Project {
  path: string
  name: string
  chats: number
  last_used: number | null
  exists: boolean
  git_branch: string | null
  instructions: string | null
  recent: boolean // false when the user hid it from the recent list on the home screen
}

export interface FolderList { path: string; parent: string | null; home: string; dirs: { name: string; path: string }[] }

export interface Todo { content: string; status: 'pending' | 'in_progress' | 'done' }
export interface Workflow { name: string; description: string; body: string }

export interface ProviderRow {
  id: string
  label: string
  kind: 'local' | 'subscription' | 'api' | 'agent' // agent: another agent app, connected over ACP
  lean?: boolean // Claude and ChatGPT subscriptions: a small fixed tool set
  custom: boolean
  saved: boolean // it has an entry in the settings
  needs_key: boolean
  key_env: string | null
  key_source: string | null
  base_url: string | null
  model: string | null
  ready: boolean
  detail: string
  hint: string
}

export interface ModelRow { id: string; label: string; name: string; current: string; context_window: number | null; max_output: number | null; efforts: string[]; default: boolean }

export interface ChatSettings {
  provider: string | null
  model: string | null
  model_name?: string
  effort: string | null
  permission_mode: string
  persona: string
  fallbacks: string[]
  fast: string | null
  vision: string | null
}

/** What the server can do now. The engines say what does the work: the built-in voice, a speech server, or nothing. */
export interface Capabilities {
  stt: boolean
  tts: boolean
  image: boolean
  stt_engine?: 'local' | 'server' | null
  tts_engine?: 'local' | 'server' | null
  speech_type?: string | null // the audio /api/voice/speak sends: audio/wav or audio/mpeg
  voices?: string[] // the built-in voices, when the built-in voice speaks
  voice?: string | null
}

/** The built-in voice, as /api/voice/local reports it. */
export interface LocalVoice {
  state: 'off' | 'no_extra' | 'downloading' | 'failed' | 'not_installed' | 'loaded' | 'installed'
  disk_bytes: number
  download_bytes: number // what is still missing
  download: { item: string | null; done: number; total: number }
  error: string
}

export interface AppState {
  version: string
  cwd: string
  chat: ChatSettings
  providers: ProviderRow[]
  personas: string[]
  modes: string[]
  efforts: string[]
  capabilities: Capabilities
  sections: {
    voice: {
      stt?: string | null; tts?: string | null; voice?: string | null; wake_word?: string | null
      replace?: Record<string, string>; vocabulary?: string[]; remove_fillers?: boolean
    }
    media: { image?: string | null }
    knowledge: { embeddings?: string | null }
    web: { searxng_url?: string | null; tavily_api_key?: boolean; firecrawl_url?: string | null; firecrawl_api_key?: boolean }
    computer?: { enabled?: boolean } // only when the server offers computer use
  }
}

// --- what the transcript renders ---------------------------------------------

export type ToolStatus = 'writing' | 'waiting' | 'running' | 'ok' | 'error'

export interface ToolItem {
  kind: 'tool'
  id: string
  name: string
  origin: Origin
  input: Record<string, unknown> | null
  inputText: string
  output: string
  status: ToolStatus
  meta: ToolMeta
  images: ToolImage[]
  runs?: RunItem[]
  approval?: { risk: string; always: string; decision?: string }
}

export type Item =
  | { kind: 'text'; id: string; text: string }
  | { kind: 'thinking'; id: string; text: string; done: boolean }
  | ToolItem
  | { kind: 'notice'; id: string; level: string; text: string }
  | { kind: 'memory'; id: string; change: MemoryChange }
  | QuestionItem

/** One change to the memory files. source: chat (the memory tool), review (the memory review) or user. */
export interface MemoryChange {
  id: string
  target: 'user' | 'memory'
  action: 'add' | 'update' | 'remove'
  old: string | null
  new: string | null
  source: 'chat' | 'review' | 'user'
  undone?: boolean
}

export interface QuestionItem {
  kind: 'question'
  id: string
  question: string
  options: string[]
  multiple: boolean
  answer: string | null
  done: boolean
}

/** A message waiting above the composer: sent to steer the running turn, or queued for when it ends. */
export interface QueueItem { id: number; content: Block[]; steering: boolean }

/** Who wrote a user message: the user, or Jarvis itself when a goal is not met yet. */
export type MessageOrigin = 'user' | 'goal' | 'session'

/** A report from a session the chat started, as a stored message keeps it. */
export interface ReportRef { child_id: string; title: string; status: RunState }

export interface UserEntry { role: 'user'; key: string; content: Block[]; origin?: MessageOrigin; messageId?: number; reports?: ReportRef[] }

export interface AssistantEntry {
  role: 'assistant'
  key: string
  items: Item[]
  status: 'running' | 'end' | 'cancelled' | 'error'
  error?: TurnError | null
  provider?: string | null
  model?: string | null
  modelName?: string // the model that answered, by name
  usage?: Usage
  messageId?: number // the stored assistant message, once the turn is saved
  checkpoint?: boolean // the server can undo this turn's file changes
  startedAt?: number // epoch seconds, for the elapsed time while the turn runs
}

export type Entry = UserEntry | AssistantEntry

export interface LimitWindow { name: string; used: number; resets_at: number | null }
export interface Limits { provider: string; label?: string; plan?: string | null; at?: number; windows: LimitWindow[] }
/** An AI that can be added (jarvis/llm/providers.json). */
export interface ListedAI {
  id: string; name: string; about?: string; group: 'own' | 'maker' | 'host' | 'router' | 'local' | 'more'
  url?: string; key_page?: string; logo?: string; colour?: string
}

/** The answer of POST /api/providers/check and /try: a refusal is an answer, not an error. */
export type Checked = { ok: true; seconds: number; models: ModelRow[] } | { ok: false; kind: string; error: string; hint: string }

/** partly: some of the tokens have no known price, so the cost is at least this much. */
export interface Amount { tokens: number; cost: number | null; partly: boolean; answers: number }
export interface UsageAI extends Amount { id: string; label: string; how: 'local' | 'plan' | 'agent' | 'key'; slot: number }
export interface UsageBar extends Amount { day: string; parts: Record<string, Amount> }
export interface UsageRow extends Amount { id: string; title: string; provider: string }
export type TokenKind = 'input' | 'cache_read' | 'cache_write' | 'output'
export interface UsageReport {
  days: number; ais: UsageAI[]; total: Amount; bars: UsageBar[]; kinds: Record<TokenKind, { tokens: number; cost: number }>
  models: UsageRow[]; chats: UsageRow[]; paid: number | null; covered: number | null; agents: number | null
  estimated: boolean; prices_at: number | null
}

/** The answer of POST /api/sessions/{id}/rewind: the message handed back to edit. */
export interface RewindResult { text: string; content: Block[]; removed: number; files: UndoResult | null; message: string }

/** The answer of POST /api/sessions/{id}/undo. */
export interface UndoResult { restored: string[]; deleted: string[]; skipped: { path: string; reason: string }[]; message: string }

export interface ServerEvent {
  type: string
  session_id?: string
  [key: string]: unknown
}
