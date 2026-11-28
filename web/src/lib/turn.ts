// Turns stream events into what the transcript shows. Stored messages go through
// the same shapes, so a finished turn looks the same live and after a reload.

import type { AssistantEntry, Block, Entry, Item, MemoryChange, RunItem, RunStep, ServerEvent, StoredMessage, ToolImage, ToolItem, ToolMeta, TurnError, Usage } from './types'

/** The tool behind question cards. Its own tool card is not shown. */
export const ASK_USER = 'ask_user'

let counter = 0
const nextId = (prefix: string) => `${prefix}${++counter}`

export function emptyTurn(key: string): AssistantEntry {
  return { role: 'assistant', key, items: [], status: 'running', startedAt: Date.now() / 1000 }
}

function upsertTool(items: Item[], id: string, patch: Partial<ToolItem>): Item[] {
  const index = items.findIndex((item) => item.kind === 'tool' && item.id === id)
  if (index === -1) {
    const tool: ToolItem = {
      kind: 'tool', id, name: '', origin: 'client', input: null, inputText: '', output: '', status: 'writing', meta: {}, images: [], ...patch,
    }
    return [...closeThinking(items), tool]
  }
  const next = items.slice()
  next[index] = { ...(next[index] as ToolItem), ...patch }
  return next
}

function closeThinking(items: Item[]): Item[] {
  const last = items[items.length - 1]
  if (last && last.kind === 'thinking' && !last.done) {
    return [...items.slice(0, -1), { ...last, done: true }]
  }
  return items
}

function tool(items: Item[], id: string): ToolItem | undefined {
  return items.find((item): item is ToolItem => item.kind === 'tool' && item.id === id)
}

/** Change one sub-agent run of a delegate call. A run that is not known yet starts empty. */
function patchRun(items: Item[], event: ServerEvent, change: (run: RunItem) => RunItem): Item[] {
  const current = tool(items, event.id as string)
  if (!current) return items
  const number = event.run as number
  const runs = current.runs ?? []
  const found = runs.find((run) => run.run === number) ?? { run: number, label: '', status: 'running' as const, report: '', steps: [] }
  const next = change(found)
  const list = runs.some((run) => run.run === number) ? runs.map((run) => (run.run === number ? next : run)) : [...runs, next]
  return upsertTool(items, current.id, { runs: list.sort((a, b) => a.run - b.run) })
}

/** Runs that never ended did not finish; do not leave them spinning. */
function settleRuns(runs: RunItem[] | undefined): RunItem[] | undefined {
  return runs?.map((run) => (run.status === 'running' ? { ...run, status: 'error' as const } : run))
}

function patchStep(run: RunItem, id: string, patch: Partial<RunStep>): RunItem {
  return { ...run, steps: run.steps.map((step) => (step.id === id ? { ...step, ...patch } : step)) }
}

/** Apply one turn event. Returns the same object when the event changes nothing. */
export function applyEvent(turn: AssistantEntry, event: ServerEvent): AssistantEntry {
  const items = turn.items
  const last = items[items.length - 1]
  switch (event.type) {
    case 'turn.start':
      // A replay starts here, so everything before it is dropped.
      return { ...emptyTurn(turn.key), provider: event.provider as string, model: event.model as string,
        modelName: event.model_name as string | undefined,
        startedAt: typeof event.started_at === 'number' ? event.started_at : turn.startedAt }
    case 'turn.route':
      return { ...turn, provider: event.provider as string, model: event.model as string, modelName: event.model_name as string | undefined }
    case 'turn.model': // the model the provider says is answering; the route stays as picked
      return { ...turn, modelName: event.model_name as string }
    case 'text.delta': {
      const text = event.text as string
      if (last && last.kind === 'text') {
        return { ...turn, items: [...items.slice(0, -1), { ...last, text: last.text + text }] }
      }
      return { ...turn, items: [...closeThinking(items), { kind: 'text', id: nextId('t'), text }] }
    }
    case 'thinking.delta': {
      const text = event.text as string
      if (last && last.kind === 'thinking' && !last.done) {
        return { ...turn, items: [...items.slice(0, -1), { ...last, text: last.text + text }] }
      }
      return { ...turn, items: [...items, { kind: 'thinking', id: nextId('k'), text, done: false }] }
    }
    case 'tool.start':
      return { ...turn, items: upsertTool(items, event.id as string, { name: event.name as string, origin: (event.origin as ToolItem['origin']) ?? 'client' }) }
    case 'tool.input.delta': {
      const current = tool(items, event.id as string)
      return { ...turn, items: upsertTool(items, event.id as string, { inputText: (current?.inputText ?? '') + (event.delta as string) }) }
    }
    case 'tool.call': {
      const current = tool(items, event.id as string)
      const settled = current && (current.status === 'ok' || current.status === 'error' || current.status === 'waiting')
      return {
        ...turn,
        items: upsertTool(items, event.id as string, {
          name: event.name as string,
          origin: (event.origin as ToolItem['origin']) ?? 'client',
          input: (event.input as Record<string, unknown>) ?? {},
          ...(settled ? {} : { status: 'running' as const }),
        }),
      }
    }
    case 'approval.request':
      return {
        ...turn,
        items: upsertTool(items, event.id as string, {
          name: event.name as string,
          input: (event.input as Record<string, unknown>) ?? {},
          status: 'waiting',
          approval: { risk: event.risk as string, always: event.always as string },
        }),
      }
    case 'approval.resolved': {
      const current = tool(items, event.id as string)
      if (!current) return turn
      return {
        ...turn,
        items: upsertTool(items, current.id, {
          status: current.status === 'waiting' ? 'running' : current.status,
          approval: current.approval ? { ...current.approval, decision: event.decision as string } : undefined,
        }),
      }
    }
    case 'tool.output.delta': {
      const current = tool(items, event.id as string)
      return { ...turn, items: upsertTool(items, event.id as string, { output: (current?.output ?? '') + (event.text as string) }) }
    }
    case 'tool.result':
      return {
        ...turn,
        items: upsertTool(items, event.id as string, {
          output: (event.output as string) ?? '',
          status: event.is_error ? 'error' : 'ok',
          meta: (event.meta as ToolMeta) ?? {},
          images: (event.images as ToolImage[] | undefined) ?? [],
          ...((event.meta as ToolMeta | undefined)?.runs ? { runs: (event.meta as ToolMeta).runs } : {}),
        }),
      }
    case 'run.start':
      return { ...turn, items: patchRun(items, event, (run) => ({ ...run, label: event.label as string, status: 'running' })) }
    case 'run.step':
      return {
        ...turn,
        items: patchRun(items, event, (run) => ({
          ...run, steps: [...run.steps, { id: event.step as string, name: event.name as string, summary: (event.summary as string) ?? '', status: 'running', output: '' }],
        })),
      }
    case 'run.step.result':
      return {
        ...turn,
        items: patchRun(items, event, (run) => patchStep(run, event.step as string, { output: (event.output as string) ?? '', status: event.is_error ? 'error' : 'ok' })),
      }
    case 'run.end':
      return { ...turn, items: patchRun(items, event, (run) => ({ ...run, status: event.status === 'error' ? 'error' : 'ok', report: (event.report as string) ?? '' })) }
    case 'question.request':
      if (items.some((item) => item.kind === 'question' && item.id === event.id)) return turn
      return {
        ...turn,
        items: [...closeThinking(items), {
          kind: 'question', id: event.id as string, question: event.question as string,
          options: (event.options as string[]) ?? [], multiple: Boolean(event.multiple), answer: null, done: false,
        }],
      }
    case 'question.resolved':
      return {
        ...turn,
        items: items.map((item) => (item.kind === 'question' && item.id === event.id ? { ...item, answer: (event.answer as string) || '', done: true } : item)),
      }
    case 'notice':
      return { ...turn, items: [...closeThinking(items), { kind: 'notice', id: nextId('n'), level: event.level as string, text: event.text as string }] }
    case 'memory': {
      const change = event.change as MemoryChange
      if (items.some((item) => item.kind === 'memory' && item.id === change.id)) return turn
      return { ...turn, items: [...closeThinking(items), { kind: 'memory', id: change.id, change }] }
    }
    case 'usage':
      return { ...turn, usage: event.usage as Usage }
    case 'turn.end': {
      const reason = event.reason as AssistantEntry['status']
      // A tool that never got a result did not run; do not leave it spinning.
      const settled = closeThinking(items).map((item) =>
        item.kind === 'tool' && item.status !== 'ok' && item.status !== 'error' ? { ...item, status: 'error' as const, runs: settleRuns(item.runs) }
          : item.kind === 'question' && !item.done ? { ...item, done: true } : item)
      return {
        ...turn, items: settled, status: reason, error: (event.error as TurnError | null) ?? null, usage: (event.usage as Usage) ?? turn.usage,
        messageId: (event.message_id as number | undefined) ?? turn.messageId,
        checkpoint: typeof event.checkpoint === 'boolean' ? event.checkpoint : turn.checkpoint,
      }
    }
    default:
      return turn
  }
}

function assistantFromBlocks(message: StoredMessage): AssistantEntry {
  let items: Item[] = []
  for (const block of message.content) {
    if (block.type === 'text' && block.text) {
      items.push({ kind: 'text', id: nextId('t'), text: block.text })
    } else if (block.type === 'thinking' && block.text) {
      items.push({ kind: 'thinking', id: nextId('k'), text: block.text, done: true })
    } else if (block.type === 'tool_use' && block.name === ASK_USER) {
      const input = block.input ?? {}
      items.push({
        kind: 'question', id: block.id, question: String(input.question ?? ''), options: Array.isArray(input.options) ? input.options.map(String) : [],
        multiple: Boolean(input.multiple), answer: null, done: true,
      })
    } else if (block.type === 'tool_result' && items.some((item) => item.kind === 'question' && item.id === block.tool_use_id)) {
      const answer = (block.output ?? '').replace(/^The user answered: /, '')
      items = items.map((item) => (item.kind === 'question' && item.id === block.tool_use_id
        ? { ...item, answer: block.output?.startsWith('The user answered: ') ? answer : '' } : item))
    } else if (block.type === 'tool_use') {
      items = upsertTool(items, block.id, { name: block.name, origin: block.origin ?? 'client', input: block.input ?? {}, status: 'error' })
    } else if (block.type === 'tool_result') {
      items = upsertTool(items, block.tool_use_id, {
        output: block.output ?? '', status: block.is_error ? 'error' : 'ok', meta: block.meta ?? {}, images: block.images ?? [],
        ...(block.meta?.runs ? { runs: block.meta.runs } : {}),
      })
    }
  }
  for (const change of message.meta?.memory ?? []) items.push({ kind: 'memory', id: change.id, change })
  const stop = message.meta?.stop
  return {
    role: 'assistant',
    key: `m${message.id}`,
    messageId: message.id,
    checkpoint: message.meta?.checkpoint,
    items,
    status: stop === 'cancelled' ? 'cancelled' : stop === 'error' ? 'error' : 'end', // "steered" parts end like any other
    error: message.meta?.error ?? null,
    provider: message.meta?.provider,
    model: message.meta?.model,
    modelName: message.meta?.model_name,
    usage: message.meta?.usage,
  }
}

export function entriesFromMessages(messages: StoredMessage[]): Entry[] {
  return messages.map((message) =>
    message.role === 'user' ? { role: 'user', key: `m${message.id}`, content: message.content, origin: message.meta?.origin, messageId: message.id, reports: message.meta?.reports }
      : assistantFromBlocks(message))
}

/** The answer text of a turn, for copy and read-aloud. */
export function turnText(entry: AssistantEntry): string {
  return entry.items.filter((item) => item.kind === 'text').map((item) => (item as { text: string }).text).join('\n\n').trim()
}

export function userText(content: Block[]): string {
  return content.filter((block) => block.type === 'text').map((block) => (block as { text: string }).text).join('\n\n')
}

/** True when the server can undo this turn's file changes. Changes a provider made itself are never undoable. */
export function changedFiles(entry: AssistantEntry): boolean {
  return entry.checkpoint === true
}
