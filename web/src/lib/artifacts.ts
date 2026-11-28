// Artifacts: the documents the artifact tool saves for a chat (see jarvis/runtime/artifacts.py), and which
// one the Artifacts pane shows.

import { useSyncExternalStore } from 'react'
import { ApiError } from './api'
import { actions } from './store'
import { partialJson } from './format'
import type { ToolItem } from './types'

export type ArtifactKind = 'html' | 'svg' | 'markdown' | 'mermaid' | 'csv' | 'code'
export interface ArtifactVersion { version: number; file: string; created_at: number; size: number }
export interface Artifact { id: string; title: string; kind: ArtifactKind; language: string; versions: ArtifactVersion[] }

export const KIND_LABELS: Record<ArtifactKind, string> = {
  html: 'Page', svg: 'Picture', markdown: 'Document', mermaid: 'Diagram', csv: 'Table', code: 'Code',
}

/** The id the server gives a name: lowercase, with hyphens. */
export const artifactId = (name: string) => name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60)

export const artifactUrl = (sessionId: string, id: string, version: number) =>
  `/api/sessions/${sessionId}/artifacts/${encodeURIComponent(id)}/${version}`

export async function listArtifacts(sessionId: string): Promise<Artifact[]> {
  const response = await fetch(`/api/sessions/${sessionId}/artifacts`)
  if (!response.ok) throw new ApiError('The artifacts could not be read.', response.status)
  return ((await response.json()) as { artifacts: Artifact[] }).artifacts
}

interface Selection { sessionId: string; id: string; version: number | null; revision: number }
let selection: Selection | null = null
const listeners = new Set<() => void>()
const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener) } }
export const useArtifactSelection = () => useSyncExternalStore(subscribe, () => selection)

/** Show an artifact in the Artifacts pane. No version means the newest. */
export function openArtifact(sessionId: string, id: string, version: number | null = null): void {
  selection = { sessionId, id, version, revision: (selection?.revision ?? 0) + 1 }
  for (const listener of listeners) listener()
  actions.showTool('artifacts')
}

/** What an artifact tool call made: its id, version, title and kind, from the result or else the call. */
export function artifactOf(tool: ToolItem): { id: string; version: number; title: string; kind: ArtifactKind } {
  const input = tool.input ?? partialJson(tool.inputText) ?? {}
  const text = (key: string) => (typeof input[key] === 'string' ? (input[key] as string).trim() : '')
  const saved = (tool.meta as { artifact?: { id: string; version: number; title: string; kind: ArtifactKind } }).artifact
  return {
    id: saved?.id ?? artifactId(text('name')),
    // A provider that runs its own tools passes the output only: "Saved artifact x (version 2)."
    version: saved?.version ?? Number(/\(version (\d+)\)/.exec(tool.output)?.[1] ?? 0),
    title: saved?.title || text('title') || text('name') || 'Artifact',
    kind: (saved?.kind ?? text('kind')) as ArtifactKind,
  }
}

if (typeof window !== 'undefined') {
  window.addEventListener('jarvis:artifact', (event) => {
    const { sessionId, tool } = (event as CustomEvent<{ sessionId: string; tool: ToolItem }>).detail
    const made = artifactOf(tool)
    if (made.id) openArtifact(sessionId, made.id, made.version || null)
  })
}
