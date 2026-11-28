// Which chats have news the user has not opened yet. Kept in this browser only.
// A chat counts as seen up to the time it was last open; anything older than the first run counts as seen,
// so a new browser does not mark every old chat.

import { useSyncExternalStore } from 'react'

const SEEN_KEY = 'jarvis.seen'
const SINCE_KEY = 'jarvis.seenSince'
const KEEP = 500

function load(): { seen: Record<string, number>; since: number } {
  const now = Date.now() / 1000
  try {
    const seen = JSON.parse(localStorage.getItem(SEEN_KEY) ?? '{}') as Record<string, number>
    let since = Number(localStorage.getItem(SINCE_KEY))
    if (!since) {
      since = now
      localStorage.setItem(SINCE_KEY, String(since))
    }
    return { seen: seen && typeof seen === 'object' ? seen : {}, since }
  } catch {
    return { seen: {}, since: now }
  }
}

const loaded = load()
let seen = loaded.seen
const since = loaded.since
let version = 0
const listeners = new Set<() => void>()

/** Re-render when the seen record changes. */
export function useSeen(): number {
  return useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener) }, () => version)
}

export function isUnseen(id: string, updatedAt: number): boolean {
  return updatedAt > Math.max(since, seen[id] ?? 0)
}

export function markSeen(id: string, updatedAt: number): void {
  if ((seen[id] ?? 0) >= updatedAt) return
  seen = { ...seen, [id]: updatedAt }
  const ids = Object.keys(seen)
  if (ids.length > KEEP) {
    for (const old of ids.sort((a, b) => seen[a] - seen[b]).slice(0, ids.length - KEEP)) delete seen[old]
  }
  try { localStorage.setItem(SEEN_KEY, JSON.stringify(seen)) } catch { /* storage is blocked */ }
  version += 1
  for (const listener of listeners) listener()
}

