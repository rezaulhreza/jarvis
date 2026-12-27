// The list of AIs that can be added. It never changes while the app runs, so it is read once.

import { useEffect, useState } from 'react'
import { api } from './api'
import type { ListedAI, ProviderRow } from './types'

const NONE: ListedAI[] = []
let list: ListedAI[] | null = null
let reading: Promise<ListedAI[]> | null = null

export function useListedAIs(): ListedAI[] {
  const [found, setFound] = useState(list)
  useEffect(() => {
    if (list) return
    let live = true
    reading ??= api.catalog().then(({ providers }) => (list = providers))
    reading.then((value) => { if (live) setFound(value) }, () => { reading = null })
    return () => { live = false }
  }, [])
  return found ?? NONE
}

const place = (url: string | null | undefined) => (url ?? '').replace(/\/+$/, '')

/** The listed AI behind a provider: by its id, or by its address for a server the user named. */
export function listedAs(list: ListedAI[], id: string, row?: ProviderRow): ListedAI | undefined {
  return list.find((item) => item.id === id) ?? (row?.base_url ? list.find((item) => item.url && place(item.url) === place(row.base_url)) : undefined)
}

function luminance(hex: string): number {
  const [r, g, b] = [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255).map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}

/** The colour, when a small shape in it can be seen on the ground. */
export function readable(colour: string | undefined, ground: string): string | undefined {
  if (!colour) return undefined
  const [low, high] = [luminance(colour), luminance(ground)].sort((a, b) => a - b)
  return (high + 0.05) / (low + 0.05) >= 3 ? colour : undefined
}
