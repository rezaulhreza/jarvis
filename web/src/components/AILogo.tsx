import { readable } from '../lib/ais'
import type { ListedAI } from '../lib/types'

/** The logo of an AI in a small square, or its first letter. It always sits beside the written name. */
export function AILogo({ ai, name, size = 32 }: { ai?: ListedAI; name: string; size?: number }) {
  const inner = Math.round(size * 0.56)
  return (
    <span aria-hidden className="flex shrink-0 items-center justify-center rounded-lg border border-line bg-bg" style={{ width: size, height: size }}>
      {ai?.logo ? (
        <span className="ai-logo" style={{
          width: inner, height: inner, '--logo': `url(/ai-icons/${ai.logo}.svg)`,
          '--logo-light': readable(ai.colour, '#f6f7f8'), '--logo-dark': readable(ai.colour, '#131519'),
        } as React.CSSProperties} />
      ) : <span className="font-semibold text-ink-2" style={{ fontSize: inner * 0.8 }}>{name.slice(0, 1).toUpperCase()}</span>}
    </span>
  )
}
