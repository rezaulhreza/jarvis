import { memo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import rehypeHighlight from 'rehype-highlight'
import remarkGfm from 'remark-gfm'
import { Check, Copy } from 'lucide-react'

interface HastNode { type: string; value?: string; children?: HastNode[]; properties?: { className?: string[] | string } }

function textOf(node: HastNode | undefined): string {
  if (!node) return ''
  if (node.type === 'text') return node.value ?? ''
  return (node.children ?? []).map(textOf).join('')
}

export function CopyButton({ text, label = 'Copy', className = 'icon-btn' }: { text: string | (() => string); label?: string; className?: string }) {
  const [copied, setCopied] = useState(false)
  async function copy() {
    try {
      await navigator.clipboard.writeText(typeof text === 'function' ? text() : text)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1400)
    } catch { /* clipboard access was refused; nothing to show */ }
  }
  return (
    <button type="button" className={className} onClick={copy} aria-label={copied ? 'Copied' : label} title={copied ? 'Copied' : label}>
      {copied ? <Check size={15} /> : <Copy size={15} />}
    </button>
  )
}

function CodeBlock({ node, children }: { node?: HastNode; children?: React.ReactNode }) {
  const code = node?.children?.find((child) => child.type === 'element')
  const classes = code?.properties?.className
  const list = Array.isArray(classes) ? classes : typeof classes === 'string' ? classes.split(' ') : []
  const language = list.find((name) => name.startsWith('language-'))?.slice(9) ?? ''
  return (
    <div className="codeblock my-3">
      <div className="flex h-8 items-center justify-between border-b border-line pl-3 pr-1 text-[12px] text-muted">
        <span className="mono">{language || 'text'}</span>
        <CopyButton text={() => textOf(code).replace(/\n$/, '')} label="Copy code" className="icon-btn !h-6 !w-6" />
      </div>
      <pre>{children}</pre>
    </div>
  )
}

const components = {
  pre: CodeBlock,
  a: ({ children, href }: { children?: React.ReactNode; href?: string }) => (
    <a href={href} target="_blank" rel="noreferrer noopener">{children}</a>
  ),
}

/** Markdown for model output. Memoised: a finished block is parsed once, not on every stream frame. */
export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <div className="prose">
      <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[[rehypeHighlight, { detect: false }]]} components={components as never}>
        {text}
      </ReactMarkdown>
    </div>
  )
})
