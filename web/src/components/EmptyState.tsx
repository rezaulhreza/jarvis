import { ArrowRight, Cpu, FolderOpen, GitBranch, KeyRound, ShieldOff, UserRound } from 'lucide-react'
import { modeInfo, modelName, shortPath } from '../lib/format'
import { actions, usePane, usePaneId, useStore } from '../lib/store'
import type { ProviderRow } from '../lib/types'
import { RecentProjects } from './Projects'

function Way({ icon, title, rows, fallback }: { icon: React.ReactNode; title: string; rows: ProviderRow[]; fallback: string }) {
  const first = rows.find((row) => row.hint) ?? rows[0]
  return (
    <li className="flex gap-3 py-3">
      <span className="mt-0.5 text-muted" aria-hidden>{icon}</span>
      <div className="min-w-0">
        <div className="font-medium">{title}</div>
        <div className="text-[14px] text-ink-2 [overflow-wrap:anywhere]">{first?.hint || fallback}</div>
        <div className="mt-0.5 text-[13px] text-muted">{rows.map((row) => row.label).join(', ')}</div>
      </div>
    </li>
  )
}

/** The first screen of a new chat: what Jarvis will use, or how to get a model ready. */
export function EmptyState() {
  const app = useStore((state) => state.app)
  const loadError = useStore((state) => state.loadError)
  const pane = usePaneId()
  const route = usePane((current) => current.route)
  const mode = useStore((state) => state.mode)
  const projectPath = useStore((state) => state.project)
  const project = useStore((state) => state.projects.find((item) => item.path === state.project))

  if (!app) {
    return (
      <div className="flex min-h-0 flex-1 items-center justify-center px-6 text-center text-muted">
        {loadError ? (
          <div>
            <div className="font-medium text-ink">Jarvis is not reachable</div>
            <div className="mt-1 text-[14px]">{loadError}</div>
            <button type="button" className="btn mt-3" onClick={() => void actions.refresh()}>Try again</button>
          </div>
        ) : 'Loading'}
      </div>
    )
  }

  const permissions = modeInfo(mode)
  const ready = app.providers.filter((row) => row.ready)
  const provider = app.providers.find((row) => row.id === route.provider) ?? (route.provider ? undefined : ready[0])

  if (!ready.length) {
    const kind = (name: string) => app.providers.filter((row) => row.kind === name)
    return (
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-[36rem] px-6 pb-8 pt-[12vh]">
          <h1 className="text-[22px] font-semibold tracking-[-0.01em]">Get a model ready</h1>
          <p className="mt-1 text-ink-2">Pick one way to give Jarvis a model.</p>
          <ul className="mt-4 divide-y divide-line border-y border-line">
            <Way icon={<Cpu size={18} />} title="Run a model on this computer" rows={kind('local')} fallback="Start Ollama or LM Studio and load a model." />
            <Way icon={<UserRound size={18} />} title="Use a subscription you already pay for" rows={kind('subscription')} fallback="Run jarvis login claude in a terminal." />
            <Way icon={<KeyRound size={18} />} title="Use an API key" rows={kind('api').slice(0, 5)} fallback="Add the key in settings, or set it in your environment." />
          </ul>
          <div className="mt-4 flex gap-2">
            <button type="button" className="btn btn-primary" onClick={() => actions.openSettings('models')}>Open settings</button>
            <button type="button" className="btn" onClick={() => void actions.refresh()}>Check again</button>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto w-full max-w-[36rem] px-6 pb-8 pt-[10vh]">
        <h1 className="text-[22px] font-semibold tracking-[-0.01em]">{projectPath ? project?.name ?? shortPath(projectPath) : 'New chat'}</h1>
        {projectPath && (
          <p className="mt-0.5 flex flex-wrap items-center gap-x-3 text-[12.5px] text-muted">
            <span className="mono [overflow-wrap:anywhere]">{shortPath(projectPath)}</span>
            {project?.git_branch && <span className="mono flex items-center gap-1"><GitBranch size={12} aria-hidden />{project.git_branch}</span>}
            {project && !project.exists && <span className="text-warn">Folder not found</span>}
          </p>
        )}
        <div className="mt-5 flex flex-wrap gap-2">
          <button type="button" className="btn btn-primary"
            onClick={() => document.querySelector<HTMLTextAreaElement>(`[data-pane="${pane}"] textarea`)?.focus()}>New chat</button>
          <button type="button" className="btn" onClick={() => void actions.chooseFolder()}>
            <FolderOpen size={14} aria-hidden /> Open project
          </button>
        </div>
        <dl className="mt-6 divide-y divide-line border-y border-line text-[14px]">
          <div className="flex items-baseline gap-4 py-2.5">
            <dt className="w-24 shrink-0 text-muted">Model</dt>
            <dd className="min-w-0 flex-1">
              <span className="mono text-[13px] [overflow-wrap:anywhere]">{modelName(app.providers, provider?.id ?? route.provider, route.model) ?? 'Chosen when you send'}</span>
              {provider && provider.kind !== 'agent' && <span className="text-muted"> on {provider.label}</span>}
            </dd>
            <button type="button" className="btn btn-ghost btn-sm shrink-0" onClick={() => actions.openModelPicker(pane)}>
              Change <ArrowRight size={13} aria-hidden />
            </button>
          </div>
          {!projectPath && (
            <div className="flex items-baseline gap-4 py-2.5">
              <dt className="w-24 shrink-0 text-muted">Folder</dt>
              <dd className="mono min-w-0 flex-1 text-[13px] [overflow-wrap:anywhere]">{shortPath(app.cwd)}</dd>
            </div>
          )}
          <div className="flex items-baseline gap-4 py-2.5">
            <dt className="w-24 shrink-0 text-muted">Permissions</dt>
            <dd className="min-w-0 flex-1">
              {permissions.risky && <ShieldOff size={14} className="mr-1.5 inline -translate-y-px text-warn" aria-hidden />}
              <span className={permissions.risky ? 'font-medium text-warn' : undefined}>{permissions.label}.</span>{' '}
              <span className="text-muted">{permissions.detail}</span>
            </dd>
          </div>
        </dl>
        <p className="mt-4 text-[13.5px] text-muted">
          <span className="kbd">Enter</span> sends, <span className="kbd">Shift</span> <span className="kbd">Enter</span> adds a line
          and <span className="kbd">/</span> shows commands.
        </p>
        <RecentProjects />
      </div>
    </div>
  )
}
