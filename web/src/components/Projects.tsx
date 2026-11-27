// Projects: a folder that new chats work in. The header switches between them, the home screen
// lists the recent ones, and a folder browser picks one when there is no system dialog.

import { useEffect, useRef, useState } from 'react'
import { ChevronDown, ChevronRight, Folder, FolderOpen, GitBranch, Home, Loader2, X } from 'lucide-react'
import clsx from 'clsx'
import { api, ApiError } from '../lib/api'
import { count, shortPath } from '../lib/format'
import { actions, useStore } from '../lib/store'
import type { FolderList, Project } from '../lib/types'
import { Dialog } from './Dialog'
import { Menu } from './Menu'

const OPEN = '\u0000open'
const CLOSE = '\u0000close'

/** The open project in the chat header, with a menu to switch to another one or close it. */
export function ProjectSwitch({ cwd, chatCwd }: { cwd: string | null; chatCwd: string | null }) {
  const project = useStore((state) => state.project)
  const projects = useStore((state) => state.projects)
  const [open, setOpen] = useState(false)
  const current = projects.find((item) => item.path === project)
  // A chat from another folder (opened from all chats) shows its own folder, not the project.
  const name = project && (!chatCwd || chatCwd === project) ? current?.name ?? project.split(/[\\/]/).pop() ?? project : null
  const options = [
    ...projects.filter((item) => item.exists).slice(0, 6).map((item) => ({ value: item.path, label: item.name, detail: shortPath(item.path) })),
    { value: OPEN, label: 'Open a folder' },
    ...(project ? [{ value: CLOSE, label: 'Close project' }] : []),
  ]
  function pick(value: string) {
    if (value === OPEN) void actions.chooseFolder()
    else if (value === CLOSE) actions.closeProject()
    else if (value !== project) void actions.openProject(value)
  }
  return (
    <Menu open={open} onOpen={setOpen} options={options} value={project ?? ''} onPick={pick} below align="right"
      label={name ? `Project ${name}. Switch project` : 'Open a project'}>
      {name ? <FolderOpen size={14} className="shrink-0 text-muted" aria-hidden /> : <Folder size={14} className="shrink-0 text-muted" aria-hidden />}
      <span className={clsx('max-w-[11rem] truncate text-[12.5px]', !name && 'mono text-muted')}>{name ?? (cwd ? shortPath(cwd) : 'No project')}</span>
      <ChevronDown size={13} className="shrink-0 text-muted" aria-hidden />
    </Menu>
  )
}

/** One project in the recent list on the home screen. */
function ProjectRow({ project }: { project: Project }) {
  return (
    <li className="group flex items-center gap-2">
      <button type="button" disabled={!project.exists} onClick={() => void actions.openProject(project.path)}
        className="flex min-w-0 flex-1 items-baseline gap-3 rounded-md px-2 py-2 text-left hover:bg-sunken disabled:cursor-default disabled:hover:bg-transparent">
        <span className="min-w-0 flex-1">
          <span className={clsx('block truncate font-medium', !project.exists && 'text-muted')}>{project.name}</span>
          <span className="mono block truncate text-[12px] text-muted">{shortPath(project.path)}</span>
        </span>
        <span className="flex shrink-0 items-center gap-3 text-[12.5px] text-muted">
          {!project.exists ? <span className="text-warn">Folder not found</span> : (
            <>
              {project.git_branch && <span className="mono flex items-center gap-1"><GitBranch size={12} aria-hidden />{project.git_branch}</span>}
              {project.chats > 0 && <span>{count(project.chats, 'chat')}</span>}
            </>
          )}
        </span>
      </button>
      <button type="button" className={clsx('icon-btn shrink-0', project.exists && 'opacity-0 focus-visible:opacity-100 group-hover:opacity-100')}
        aria-label={`Remove ${project.name} from the list`} title="Remove from the list" onClick={() => void actions.removeProject(project.path)}>
        <X size={14} />
      </button>
    </li>
  )
}

/** Recent projects on the home screen. */
export function RecentProjects() {
  const projects = useStore((state) => state.projects)
  const project = useStore((state) => state.project)
  const others = projects.filter((item) => item.path !== project).slice(0, 5)
  if (!others.length) return null
  return (
    <section className="mt-8">
      <h2 className="px-2 text-[13px] font-medium text-muted">Recent projects</h2>
      <ul className="mt-1">{others.map((item) => <ProjectRow key={item.path} project={item} />)}</ul>
    </section>
  )
}

/** Pick a folder in a web browser, where there is no system dialog. Only folder names are shown. */
export function FolderPicker() {
  const project = useStore((state) => state.project)
  const [list, setList] = useState<FolderList | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const trail = useRef<HTMLElement>(null)

  async function go(path: string | null) {
    setLoading(true)
    try {
      setList(await api.folders(path))
      setError(null)
    } catch (failure) {
      setError(failure instanceof ApiError ? failure.message : 'That folder cannot be opened.')
    } finally {
      setLoading(false)
    }
  }
  useEffect(() => { void go(project) }, [project])
  // A long path scrolls sideways: keep the current folder in view.
  useEffect(() => { if (trail.current) trail.current.scrollLeft = trail.current.scrollWidth }, [list])

  const parts = list ? crumbs(list.path) : []
  return (
    <Dialog title="Open a folder" onClose={() => actions.closeFolderPicker()} className="w-[34rem]">
      <div className="flex h-[min(30rem,calc(100dvh-5rem))] flex-col max-sm:h-full">
        <nav ref={trail} aria-label="Folder path" className="flex shrink-0 items-center gap-1 overflow-x-auto border-b border-line px-3 py-2 text-[13px]">
          <button type="button" className="icon-btn !h-7 !w-7 shrink-0" aria-label="Home folder" title="Home folder" onClick={() => void go(list?.home ?? null)}>
            <Home size={14} />
          </button>
          {parts.map((part, index) => (
            <span key={part.path} className="flex shrink-0 items-center gap-1">
              {index > 0 && <ChevronRight size={12} className="text-muted" aria-hidden />}
              <button type="button" onClick={() => void go(part.path)} aria-current={index === parts.length - 1 ? 'location' : undefined}
                className={clsx('rounded px-1 py-0.5 hover:bg-sunken', index === parts.length - 1 ? 'font-medium' : 'text-ink-2')}>
                {part.name}
              </button>
            </span>
          ))}
          {loading && <Loader2 size={13} className="spin ml-1 shrink-0 text-muted" aria-label="Loading" />}
        </nav>
        <div className="min-h-0 flex-1 overflow-y-auto p-1.5">
          {error && <div role="alert" className="m-1.5 text-[13.5px] text-danger">{error}</div>}
          {list && !list.dirs.length && !error && <div className="m-1.5 text-[13.5px] text-muted">No folders in here.</div>}
          <ul>
            {list?.dirs.map((dir) => (
              <li key={dir.path}>
                <button type="button" onClick={() => void go(dir.path)}
                  className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[14px] hover:bg-sunken focus-visible:bg-sunken">
                  <Folder size={15} className="shrink-0 text-muted" aria-hidden />
                  <span className="min-w-0 flex-1 truncate">{dir.name}</span>
                  <ChevronRight size={14} className="shrink-0 text-muted" aria-hidden />
                </button>
              </li>
            ))}
          </ul>
        </div>
        <div className="flex shrink-0 items-center gap-2 border-t border-line px-3 py-2.5">
          <span className="mono min-w-0 flex-1 truncate text-[12.5px] text-muted" title={list?.path}>{list ? shortPath(list.path) : ''}</span>
          <button type="button" className="btn" onClick={() => actions.closeFolderPicker()}>Cancel</button>
          <button type="button" className="btn btn-primary" disabled={!list} onClick={() => list && void actions.openProject(list.path)}>Open this folder</button>
        </div>
      </div>
    </Dialog>
  )
}

/** The folders on the way to a path, each one a step back up. */
function crumbs(path: string): { name: string; path: string }[] {
  if (/^[A-Za-z]:\\/.test(path)) { // Windows: the drive is the first step
    const segments = path.split('\\').filter(Boolean)
    return segments.map((name, index) => ({ name, path: index === 0 ? `${name}\\` : segments.slice(0, index + 1).join('\\') }))
  }
  const segments = path.split('/').filter(Boolean)
  return [{ name: '/', path: '/' }, ...segments.map((name, index) => ({ name, path: `/${segments.slice(0, index + 1).join('/')}` }))]
}
