import '@fontsource/manrope/600.css'
import '@fontsource/manrope/700.css'
import '@fontsource/manrope/800.css'
import '@fontsource/source-sans-3/400.css'
import '@fontsource/source-sans-3/600.css'
import * as Tabs from '@radix-ui/react-tabs'
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import type { ColumnDef } from '@tanstack/react-table'
import {
    flexRender,
    getCoreRowModel,
    getPaginationRowModel,
    getSortedRowModel,
    useReactTable,
} from '@tanstack/react-table'
import {
    ArrowDownToLine,
    ArrowLeft,
    ArrowRight,
    Check,
    FileImage,
    FileText,
    LoaderCircle,
    Mail,
    Play,
    RefreshCw,
    ScanLine,
    Settings2,
    SlidersHorizontal,
    X,
} from 'lucide-react'
import type { ReactNode } from 'react'
import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import { BrowserRouter, NavLink, Route, Routes } from 'react-router-dom'
import type {
    AgentConfig,
    AgentName,
    OllamaDependencyStatus,
    OllamaPullProgress,
    ResultView,
    Workflow,
} from './api'
import { AgentFailure, api, loadResult, message, providerLabel } from './api'
import './App.css'
import isotype from './assets/brand/isotipo_color_fondo-claro.svg'
import isotypeOnNavy from './assets/brand/isotipo_color_fondo-oscuro.svg'

type RunState = {
    prompt: string
    uploaded: string[]
    error?: string
    previousError?: string
    result?: ResultView
    resultRevision?: number
}
type Workspace = {
    busy: string
    busySince: number
    activeWorkflow?: Workflow
    selectedAgent: Workflow
    selectAgent: (workflow: Workflow) => void
    startupState: 'checking' | 'needs-model' | 'declined' | 'installing' | 'error' | 'ready'
    dependencyStatus?: OllamaDependencyStatus
    startupError: string
    pullProgress?: OllamaPullProgress
    installDialogOpen: boolean
    ready: boolean
    states: Record<Workflow, RunState>
    resetRunWorkspaces: () => void
    update: (workflow: Workflow, patch: Partial<RunState>) => void
    operation: (label: string, work: () => Promise<void>, owner?: symbol) => Promise<boolean>
    reserve: () => symbol | undefined
    release: (owner: symbol) => void
    activity: (label: string, workflow?: Workflow) => void
    present: (workflow: Workflow, result: ResultView) => boolean
    initialize: () => Promise<void>
    installModel: () => Promise<void>
    cancelInstall: () => void
    openInstallDialog: () => void
    closeInstallDialog: () => void
    consume: (workflow: Workflow) => void
}
// How many uploaded file names to list before collapsing the rest into a
// "... and N more" summary, so a large upload doesn't produce a huge list.
const MAX_LISTED_UPLOADS = 5
const Context = createContext<Workspace | null>(null)
function useWorkspace() {
    const value = useContext(Context)
    if (!value) throw new Error('Missing workspace provider')
    return value
}
const queryClient = new QueryClient({
    defaultOptions: {
        queries: { retry: false, refetchOnWindowFocus: false, staleTime: 30000 },
        mutations: { retry: false },
    },
})

function WorkspaceProvider({ children }: { children: ReactNode }) {
    const [busy, setBusy] = useState('')
    const lock = useRef<symbol | null>(null)
    const presented = useRef<Partial<Record<Workflow, ResultView>>>({})
    const [busySince, setBusySince] = useState(0)
    const [activeWorkflow, setActiveWorkflow] = useState<Workflow>()
    const [selectedAgent, selectAgent] = useState<Workflow>('extractor')
    const startup = useRef<Promise<void> | null>(null)
    const pullController = useRef<AbortController | null>(null)
    const [ready, setReady] = useState(false)
    const [startupState, setStartupState] = useState<Workspace['startupState']>('checking')
    const [dependencyStatus, setDependencyStatus] = useState<OllamaDependencyStatus>()
    const [startupError, setStartupError] = useState('')
    const [pullProgress, setPullProgress] = useState<OllamaPullProgress>()
    const [installDialogOpen, setInstallDialogOpen] = useState(false)
    const [states, setStates] = useState<Record<Workflow, RunState>>({
        pipeline: { prompt: '', uploaded: [] },
        extractor: { prompt: '', uploaded: [] },
        analyser: { prompt: '', uploaded: [] },
    })
    const update = (workflow: Workflow, patch: Partial<RunState>) =>
        setStates((current) => ({
            ...current,
            [workflow]: {
                ...current[workflow],
                ...patch,
                ...(patch.result ? { resultRevision: (current[workflow].resultRevision || 0) + 1 } : {}),
            },
        }))
    // Clear the prompts, uploaded files and results of all three run workflows
    // back to a clean slate. Wired to the brand logo so, in the desktop app
    // (where there is no browser refresh), the user can start fresh. The
    // configuration page keeps its own state and is intentionally untouched.
    const resetRunWorkspaces = () => {
        presented.current = {}
        setStates({
            pipeline: { prompt: '', uploaded: [] },
            extractor: { prompt: '', uploaded: [] },
            analyser: { prompt: '', uploaded: [] },
        })
    }
    const consume = (workflow: Workflow) =>
        setStates((current) => {
            const next = { ...current }
            const workflows: Workflow[] =
                workflow === 'analyser' ? ['analyser'] : ['pipeline', 'extractor']
            workflows.forEach((item) => {
                next[item] = { ...next[item], uploaded: [] }
            })
            return next
        })
    const release = useCallback((owner: symbol) => {
        if (lock.current !== owner) return
        lock.current = null
        setBusy('')
        setActiveWorkflow(undefined)
    }, [])
    const reserve = useCallback(() => {
        if (lock.current) return undefined
        const owner = Symbol('resolution')
        lock.current = owner
        setBusy('Choosing image resolution')
        return owner
    }, [])
    const activity = (label: string, workflow?: Workflow) => {
        setBusy(label)
        setActiveWorkflow(workflow)
    }
    const present = useCallback((workflow: Workflow, result: ResultView) => {
        if (presented.current[workflow] === result) return false
        presented.current[workflow] = result
        return true
    }, [])
    const operation = async (label: string, work: () => Promise<void>, owner?: symbol) => {
        if (lock.current && lock.current !== owner) return false
        const token = owner || Symbol('operation')
        lock.current = token
        setBusy(label)
        setBusySince(Date.now())
        try {
            await work()
        } finally {
            release(token)
        }
        return true
    }
    const initialize = async () => {
        setReady(false)
        setStartupState('checking')
        setStartupError('')
        try {
            const status = await api.ollamaDependencyStatus()
            setDependencyStatus(status)
            if (!status.ollama_reachable) {
                throw new Error(status.error || 'Cannot reach Ollama. Check that it is running.')
            }
            if (!status.model_installed) {
                setStartupState('needs-model')
                setInstallDialogOpen(true)
                return
            }
            if (!status.ready) throw new Error('Ollama dependencies are not ready.')
            await api.initialize()
            setReady(true)
            setStartupState('ready')
        } catch (error) {
            setReady(false)
            setStartupState('error')
            setStartupError(message(error))
        }
    }
    const installModel = async () => {
        const controller = new AbortController()
        pullController.current = controller
        setInstallDialogOpen(false)
        setStartupState('installing')
        setStartupError('')
        setPullProgress(undefined)
        try {
            await api.pullOllamaModel(setPullProgress, controller.signal)
            const status = await api.ollamaDependencyStatus()
            setDependencyStatus(status)
            if (!status.ready) {
                throw new Error(status.error || `${status.required_model} is not installed yet.`)
            }
            await api.initialize()
            setReady(true)
            setStartupState('ready')
        } catch (error) {
            setReady(false)
            if (controller.signal.aborted) {
                setStartupState('needs-model')
                setStartupError('Model download canceled.')
            } else {
                setStartupState('error')
                setStartupError(message(error))
            }
        } finally {
            if (pullController.current === controller) pullController.current = null
        }
    }
    const cancelInstall = () => pullController.current?.abort()
    const closeInstallDialog = () => {
        setInstallDialogOpen(false)
        setStartupState('declined')
    }
    useEffect(() => {
        startup.current ??= initialize()
        void startup.current
    }, [])
    return (
        <Context.Provider
            value={{
                busy,
                busySince,
                activeWorkflow,
                selectedAgent,
                selectAgent,
                startupState,
                dependencyStatus,
                startupError,
                pullProgress,
                installDialogOpen,
                ready,
                states,
                resetRunWorkspaces,
                update,
                operation,
                reserve,
                release,
                activity,
                present,
                initialize,
                installModel,
                cancelInstall,
                openInstallDialog: () => setInstallDialogOpen(true),
                closeInstallDialog,
                consume,
            }}
        >
            {children}
        </Context.Provider>
    )
}
function Notice({
    children,
    tone = 'error',
}: {
    children: ReactNode
    tone?: 'error' | 'warning' | 'success'
}) {
    return (
        <div className={`notice ${tone}`} role={tone === 'error' ? 'alert' : 'status'}>
            {children}
        </div>
    )
}
// The WebView that Tauri embeds (WKWebView on macOS) ignores the HTML
// `download` attribute, so the browser `<a download>` trick is a silent no-op
// in the desktop app. Detect Tauri and route through the native save dialog +
// fs plugin instead; the plain browser build keeps the anchor path.
const isTauri = () =>
    typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window

async function saveCsvViaTauri(csv: string): Promise<boolean> {
    // Dynamic import so the browser bundle never has to resolve the Tauri
    // modules (they are absent outside the desktop shell).
    const { save } = await import('@tauri-apps/plugin-dialog')
    const { writeTextFile } = await import('@tauri-apps/plugin-fs')
    const path = await save({
        defaultPath: 'results.csv',
        filters: [{ name: 'CSV', extensions: ['csv'] }],
    })
    if (!path) return false // user cancelled the dialog
    await writeTextFile(path, csv)
    return true
}

// Tauri's WKWebView does not wire up the browser `window.confirm`, so it returns
// without ever showing a dialog (the OK/Cancel prompt silently resolves to
// cancel). Route through the dialog plugin's native `ask` in the desktop app and
// keep `window.confirm` in the browser. Returns true when the user confirms.
async function confirmDialog(messageText: string): Promise<boolean> {
    if (!isTauri()) return window.confirm(messageText)
    const { ask } = await import('@tauri-apps/plugin-dialog')
    return ask(messageText, { kind: 'warning' })
}

// The browser `window.open` / `<a target="_blank">` do nothing in Tauri's
// WKWebView, so open external links through the opener plugin in the desktop app
// (it hands the URL to the OS default browser) and fall back to window.open in a
// real browser.
const OLLAMA_DOWNLOAD_URL = 'https://ollama.com/download'

async function openExternal(url: string): Promise<void> {
    if (!isTauri()) {
        window.open(url, '_blank', 'noopener,noreferrer')
        return
    }
    const { openUrl } = await import('@tauri-apps/plugin-opener')
    await openUrl(url)
}

function saveCsvViaBrowser(csv: string): void {
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = 'results.csv'
    anchor.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function Download({ csv }: { csv: string }) {
    const [error, setError] = useState<string | null>(null)
    return (
        <>
            <button
                className="button secondary"
                onClick={async () => {
                    setError(null)
                    try {
                        if (isTauri()) await saveCsvViaTauri(csv)
                        else saveCsvViaBrowser(csv)
                    } catch (err) {
                        setError(`Could not save CSV: ${message(err)}`)
                    }
                }}
            >
                <ArrowDownToLine size={16} />
                Download CSV
            </button>
            {error && <Notice tone="error">{error}</Notice>}
        </>
    )
}
function Plot({ blob }: { blob: Blob }) {
    const image = useRef<HTMLImageElement>(null)
    useEffect(() => {
        const url = URL.createObjectURL(blob)
        if (image.current) image.current.src = url
        return () => URL.revokeObjectURL(url)
    }, [blob])
    return <img ref={image} className="result-plot" alt="Generated analysis plot" />
}
function Results({
    result,
    preview,
    sideBySide,
}: {
    result: ResultView
    preview: boolean
    sideBySide: boolean
}) {
    const [filter, setFilter] = useState('')
    const columns: ColumnDef<string[]>[] = (result?.columns || []).map((title, index) => ({
        id: String(index),
        header: title,
        accessorFn: (row) => row[index] || '',
    }))
    const rows = result?.rows || []
    const filtered = rows.filter((row) =>
        row.some((cell) => cell.toLowerCase().includes(filter.toLowerCase())),
    )
    const table = useReactTable({
        autoResetPageIndex: false,
        data: preview ? filtered.slice(0, 5) : filtered,
        columns,
        getCoreRowModel: getCoreRowModel(),
        getSortedRowModel: getSortedRowModel(),
        getPaginationRowModel: getPaginationRowModel(),
        initialState: { pagination: { pageSize: 20 } },
    })
    return (
        <section className="results">
            <div className="section-heading">
                <h2>Results</h2>
                {result.csv !== undefined && <Download csv={result.csv} />}
            </div>
            {result.errors.map((error) => (
                <Notice key={error}>{error}</Notice>
            ))}
            <div
                className={`result-content ${sideBySide && result.csv !== undefined && result.plot ? 'split-results' : ''}`}
            >
                {result.csv !== undefined && (
                    <div className="result-data">
                        <div className="table-tools">
                            <span>
                                {rows.length} rows{preview ? ' · Preview' : ''}
                            </span>
                            <input
                                aria-label="Filter result rows"
                                placeholder="Filter rows"
                                value={filter}
                                onChange={(event) => {
                                    setFilter(event.target.value)
                                    table.setPageIndex(0)
                                }}
                            />
                        </div>
                        <div className="table-scroll">
                            <table>
                                <thead>
                                    {table.getHeaderGroups().map((group) => (
                                        <tr key={group.id}>
                                            {group.headers.map((header) => (
                                                <th key={header.id}>
                                                    <button onClick={header.column.getToggleSortingHandler()}>
                                                        {flexRender(header.column.columnDef.header, header.getContext())}
                                                        {header.column.getIsSorted() === 'asc'
                                                            ? ' ↑'
                                                            : header.column.getIsSorted() === 'desc'
                                                                ? ' ↓'
                                                                : ''}
                                                    </button>
                                                </th>
                                            ))}
                                        </tr>
                                    ))}
                                </thead>
                                <tbody>
                                    {table.getRowModel().rows.map((row) => (
                                        <tr key={row.id}>
                                            {row.getVisibleCells().map((cell) => (
                                                <td key={cell.id}>
                                                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                                                </td>
                                            ))}
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                        {!preview && (
                            <div className="pagination">
                                <span>
                                    Page {table.getState().pagination.pageIndex + 1} of{' '}
                                    {Math.max(1, table.getPageCount())}
                                </span>
                                <button
                                    title="Previous page"
                                    aria-label="Previous page"
                                    disabled={!table.getCanPreviousPage()}
                                    onClick={() => table.previousPage()}
                                >
                                    <ArrowLeft size={16} />
                                </button>
                                <button
                                    title="Next page"
                                    aria-label="Next page"
                                    disabled={!table.getCanNextPage()}
                                    onClick={() => table.nextPage()}
                                >
                                    <ArrowRight size={16} />
                                </button>
                            </div>
                        )}
                    </div>
                )}
                {result.plot && (
                    <div className="result-image">
                        <Plot blob={result.plot} />
                    </div>
                )}
            </div>
            {result.summary && <p className="summary">{result.summary}</p>}
        </section>
    )
}

function RunningStatus({ label, since }: { label: string; since: number }) {
    const [now, setNow] = useState(Date.now)
    useEffect(() => {
        const timer = window.setInterval(() => setNow(Date.now()), 1000)
        return () => window.clearInterval(timer)
    }, [])
    const elapsed = Math.max(0, Math.floor((now - since) / 1000))
    return (
        <div className="running-status" role="status">
            <div className="running-symbol">
                <LoaderCircle className="spin" size={28} />
            </div>
            <div>
                <strong>{label}</strong>
                <span>Please wait while your request is processed.</span>
            </div>
            <time aria-hidden="true">
                {Math.floor(elapsed / 60)}:{String(elapsed % 60).padStart(2, '0')}
            </time>
            <div className="activity-track" aria-hidden="true">
                <span />
            </div>
        </div>
    )
}

function ResolutionDialog({
    files,
    confirm,
    cancel,
}: {
    files: File[]
    confirm: (resolution: string) => void
    cancel: () => void
}) {
    const dialog = useRef<HTMLDialogElement>(null)
    const [resolution, setResolution] = useState('medium')
    useEffect(() => {
        const node = dialog.current
        node?.showModal()
        return () => node?.close()
    }, [])
    return (
        <dialog
            ref={dialog}
            className="resolution-dialog"
            aria-labelledby="resolution-title"
            onCancel={(event) => {
                event.preventDefault()
                cancel()
            }}
        >
            <div className="section-heading">
                <h2 id="resolution-title">Image resolution</h2>
                <button className="icon-button" aria-label="Close resolution dialog" onClick={cancel}>
                    <X size={18} />
                </button>
            </div>
            <p className="dialog-files">{files.map((file) => file.name).join(', ')}</p>
            <fieldset>
                <legend>Resolution</legend>
                {['original', 'medium', 'small'].map((value) => (
                    <label
                        className={`resolution-option ${resolution === value ? 'selected' : ''}`}
                        key={value}
                    >
                        <input
                            type="radio"
                            name="resolution"
                            value={value}
                            autoFocus={value === 'medium'}
                            checked={resolution === value}
                            onChange={() => setResolution(value)}
                        />
                        <span>{value[0].toUpperCase() + value.slice(1)}</span>
                    </label>
                ))}
            </fieldset>
            <div className="form-actions">
                <button className="button secondary" onClick={cancel}>
                    Cancel
                </button>
                <button className="button primary" onClick={() => confirm(resolution)}>
                    Continue
                </button>
            </div>
        </dialog>
    )
}

function WorkflowView({ workflow }: { workflow: Workflow }) {
    const {
        states,
        update,
        busy,
        busySince,
        activeWorkflow,
        ready,
        operation,
        consume,
        reserve,
        release,
        activity,
        present,
    } = useWorkspace()
    const state = states[workflow]
    const [pending, setPending] = useState<File[]>([])
    const pendingOwner = useRef<symbol | undefined>(undefined)
    const [selectionError, setSelectionError] = useState('')
    const input = useRef<HTMLInputElement>(null)
    const resultSection = useRef<HTMLDivElement>(null)
    const analyser = workflow === 'analyser'
    const disabled = Boolean(busy) || !ready
    const running = activeWorkflow === workflow
    useEffect(
        () => () => {
            if (pendingOwner.current) release(pendingOwner.current)
        },
        [release],
    )
    useEffect(() => {
        if (!state.result) return
        const result = state.result
        const frame = requestAnimationFrame(() => {
            const node = resultSection.current
            if (node?.isConnected && present(workflow, result)) {
                node.scrollIntoView({
                    behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches
                        ? 'instant'
                        : 'smooth',
                    block: 'start',
                })
            }
        })
        return () => cancelAnimationFrame(frame)
    }, [state.result, workflow, present])
    const upload = (files: File[], resolution: string, owner?: symbol) =>
        operation(
            'Uploading files',
            async () => {
                update(workflow, { error: undefined })
                try {
                    await api.upload(workflow, files, resolution)
                    consume(workflow)
                    update(workflow, { uploaded: files.map((file) => file.name) })
                } catch (error) {
                    consume(workflow)
                    update(workflow, { error: message(error) })
                }
            },
            owner,
        )
    const selectFiles = (files: File[]) => {
        if (input.current) input.current.value = ''
        if (!files.length || disabled) return
        setSelectionError('')
        const pdf = files.some((file) => /\.pdf$/i.test(file.name))
        if ((analyser && files.length !== 1) || (!analyser && pdf && files.length !== 1)) {
            setSelectionError(
                analyser ? 'Select one dataset at a time.' : 'Select one PDF without additional images.',
            )
            return
        }
        if (
            files.some((file) => !(analyser ? /\.(csv|xlsx)$/i : /\.(pdf|png|jpe?g)$/i).test(file.name))
        ) {
            setSelectionError('Unsupported file type.')
            return
        }
        if (analyser) {
            void upload(files, 'medium')
            return
        }
        const owner = reserve()
        if (!owner) {
            setSelectionError('Another operation is in progress. Try again when it finishes.')
            return
        }
        pendingOwner.current = owner
        setPending(files)
    }
    const cancel = () => {
        if (pendingOwner.current) release(pendingOwner.current)
        pendingOwner.current = undefined
        setPending([])
        requestAnimationFrame(() => input.current?.focus())
    }
    const confirm = (resolution: string) => {
        const owner = pendingOwner.current
        if (!owner) return
        const files = pending
        pendingOwner.current = undefined
        setPending([])
        void upload(files, resolution, owner)
    }
    const run = () =>
        operation('Running agents', async () => {
            activity(
                workflow === 'extractor'
                    ? 'Extracting data'
                    : analyser
                        ? 'Generating analysis / plot'
                        : 'Running OCR pipeline',
                workflow,
            )
            update(workflow, { error: undefined })
            try {
                const result = await api.run(workflow, state.prompt, state.previousError)
                update(workflow, { previousError: undefined })
                activity('Loading results', workflow)
                update(workflow, { result: await loadResult(result, workflow) })
            } catch (error) {
                update(workflow, {
                    error: message(error),
                    ...(error instanceof AgentFailure ? { previousError: message(error) } : {}),
                })
            } finally {
                consume(workflow)
            }
        })
    return (
        <div className="run-workspace" aria-busy={running}>
            <div className="workflow-grid">
                <section className="document-pane">
                    <div className="section-heading">
                        <h2>{analyser ? 'Dataset' : 'Documents'}</h2>
                        <span className="step-label">01</span>
                    </div>
                    <div
                        className="dropzone"
                        onDragOver={(event) => event.preventDefault()}
                        onDrop={(event) => {
                            event.preventDefault()
                            selectFiles(Array.from(event.dataTransfer.files))
                        }}
                    >
                        {analyser ? <FileText size={34} /> : <FileImage size={34} />}
                        <label className="file-label">
                            {analyser ? 'Choose a dataset' : 'Choose documents'}
                            <input
                                ref={input}
                                disabled={disabled}
                                type="file"
                                accept={analyser ? '.csv,.xlsx' : '.pdf,.png,.jpg,.jpeg'}
                                multiple={!analyser}
                                onChange={(event) => selectFiles(Array.from(event.target.files || []))}
                            />
                        </label>
                        <span>{analyser ? 'CSV or Excel' : 'PDF, PNG or JPEG'}</span>
                    </div>
                    {selectionError && <Notice>{selectionError}</Notice>}
                    {busy === 'Uploading files' && (
                        <div className="upload-status" role="status">
                            <LoaderCircle className="spin" size={18} />
                            Uploading files
                        </div>
                    )}
                    {state.uploaded.length > 0 && (
                        <ul className="uploaded-files">
                            {state.uploaded.slice(0, MAX_LISTED_UPLOADS).map((filename) => (
                                <li key={filename}>
                                    <FileText size={18} />
                                    <span>{filename}</span>
                                    <Check size={16} />
                                </li>
                            ))}
                            {state.uploaded.length > MAX_LISTED_UPLOADS && (
                                <li className="uploaded-files-more">
                                    … and {state.uploaded.length - MAX_LISTED_UPLOADS} more (
                                    {state.uploaded.length} files uploaded in total)
                                </li>
                            )}
                        </ul>
                    )}
                    {analyser && !state.uploaded.length && (
                        <Notice tone="warning">
                            No dataset uploaded. External-data requests can use the downloader agent.
                        </Notice>
                    )}
                </section>
                <section className="prompt-pane">
                    <div className="section-heading">
                        <h2>Your request</h2>
                        <span className="step-label">02</span>
                    </div>
                    <label className="field prompt-field">
                        {workflow === 'extractor' ? 'Extraction prompt' : 'Analysis prompt'}
                        <textarea
                            value={state.prompt}
                            disabled={disabled}
                            rows={10}
                            placeholder={
                                workflow === 'extractor'
                                    ? 'What would you like to extract?'
                                    : 'What would you like to analyse?'
                            }
                            onChange={(event) => update(workflow, { prompt: event.target.value })}
                        />
                    </label>
                    {state.error && (
                        <Notice>
                            <span className="error-text">{state.error}</span>
                            <button
                                className="icon-button"
                                title="Dismiss error"
                                aria-label="Dismiss error"
                                onClick={() => update(workflow, { error: undefined })}
                            >
                                <X size={16} />
                            </button>
                        </Notice>
                    )}
                    <div className="run-actions">
                        <button
                            className="button primary run-button"
                            disabled={disabled || !state.prompt.trim() || (!analyser && !state.uploaded.length)}
                            onClick={() => void run()}
                        >
                            {running ? <LoaderCircle className="spin" size={18} /> : <Play size={18} />}
                            {running
                                ? 'Running'
                                : `Run ${workflow === 'pipeline' ? 'pipeline' : workflow === 'extractor' ? 'extractor' : 'analyser'}`}
                        </button>
                    </div>
                </section>
            </div>
            {running && <RunningStatus label={busy} since={busySince} />}
            {state.result && (
                <div ref={resultSection} className="results-section">
                    <Results
                        key={`${workflow}-${state.resultRevision}`}
                        result={state.result}
                        preview={workflow === 'extractor'}
                        sideBySide={analyser}
                    />
                </div>
            )}
            {pending.length > 0 && <ResolutionDialog files={pending} confirm={confirm} cancel={cancel} />}
        </div>
    )
}

function AgentForm({ agent }: { agent: AgentName }) {
    const { busy, ready, operation } = useWorkspace()
    const config = useQuery({ queryKey: ['config', agent], queryFn: () => api.config(agent) })
    const providers = useQuery({ queryKey: ['model-providers'], queryFn: api.providers })
    const [edits, setDraft] = useState<AgentConfig>()
    const draft = edits || config.data
    const models = useQuery({
        queryKey: ['models', draft?.model_provider],
        queryFn: () => api.models(draft?.model_provider || ''),
        enabled: Boolean(draft),
    })
    const [key, setKey] = useState('')
    const [notice, setNotice] = useState('')
    const [error, setError] = useState('')
    if (config.isPending || providers.isPending)
        return (
            <section className="config-section">
                <LoaderCircle className="spin" size={18} /> Loading configuration
            </section>
        )
    if (config.error || providers.error || !draft)
        return (
            <section className="config-section">
                <Notice>{message(config.error || providers.error)}</Notice>
                <button className="button secondary" onClick={() => {
                    void config.refetch()
                    void providers.refetch()
                }}>
                    <RefreshCw size={16} />
                    Retry
                </button>
            </section>
        )
    const available = models.error ? [] : models.data || []
    const selectedModel = draft.model || available[0] || ''
    const missing = !available.includes(selectedModel)
    const providerMissing = !providers.data?.includes(draft.model_provider)
    const samplingValue = (name: 'temperature' | 'top_p', fallback: number, max: number) => {
        const value = draft.model_settings?.[name]
        return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= max
            ? value
            : fallback
    }
    const temperature = samplingValue('temperature', 0.01, 2)
    const topP = samplingValue('top_p', 1, 1)
    const change = (patch: Partial<AgentConfig>) => {
        setDraft({ ...draft, ...patch })
        setNotice('')
        setError('')
    }
    const changeSamplingValue = (name: 'temperature' | 'top_p', value: number, max: number) => {
        if (!Number.isFinite(value) || value < 0 || value > max) return
        change({ model_settings: { ...draft.model_settings, [name]: value } })
    }
    const save = () =>
        operation('Saving configuration', async () => {
            setError('')
            setNotice('')
            try {
                await api.save(agent, {
                    ...draft,
                    model: selectedModel,
                    // The key field is only shown for hosted providers. Send it
                    // only when the user typed one; an empty value is omitted so
                    // the backend keeps the stored key.
                    ...(draft.model_provider !== 'ollama' && key ? { api_key: key } : {}),
                    model_settings:
                        draft.model_provider === 'openai'
                            ? {}
                            : draft.model_provider === 'ollama'
                                ? {
                                    ...draft.model_settings,
                                    temperature,
                                    top_p: topP,
                                }
                                : draft.model_settings,
                })
                await config.refetch()
                setNotice('Configuration saved.')
            } catch (failure) {
                setError(message(failure))
            }
        })
    const reset = async () => {
        const confirmed = await confirmDialog(
            `Reset ${agent === 'analyser' ? 'analyser' : 'data extractor'} configuration to its defaults?`,
        )
        if (!confirmed) return
        void operation('Resetting configuration', async () => {
            setError('')
            setNotice('')
            try {
                await api.reset(agent)
                const fresh = await config.refetch()
                if (fresh.error) throw fresh.error
                if (fresh.data) setDraft(fresh.data)
                setNotice('Configuration reset.')
            } catch (failure) {
                setError(message(failure))
            }
        })
    }
    const disabled = Boolean(busy) || !ready
    return (
        <section className="config-section">
            <div className="section-heading">
                <h2>{agent === 'analyser' ? 'Analyser' : 'Data extractor'}</h2>
                <span className="agent-tag">
                    {agent === 'analyser' ? 'Analysis & plotting' : 'Vision & OCR'}
                </span>
            </div>
            <div className="config-fields">
                <label className="field">
                    Provider
                    <select
                        value={draft.model_provider}
                        disabled={disabled}
                        onChange={(event) => {
                            change({
                                model_provider: event.target.value,
                                model: '',
                            })
                        }}
                    >
                        {providerMissing && <option value={draft.model_provider} disabled>
                            {draft.model_provider} (unavailable)
                        </option>}
                        {providers.data?.map((provider) => (
                            <option key={provider} value={provider}>
                                {provider === 'openai' ? 'OpenAI' : provider === 'ollama' ? 'Ollama' : provider}
                            </option>
                        ))}
                    </select>
                </label>
                <label className="field">
                    Model
                    <select
                        value={missing ? '' : selectedModel}
                        disabled={disabled || !available.length}
                        onChange={(event) => change({ model: event.target.value })}
                    >
                        {missing && (
                            <option value="" disabled>
                                Select a model
                            </option>
                        )}
                        {available.map((model) => (
                            <option key={model}>{model}</option>
                        ))}
                    </select>
                </label>
            </div>
            {draft.model_provider === 'ollama' && (
                <div className="sampling-settings">
                    <label className="field sampling-field">
                        <span className="sampling-label">
                            Temperature <span className="sampling-value" aria-live="polite">{temperature}</span>
                        </span>
                        <input
                            id={`temperature-${agent}`}
                            aria-label="Temperature"
                            type="range"
                            min="0"
                            max="2"
                            step="0.1"
                            value={temperature}
                            disabled={disabled}
                            onChange={(event) =>
                                changeSamplingValue('temperature', Number(event.target.value), 2)
                            }
                        />
                    </label>
                    <label className="field sampling-field">
                        Top P
                        <input
                            aria-label="Top P"
                            type="number"
                            min="0"
                            max="1"
                            step="0.1"
                            value={topP}
                            disabled={disabled}
                            onChange={(event) =>
                                changeSamplingValue('top_p', event.target.valueAsNumber, 1)
                            }
                        />
                    </label>
                </div>
            )}
            <div className="model-status">
                {models.error ? (
                    <Notice>{message(models.error)}</Notice>
                ) : models.isPending ? (
                    <span><LoaderCircle className="spin" size={16} /> Loading models</span>
                ) : !models.isPending && !available.length ? (
                    <Notice tone="warning">No models available for {draft.model_provider}.</Notice>
                ) : (
                    missing && (
                        <Notice tone="warning">
                            The configured model is unavailable. Select a replacement.
                        </Notice>
                    )
                )}
                <button
                    className="icon-button"
                    title="Refresh models"
                    aria-label="Refresh models"
                    disabled={models.isFetching || disabled}
                    onClick={() => void models.refetch()}
                >
                    <RefreshCw size={16} className={models.isFetching ? 'spin' : ''} />
                </button>
            </div>
            {draft.model_provider !== 'ollama' && (
                <label className="field">
                    {providerLabel(draft.model_provider)} API key
                    <input
                        type="password"
                        autoComplete="off"
                        placeholder="Leave blank to keep the saved key"
                        value={key}
                        disabled={disabled}
                        onChange={(event) => setKey(event.target.value)}
                    />
                </label>
            )}
            <label className="field">
                System prompt
                <textarea
                    rows={13}
                    value={draft.domain_knowledge_prompt}
                    disabled={disabled}
                    onChange={(event) => change({ domain_knowledge_prompt: event.target.value })}
                />
            </label>
            {error && <Notice>{error}</Notice>}
            {notice && (
                <Notice tone="success">
                    <Check size={16} />
                    {notice}
                </Notice>
            )}
            <div className="form-actions">
                <button
                    className="button primary"
                    disabled={disabled || missing || providerMissing}
                    onClick={() => void save()}
                >
                    <Check size={16} />
                    Save configuration
                </button>
                <button className="button subtle danger" disabled={disabled} onClick={() => void reset()}>
                    <RefreshCw size={16} />
                    Reset
                </button>
            </div>
        </section>
    )
}
function PageHeading({ title, subtitle }: { title: string; subtitle: string }) {
    return (
        <header className="page-heading">
            <span className="eyebrow">WORKSPACE</span>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </header>
    )
}
function Configuration() {
    return (
        <>
            <PageHeading title="Agent configuration" subtitle="Models and system prompts" />
            <div className="configuration-grid">
                <AgentForm agent="data_extractor" />
                <AgentForm agent="analyser" />
            </div>
        </>
    )
}
function SingleAgent() {
    const { selectedAgent, selectAgent, busy } = useWorkspace()
    return (
        <>
            <Tabs.Root value={selectedAgent} onValueChange={(value) => selectAgent(value as Workflow)}>
                <Tabs.List className="tabs" aria-label="Agent mode">
                    <Tabs.Trigger value="extractor" disabled={busy === 'Choosing image resolution'}>
                        <ScanLine size={16} />
                        Data extractor
                    </Tabs.Trigger>
                    <Tabs.Trigger value="analyser" disabled={busy === 'Choosing image resolution'}>
                        <SlidersHorizontal size={16} />
                        Analyser
                    </Tabs.Trigger>
                </Tabs.List>
                <PageHeading
                    title={selectedAgent === 'extractor' ? 'Data extractor' : 'Analyser'}
                    subtitle={
                        selectedAgent === 'extractor'
                            ? 'Extract structured data from your documents'
                            : 'Turn your data into insights'
                    }
                />
                <Tabs.Content value="extractor">
                    <WorkflowView workflow="extractor" />
                </Tabs.Content>
                <Tabs.Content value="analyser">
                    <WorkflowView workflow="analyser" />
                </Tabs.Content>
            </Tabs.Root>
        </>
    )
}
function InstallModelDialog() {
    const dialog = useRef<HTMLDialogElement>(null)
    const { dependencyStatus, installDialogOpen, closeInstallDialog, installModel } = useWorkspace()
    useEffect(() => {
        const node = dialog.current
        if (installDialogOpen) node?.showModal()
        else node?.close()
        return () => node?.close()
    }, [installDialogOpen])
    return (
        <dialog
            ref={dialog}
            className="dependency-dialog"
            aria-labelledby="dependency-dialog-title"
            onCancel={(event) => {
                event.preventDefault()
                closeInstallDialog()
            }}
        >
            <div className="section-heading">
                <h2 id="dependency-dialog-title">Download required model?</h2>
                <button
                    className="icon-button"
                    aria-label="Close model download dialog"
                    onClick={closeInstallDialog}
                >
                    <X size={18} />
                </button>
            </div>
            <p>
                {dependencyStatus?.required_model || 'The required Gemma 4 model'} is not installed.
                Download it from Ollama to continue.
            </p>
            <div className="form-actions">
                <button className="button secondary" onClick={closeInstallDialog}>
                    Not now
                </button>
                <button className="button primary" onClick={() => void installModel()}>
                    <ArrowDownToLine size={16} />
                    Download model
                </button>
            </div>
        </dialog>
    )
}
function DependencyGate() {
    const {
        startupState,
        dependencyStatus,
        startupError,
        pullProgress,
        installDialogOpen,
        initialize,
        openInstallDialog,
        cancelInstall,
    } = useWorkspace()
    const progress =
        pullProgress?.total && pullProgress.completed !== undefined
            ? Math.min(100, Math.floor((pullProgress.completed / pullProgress.total) * 100))
            : undefined
    return (
        <div className="dependency-screen">
            <main className="dependency-content">
                <div className="brand dependency-brand">
                    <img className="brand-mark" src={isotype} alt="" width={46} height={31} />
                    <span className="wordmark">winmor</span>
                </div>
                <span className="eyebrow">AI Agent OCR</span>
                <h1>Preparing your workspace</h1>
                {startupState === 'checking' && (
                    <div className="dependency-status" role="status">
                        <LoaderCircle className="spin" size={18} />
                        Checking Ollama and the required model
                    </div>
                )}
                {(startupState === 'needs-model' || startupState === 'declined') && (
                    <>
                        {startupError && <Notice tone="warning">{startupError}</Notice>}
                        <p>
                            Ollama is connected, but {dependencyStatus?.required_model || 'the required model'}
                            {' '}is needed before the workspace can open.
                        </p>
                        <button className="button primary" onClick={openInstallDialog}>
                            <ArrowDownToLine size={16} />
                            Download required model
                        </button>
                    </>
                )}
                {startupState === 'installing' && (
                    <div className="dependency-install" role="status">
                        <div className="dependency-status">
                            <LoaderCircle className="spin" size={18} />
                            <span>{pullProgress?.status || 'Connecting to Ollama'}</span>
                            {progress !== undefined && <span>{progress}%</span>}
                        </div>
                        <progress
                            className="dependency-progress"
                            max="100"
                            value={progress}
                            aria-label="Model download progress"
                        />
                        {pullProgress?.total !== undefined && pullProgress.completed !== undefined && (
                            <span className="dependency-detail">
                                {(pullProgress.completed / 1_000_000_000).toFixed(2)} GB of{' '}
                                {(pullProgress.total / 1_000_000_000).toFixed(2)} GB
                            </span>
                        )}
                        <button className="button secondary" onClick={cancelInstall}>
                            <X size={16} />
                            Cancel download
                        </button>
                    </div>
                )}
                {startupState === 'error' && (
                    <>
                        <Notice>{startupError}</Notice>
                        {dependencyStatus?.ollama_reachable === false && (
                            <p className="dependency-hint">
                                If Ollama is not installed yet, download it, install it, make sure
                                it is running, then check again.
                            </p>
                        )}
                        <div className="dependency-actions">
                            {dependencyStatus?.ollama_reachable === false && (
                                <button
                                    className="button primary"
                                    onClick={() => void openExternal(OLLAMA_DOWNLOAD_URL)}
                                >
                                    <ArrowDownToLine size={16} />
                                    Download &amp; install Ollama
                                </button>
                            )}
                            <button className="button secondary" onClick={() => void initialize()}>
                                <RefreshCw size={16} />
                                Check again
                            </button>
                        </div>
                    </>
                )}
                {installDialogOpen && <InstallModelDialog />}
            </main>
        </div>
    )
}
function LinkedInIcon() {
    return (
        <svg width={16} height={16} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
            <path d="M20.45 20.45h-3.56v-5.57c0-1.33-.02-3.04-1.85-3.04-1.85 0-2.14 1.45-2.14 2.94v5.67H9.35V9h3.41v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.07 2.07 0 1 1 0-4.14 2.07 2.07 0 0 1 0 4.14zM7.12 20.45H3.55V9h3.57v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.22.79 24 1.77 24h20.45c.98 0 1.78-.78 1.78-1.73V1.73C24 .77 23.2 0 22.22 0z" />
        </svg>
    )
}
function InstagramIcon() {
    return (
        <svg width={16} height={16} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
            <path d="M12 2.16c3.2 0 3.58.01 4.85.07 1.17.05 1.8.25 2.23.41.56.22.96.48 1.38.9.42.42.68.82.9 1.38.16.42.36 1.06.41 2.23.06 1.27.07 1.65.07 4.85s-.01 3.58-.07 4.85c-.05 1.17-.25 1.8-.41 2.23-.22.56-.48.96-.9 1.38-.42.42-.82.68-1.38.9-.42.16-1.06.36-2.23.41-1.27.06-1.65.07-4.85.07s-3.58-.01-4.85-.07c-1.17-.05-1.8-.25-2.23-.41a3.72 3.72 0 0 1-1.38-.9 3.72 3.72 0 0 1-.9-1.38c-.16-.42-.36-1.06-.41-2.23C2.17 15.58 2.16 15.2 2.16 12s.01-3.58.07-4.85c.05-1.17.25-1.8.41-2.23.22-.56.48-.96.9-1.38.42-.42.82-.68 1.38-.9.42-.16 1.06-.36 2.23-.41C8.42 2.17 8.8 2.16 12 2.16zM12 0C8.74 0 8.33.01 7.05.07 5.78.13 4.9.33 4.14.63c-.79.3-1.46.72-2.12 1.38C1.35 2.68.93 3.35.63 4.14.33 4.9.13 5.78.07 7.05.01 8.33 0 8.74 0 12s.01 3.67.07 4.95c.06 1.27.26 2.15.56 2.91.3.79.72 1.46 1.38 2.12.66.66 1.33 1.08 2.12 1.38.76.3 1.64.5 2.91.56C8.33 23.99 8.74 24 12 24s3.67-.01 4.95-.07c1.27-.06 2.15-.26 2.91-.56.79-.3 1.46-.72 2.12-1.38.66-.66 1.08-1.33 1.38-2.12.3-.76.5-1.64.56-2.91.06-1.28.07-1.69.07-4.95s-.01-3.67-.07-4.95c-.06-1.27-.26-2.15-.56-2.91-.3-.79-.72-1.46-1.38-2.12A5.87 5.87 0 0 0 19.86.63c-.76-.3-1.64-.5-2.91-.56C15.67.01 15.26 0 12 0zm0 5.84A6.16 6.16 0 1 0 12 18.16 6.16 6.16 0 0 0 12 5.84zM12 16a4 4 0 1 1 0-8 4 4 0 0 1 0 8zm7.85-10.41a1.44 1.44 0 1 1-2.88 0 1.44 1.44 0 0 1 2.88 0z" />
        </svg>
    )
}
// Decorative animated chevron lines for the footer CTA band, matching the
// winmor.ai footer: faint static zigzags with a bright dash flowing along each.
// Disabled under prefers-reduced-motion by the .brand-lines .flow CSS.
const BRAND_LINE_POINTS_TOP =
    '-80,150 0,230 80,150 160,230 240,150 320,230 400,150 480,230 560,150 640,230 720,150 800,230 880,150 960,230 1040,150 1120,230 1200,150 1280,230 1360,150 1440,230 1520,150 1600,230 1680,150'
const BRAND_LINE_POINTS_BOTTOM =
    '-80,330 0,410 80,330 160,410 240,330 320,410 400,330 480,410 560,330 640,410 720,330 800,410 880,330 960,410 1040,330 1120,410 1200,330 1280,410 1360,330 1440,410 1520,330 1600,410 1680,330'
function BrandLines() {
    return (
        <svg
            className="brand-lines"
            viewBox="0 0 1600 560"
            preserveAspectRatio="xMidYMid slice"
            aria-hidden="true"
        >
            <g>
                <polyline
                    points={BRAND_LINE_POINTS_TOP}
                    fill="none"
                    stroke="#F2B134"
                    strokeOpacity="0.14"
                    strokeWidth="2"
                    strokeLinejoin="round"
                />
                <polyline
                    className="flow"
                    points={BRAND_LINE_POINTS_TOP}
                    fill="none"
                    stroke="#F2B134"
                    strokeOpacity="0.56"
                    strokeWidth="3"
                    strokeLinecap="round"
                    strokeDasharray="2 120"
                    style={{ animationDuration: '22s' }}
                />
            </g>
            <g>
                <polyline
                    points={BRAND_LINE_POINTS_BOTTOM}
                    fill="none"
                    stroke="#E63946"
                    strokeOpacity="0.14"
                    strokeWidth="2"
                    strokeLinejoin="round"
                />
                <polyline
                    className="flow"
                    points={BRAND_LINE_POINTS_BOTTOM}
                    fill="none"
                    stroke="#E63946"
                    strokeOpacity="0.56"
                    strokeWidth="3"
                    strokeLinecap="round"
                    strokeDasharray="2 120"
                    style={{ animationDuration: '28s' }}
                />
            </g>
        </svg>
    )
}
function Shell() {
    const { busy, ready, resetRunWorkspaces } = useWorkspace()
    if (!ready) return <DependencyGate />
    return (
        <div className="app-shell">
            <header className="site-header">
                <div className="header-bar">
                    <NavLink
                        to="/"
                        className="brand"
                        aria-label="winmor AI Agent OCR — start a fresh run"
                        title="Start a fresh run (clears prompts and uploads)"
                        onClick={() => resetRunWorkspaces()}
                    >
                        <img className="brand-mark" src={isotype} alt="" width={46} height={31} />
                        <span className="wordmark">winmor</span>
                        <span className="product-name">AI Agent OCR</span>
                    </NavLink>
                    <nav aria-label="Workspace">
                        <NavLink to="/" end>
                            <FileImage size={18} />
                            Run AI Agent OCR
                        </NavLink>
                        <NavLink to="/single">
                            <SlidersHorizontal size={18} />
                            Run single agent
                        </NavLink>
                        <NavLink to="/configure">
                            <Settings2 size={18} />
                            Configure agents
                        </NavLink>
                    </nav>
                    <div className="backend-status">
                        {busy ? (
                            <>
                                <LoaderCircle className="spin" size={15} />
                                <span role="status">{busy}</span>
                            </>
                        ) : (
                            <>
                                <span className={`status-dot ${ready ? 'online' : ''}`} />
                                {ready ? 'Backend connected' : 'Backend unavailable'}
                            </>
                        )}
                    </div>
                </div>
            </header>
            <div className="main-area">
                <main>
                    <Routes>
                        <Route
                            path="/"
                            element={
                                <>
                                    <PageHeading
                                        title="Run AI Agent OCR"
                                        subtitle="Document extraction, analysis and plotting"
                                    />
                                    <WorkflowView workflow="pipeline" />
                                </>
                            }
                        />
                        <Route path="/single" element={<SingleAgent />} />
                        <Route path="/configure" element={<Configuration />} />
                        <Route
                            path="*"
                            element={
                                <>
                                    <h1>Page not found</h1>
                                    <NavLink to="/">Return to workspace</NavLink>
                                </>
                            }
                        />
                    </Routes>
                </main>
            </div>
            <footer className="site-footer">
                <div className="footer-inner">
                    <div className="footer-cta-band">
                        <BrandLines />
                        <div className="footer-cta">
                            <h2 className="footer-cta-heading">
                                Let's find together the one process where AI would save you the
                                most time
                            </h2>
                            <p className="footer-cta-sub">
                                A free 30-minute conversation to understand your goals and see
                                if we can help.
                            </p>
                            <div className="footer-cta-actions">
                                <a
                                    className="footer-btn footer-btn-primary"
                                    href="https://winmor.ai/en/contact/"
                                    target="_blank"
                                    rel="noreferrer"
                                >
                                    Book a call
                                </a>
                                <a
                                    className="footer-btn footer-btn-outline"
                                    href="mailto:contacto@winmor.ai"
                                >
                                    contacto@winmor.ai
                                </a>
                            </div>
                        </div>
                    </div>
                    <div className="footer-columns">
                        <div className="footer-brand-col">
                            <span className="brand">
                                <img
                                    className="brand-mark"
                                    src={isotypeOnNavy}
                                    alt=""
                                    width={34}
                                    height={23}
                                />
                                <span className="wordmark">winmor</span>
                            </span>
                            <p className="footer-tagline">
                                Strategic AI partner: we identify opportunities, build tailored
                                solutions and integrate them into your operations.
                            </p>
                        </div>
                        <div className="footer-col">
                            <h3 className="footer-col-title">Contact</h3>
                            <a className="footer-link" href="mailto:contacto@winmor.ai">
                                <Mail size={16} />
                                contacto@winmor.ai
                            </a>
                        </div>
                        <div className="footer-col">
                            <h3 className="footer-col-title">Follow us</h3>
                            <a
                                className="footer-link"
                                href="https://www.linkedin.com/company/winmor-ai"
                                target="_blank"
                                rel="noreferrer"
                            >
                                <LinkedInIcon />
                                LinkedIn
                            </a>
                            <a
                                className="footer-link"
                                href="https://www.instagram.com/winmor.ai/"
                                target="_blank"
                                rel="noreferrer"
                            >
                                <InstagramIcon />
                                Instagram
                            </a>
                        </div>
                        <nav className="footer-col footer-nav" aria-label="winmor.ai">
                            <a className="footer-link" href="https://winmor.ai/en/" target="_blank" rel="noreferrer">
                                Home
                            </a>
                            <a className="footer-link" href="https://winmor.ai/en/about/" target="_blank" rel="noreferrer">
                                About us
                            </a>
                            <a className="footer-link" href="https://winmor.ai/en/services/" target="_blank" rel="noreferrer">
                                Services
                            </a>
                            <a className="footer-link" href="https://winmor.ai/en/demos/" target="_blank" rel="noreferrer">
                                Demos
                            </a>
                            <a className="footer-link" href="https://winmor.ai/en/contact/" target="_blank" rel="noreferrer">
                                Contact
                            </a>
                        </nav>
                    </div>
                    <div className="footer-legal">© 2026 Winmor. All rights reserved.</div>
                </div>
            </footer>
        </div>
    )
}
export default function App() {
    return (
        <QueryClientProvider client={queryClient}>
            <BrowserRouter>
                <WorkspaceProvider>
                    <Shell />
                </WorkspaceProvider>
            </BrowserRouter>
        </QueryClientProvider>
    )
}
