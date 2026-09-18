import { Filter, Maximize2, Minimize2, Pause, Play, RotateCcw, Scan } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { ConnectomeLayout, NeuralSnapshot } from '../types'
import { isCordNode, loadBrainAtlas, type AnatomyScope, type BrainAtlas } from '../lib/brainAnatomy'
import { neuronPulse } from '../lib/neuralDisplay'
import { BrainScene } from './BrainScene'

type BrainPanelProps = {
  layout: ConnectomeLayout | null
  neural?: NeuralSnapshot
  thinking?: boolean
  replay?: boolean
  eventKey?: string
}

export function BrainPanel({ layout, neural, thinking = false, replay = false, eventKey = '' }: BrainPanelProps) {
  const [threshold, setThreshold] = useState(.001)
  const [region, setRegion] = useState('all')
  const [scope, setScope] = useState<AnatomyScope>('brain')
  const [rotating, setRotating] = useState(false)
  const [connections, setConnections] = useState(false)
  const [viewKey, setViewKey] = useState(0)
  const [selected, setSelected] = useState<number | null>(null)
  const [renderFps, setRenderFps] = useState<number | null>(null)
  const [atlas, setAtlas] = useState<BrainAtlas | null>(null)
  const [atlasError, setAtlasError] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const panel = useRef<HTMLElement>(null)
  const expandButton = useRef<HTMLButtonElement>(null)
  const visibleNodes = useMemo(() => layout?.nodes.filter((node) => scope === 'cns' || !isCordNode(node)) ?? [], [layout, scope])
  const regions = useMemo(() => ['all', ...Array.from(new Set(visibleNodes.map((node) => node.region).filter(Boolean) as string[])).sort()], [visibleNodes])
  const filteredNodes = visibleNodes.filter((node) => region === 'all' || node.region === region)
  const changing = filteredNodes.filter((node) =>
    neuronPulse(neural?.delta?.[node.source_index ?? layout!.nodes.indexOf(node)] ?? 0, threshold).strength > 0).length
  const node = selected === null ? null : layout?.nodes[selected]
  const activityIndex = selected === null ? null : layout?.nodes[selected]?.source_index ?? selected
  const activity = activityIndex === null ? null : neural?.activity[activityIndex]
  const delta = activityIndex === null ? null : neural?.delta?.[activityIndex]
  const biological = layout?.biological && neural?.biological !== false

  useEffect(() => {
    let cancelled = false
    loadBrainAtlas().then((value) => { if (!cancelled) setAtlas(value) })
      .catch(() => { if (!cancelled) setAtlasError(true) })
    return () => { cancelled = true }
  }, [])
  useEffect(() => setSelected(null), [layout, region, scope])
  useEffect(() => {
    if (!expanded) return
    const oldOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    panel.current?.focus()
    return () => { document.body.style.overflow = oldOverflow; expandButton.current?.focus() }
  }, [expanded])
  function changeScope(next: AnatomyScope) {
    setScope(next); setRegion('all'); setRotating(false); setViewKey((key) => key + 1)
  }

  return <>
    {expanded && <div className="brain-backdrop" onClick={() => setExpanded(false)} />}
    <section ref={panel} tabIndex={-1} className={`stage-card brain-card ${expanded ? 'expanded' : ''}`}
      role={expanded ? 'dialog' : undefined} aria-modal={expanded || undefined} aria-label="Live MaleCNS activity"
      onKeyDown={(event) => {
        if (!expanded) return
        if (event.key === 'Escape') { event.stopPropagation(); setExpanded(false) }
        if (event.key !== 'Tab') return
        const controls = Array.from(panel.current?.querySelectorAll<HTMLElement>('button, input, select, a[href]') ?? [])
        const first = controls[0], last = controls.at(-1)
        if (event.shiftKey && (document.activeElement === first || document.activeElement === panel.current)) {
          event.preventDefault(); last?.focus()
        } else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus() }
      }}>
    <div className="stage-heading">
      <div><span className="eyebrow">02 / The nervous system</span><h2>Inside the fly</h2></div>
      <div className={`provenance-pill ${biological ? 'verified' : 'fallback'}`} role="status">
        <span className="pulse-dot" />{biological ? 'MaleCNS v1' : 'Development graph'}
      </div>
    </div>
    <div className="anatomy-navigation">
      <div className="anatomy-tabs" role="group" aria-label="Anatomical view">
        <button aria-pressed={scope === 'brain'} onClick={() => changeScope('brain')}>Brain</button>
        <button aria-pressed={scope === 'cns'} onClick={() => changeScope('cns')}>Brain + nerve cord</button>
      </div>
      <div className="anatomy-actions">
        <button className="icon-button" title="Reset to front view" aria-label="Reset brain view"
          onClick={() => { setViewKey((key) => key + 1); setRotating(false) }}><RotateCcw size={14} /></button>
        <button ref={expandButton} className="icon-button" title={expanded ? 'Close expanded view' : 'Expand brain view'}
          aria-label={expanded ? 'Close expanded brain view' : 'Expand brain view'} aria-expanded={expanded}
          onClick={() => setExpanded((value) => !value)}>{expanded ? <Minimize2 size={14} /> : <Maximize2 size={14} />}</button>
      </div>
    </div>
    <div className="brain-canvas">
      <div className={`neural-phase ${thinking ? 'thinking' : ''}`} role="status">
        <span className="phase-indicator" />
        {replay ? 'Inspecting a recorded step' : thinking
          ? `Thinking · step ${neural?.step_in_move ?? 0} / ${neural?.total_steps ?? 12}` : 'At rest · waiting for the next decision'}
      </div>
      <BrainScene key={viewKey} layout={layout} atlas={atlas} neural={neural} threshold={threshold}
        region={region} scope={scope} rotating={rotating} thinking={thinking} replay={replay}
        connections={connections} pulseKey={`${eventKey}:${neural?.step ?? 0}`}
        onSelect={setSelected} onFps={setRenderFps} />
      {!layout && <div className="empty-stage">Waiting for connectome geometry…</div>}
      <div className="anatomy-caption">{scope === 'brain' ? 'Brain · native anatomical coordinates' : 'Brain + ventral nerve cord · native coordinates'}<span>drag to explore</span></div>
    </div>
    <div className="brain-stats" aria-label="Neural display statistics">
      <span><strong>{filteredNodes.length.toLocaleString()}</strong> model neurons in view</span>
      <span><strong>{thinking ? changing : 0}</strong> changing this step</span>
      <span><strong>{neural?.summary?.propagation_ms?.toFixed(1) ?? '—'} ms</strong> compute</span>
      <span><strong>{renderFps?.toFixed(0) ?? '—'} FPS</strong> render</span>
    </div>
    <div className="brain-toolbar">
      <label className="compact-select"><Filter size={14} />
        <select value={region} onChange={(event) => setRegion(event.target.value)} aria-label="Filter brain region">
          {regions.map((value) => <option key={value} value={value}>{value === 'all' ? 'All model neurons' : value.replaceAll('_', ' ')}</option>)}
        </select>
      </label>
      <label className="threshold-control">change ≥ {threshold.toFixed(3)}
        <input type="range" min="0.001" max="0.02" step="0.001" value={threshold}
          onChange={(event) => setThreshold(Number(event.target.value))} aria-label="Minimum neuron change to flash" />
      </label>
      <button className="icon-button" onClick={() => setRotating((value) => !value)}
        title={rotating ? 'Pause rotation' : 'Auto-rotate'} aria-label={rotating ? 'Pause brain rotation' : 'Auto-rotate brain'} aria-pressed={rotating}>
        {rotating ? <Pause size={16} /> : <Play size={16} />}
      </button>
    </div>
    <div className="neural-legend">
      <span className="positive"><i />Increasing</span><span className="negative"><i />Decreasing</span>
      <label className="connections-toggle"><input type="checkbox" checked={connections} onChange={(event) => setConnections(event.target.checked)} />Connections</label>
    </div>
    <div className="anatomy-note">
      {atlasError ? 'Anatomical shell unavailable; showing runtime soma locations. ' : biological
        ? 'Dim anatomy is context; only model neurons flash. ' : 'Development graph; no biological anatomy overlay. '}
      Pulses show changes in a rate model, not measured biological spikes.
      {connections && ' Lines are a sample of real graph edges, not measured signal paths.'}
      {biological && <a href="https://male-cns.janelia.org/download/" target="_blank" rel="noreferrer"> MaleCNS / FlyEM · CC BY 4.0</a>}
    </div>
    <div className="neuron-inspector"><Scan size={15} />
      {node ? <span>neuron <strong>{String(node.id)}</strong> · {node.region ?? 'unassigned'} · state <strong>{(activity ?? 0).toFixed(4)}</strong> · Δ <strong>{(delta ?? 0).toFixed(4)}</strong></span>
        : <span>Select a model neuron to inspect its state and change.</span>}
    </div>
  </section></>
}
