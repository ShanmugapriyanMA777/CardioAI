import React, { useMemo, useState } from 'react'
import PlotlyChart from './PlotlyChart'

const LEADS = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

export default function ECGGridViewer({
  rawSignal,
  processedSignal,
  samplingRate = 100,
  attribution = null,
  leadImportance = null,
  defaultMode = 'processed',
}) {
  const [viewMode, setViewMode] = useState(defaultMode) // 'processed' | 'raw' | 'compare'
  const [selectedLead, setSelectedLead] = useState('ALL')

  const activeSignal = viewMode === 'raw' ? rawSignal : processedSignal || rawSignal

  const gridData = useMemo(() => {
    if (!activeSignal || activeSignal.length !== 12) return { data: [], layout: {} }
    const n = activeSignal[0].length
    const t = Array.from({ length: n }, (_, i) => i / samplingRate)
    const leadsToShow = selectedLead === 'ALL' ? LEADS.map((name, i) => ({ name, i })) : [{ name: selectedLead, i: LEADS.indexOf(selectedLead) }]

    const traces = []
    const shapes = []
    const annotations = []
    const rowHeight = 1.0 / leadsToShow.length

    leadsToShow.forEach(({ name, i }, idx) => {
      const yAxisName = idx === 0 ? 'y' : `y${idx + 1}`
      const yArr = activeSignal[i]
      if (viewMode === 'compare' && rawSignal && processedSignal) {
        // Normalize raw visually so both align neatly
        const meanR = rawSignal[i].reduce((a, b) => a + b, 0) / rawSignal[i].length
        const stdR = Math.sqrt(rawSignal[i].reduce((a, b) => a + (b - meanR) ** 2, 0) / rawSignal[i].length) || 1
        traces.push({
          x: t,
          y: rawSignal[i].map((v) => (v - meanR) / stdR),
          type: 'scatter',
          mode: 'lines',
          name: `${name} (raw norm)`,
          yaxis: yAxisName,
          line: { color: '#94a3b8', width: 1.0 },
          hovertemplate: `${name} Raw | t=%{x:.2f}s | z=%{y:.2f}<extra></extra>`,
          showlegend: idx === 0,
        })
        traces.push({
          x: t,
          y: processedSignal[i],
          type: 'scatter',
          mode: 'lines',
          name: `${name} (filtered)`,
          yaxis: yAxisName,
          line: { color: '#0369a1', width: 1.3 },
          hovertemplate: `${name} Proc | t=%{x:.2f}s | z=%{y:.2f}<extra></extra>`,
          showlegend: idx === 0,
        })
      } else {
        traces.push({
          x: t,
          y: yArr,
          type: 'scatter',
          mode: 'lines',
          name,
          yaxis: yAxisName,
          line: { color: viewMode === 'raw' ? '#0f172a' : '#0369a1', width: 1.25 },
          hovertemplate: `Lead ${name} | t=%{x:.2f}s | %{y:.3f}<extra></extra>`,
          showlegend: false,
        })
      }

      if (attribution && attribution.length === n) {
        // Highlight salient windows > 0.55 with translucent amber shading
        let inWin = false
        let start = 0
        for (let k = 0; k < n; k++) {
          if (attribution[k] >= 0.55 && !inWin) {
            inWin = true
            start = k / samplingRate
          } else if ((attribution[k] < 0.55 || k === n - 1) && inWin) {
            inWin = false
            shapes.push({
              type: 'rect',
              xref: 'x',
              yref: 'paper',
              x0: start,
              x1: k / samplingRate,
              y0: 1 - (idx + 1) * rowHeight,
              y1: 1 - idx * rowHeight,
              fillcolor: 'rgba(245, 158, 11, 0.22)',
              line: { width: 0 },
              layer: 'below',
            })
          }
        }
      }

      const imp = leadImportance ? leadImportance[name] : null
      annotations.push({
        xref: 'paper',
        yref: 'paper',
        x: 0.004,
        y: 1 - idx * rowHeight - rowHeight * 0.14,
        text: imp !== null && imp !== undefined ? `<b>${name}</b> <span style="color:#64748b;font-size:9px">(${(imp * 100).toFixed(1)}%)</span>` : `<b>${name}</b>`,
        showarrow: false,
        xanchor: 'left',
        yanchor: 'top',
        font: { size: 10, color: '#0f172a' },
      })
    })

    const layout = {
      height: selectedLead === 'ALL' ? 680 : 280,
      margin: { t: 16, r: 16, b: 38, l: 42 },
      plot_bgcolor: '#fff9f9',
      paper_bgcolor: '#ffffff',
      hovermode: 'x unified',
      shapes,
      annotations,
      xaxis: {
        title: 'Time (seconds)',
        range: [0, n / samplingRate],
        dtick: 0.2,
        gridcolor: 'rgba(225, 29, 72, 0.14)',
        zeroline: false,
        tickvals: Array.from({ length: Math.ceil(n / samplingRate) + 1 }, (_, k) => k),
        ticktext: Array.from({ length: Math.ceil(n / samplingRate) + 1 }, (_, k) => `${k}s`),
      },
      legend: { orientation: 'h', y: 1.04, x: 0 },
    }

    leadsToShow.forEach((_, idx) => {
      const key = idx === 0 ? 'yaxis' : `yaxis${idx + 1}`
      const y1 = 1 - idx * rowHeight
      const y0 = 1 - (idx + 1) * rowHeight + (leadsToShow.length > 1 ? 0.008 : 0)
      layout[key] = {
        domain: [y0, y1],
        gridcolor: 'rgba(225, 29, 72, 0.10)',
        zeroline: true,
        zerolinecolor: 'rgba(100, 116, 139, 0.25)',
        showticklabels: selectedLead !== 'ALL',
      }
    })

    return { data: traces, layout }
  }, [activeSignal, rawSignal, processedSignal, samplingRate, selectedLead, viewMode, attribution, leadImportance])

  return (
    <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-100 bg-slate-50/70">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-600">
            12-Lead ECG Waveform
          </span>
          <span className="text-xs text-slate-400">|</span>
          <span className="text-xs font-mono text-slate-500">
            {samplingRate} Hz • {activeSignal ? (activeSignal[0].length / samplingRate).toFixed(1) : '—'}s
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {rawSignal && processedSignal && (
            <div className="inline-flex rounded-lg bg-slate-200/70 p-0.5 text-xs font-medium">
              {['processed', 'raw', 'compare'].map((mode) => (
                <button
                  key={mode}
                  onClick={() => setViewMode(mode)}
                  className={`px-2.5 py-1 rounded-md capitalize transition ${
                    viewMode === mode ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
          )}
          <select
            value={selectedLead}
            onChange={(e) => setSelectedLead(e.target.value)}
            className="text-xs font-medium bg-white border border-slate-200 rounded-lg px-2.5 py-1.5 text-slate-700 focus:outline-none focus:ring-2 focus:ring-sky-500"
          >
            <option value="ALL">All 12 Leads</option>
            {LEADS.map((l) => (
              <option key={l} value={l}>Lead {l}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="p-2">
        <PlotlyChart
          data={gridData.data}
          layout={gridData.layout}
          style={{ height: selectedLead === 'ALL' ? 680 : 280 }}
        />
      </div>
    </div>
  )
}
