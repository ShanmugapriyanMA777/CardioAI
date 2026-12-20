import React, { useMemo, useState } from 'react'
import { AlertTriangle, Info, Loader2, Sparkles } from 'lucide-react'
import { api } from '../api/client'
import ECGGridViewer from '../components/ECGGridViewer'
import PlotlyChart from '../components/PlotlyChart'

const CLASSES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']

export default function ExplainabilityPage({ modelsInfo, activeSignal, activeResult, onNavigate }) {
  const [targetClass, setTargetClass] = useState(activeResult?.predictions?.[0]?.label || 'NORM')
  const [modelName, setModelName] = useState('')
  const [explanation, setExplanation] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const deepModels = (modelsInfo?.models || []).filter((m) => m.type === 'deep_learning')

  async function runExplain() {
    if (!activeSignal) {
      setError('Select or upload an ECG on the ECG Analysis tab first.')
      return
    }
    setError('')
    setLoading(true)
    try {
      const res = await api.explain({
        signal: activeSignal.signal,
        sampling_rate_hz: activeSignal.sampling_rate_hz,
        target_class: targetClass,
        model_name: modelName || undefined,
      })
      setExplanation(res)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const leadOccData = useMemo(() => {
    if (!explanation?.lead_occlusion_delta_prob) return []
    const entries = Object.entries(explanation.lead_occlusion_delta_prob)
    return [{
      x: entries.map(([k]) => k),
      y: entries.map(([, v]) => v),
      type: 'bar',
      marker: { color: entries.map(([, v]) => (v >= 0 ? '#0284c7' : '#e11d48')) },
      hovertemplate: 'Lead %{x}: Δprob = %{y:.4f}<extra></extra>',
    }]
  }, [explanation])

  const temporalData = useMemo(() => {
    if (!explanation) return []
    const t = explanation.gradcam_1d.map((_, i) => i / 100)
    return [
      { x: t, y: explanation.gradcam_1d, type: 'scatter', mode: 'lines', name: '1D Grad-CAM', line: { color: '#f59e0b', width: 2 } },
      { x: t, y: explanation.ig_temporal, type: 'scatter', mode: 'lines', name: 'Integrated Gradients |IG|', line: { color: '#0284c7', width: 1.5 } },
      { x: t, y: explanation.saliency_temporal, type: 'scatter', mode: 'lines', name: 'Input×Grad Saliency', line: { color: '#0d9488', width: 1.2, dash: 'dot' } },
    ]
  }, [explanation])

  const heatmapData = useMemo(() => {
    if (!explanation?.per_lead_ig_heatmap) return []
    const leads = explanation.leads || Object.keys(explanation.per_lead_ig_heatmap)
    const z = leads.map((l) => explanation.per_lead_ig_heatmap[l])
    const x = z[0].map((_, idx) => (idx * (explanation.heatmap_stride || 5)) / 100)
    return [{
      z,
      x,
      y: leads,
      type: 'heatmap',
      colorscale: 'YlOrRd',
      colorbar: { title: 'Norm |IG|' },
    }]
  }, [explanation])

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 tracking-tight">Explainable AI (1D Grad-CAM, IG &amp; Lead Attribution)</h1>
          <p className="text-sm text-slate-500 mt-1">
            Inspect which leads and cardiac waveform segments drove model probability for a selected ECG diagnostic category.
          </p>
        </div>
        {!activeSignal && (
          <button
            onClick={() => onNavigate('analyze')}
            className="px-4 py-2 bg-sky-700 text-white text-sm font-medium rounded-lg"
          >
            Select an ECG First
          </button>
        )}
      </div>

      {/* Selector Bar */}
      <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm flex flex-wrap items-end gap-4">
        <div>
          <label className="block text-xs font-medium text-slate-500 mb-1">Active ECG</label>
          <div className="text-xs font-mono bg-slate-100 px-3 py-2 rounded-lg text-slate-700">
            {activeSignal ? activeSignal.filename : 'None loaded'}
          </div>
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-500 mb-1">Target Diagnostic Class</label>
          <select
            value={targetClass}
            onChange={(e) => setTargetClass(e.target.value)}
            className="text-xs border border-slate-200 rounded-lg px-3 py-2 bg-white"
          >
            {CLASSES.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-500 mb-1">Model for Attribution</label>
          <select
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
            className="text-xs border border-slate-200 rounded-lg px-3 py-2 bg-white"
          >
            <option value="">Best Single Model (Auto)</option>
            {deepModels.map((m) => <option key={m.name} value={m.name}>{m.name}</option>)}
          </select>
        </div>
        <button
          onClick={runExplain}
          disabled={loading || !activeSignal}
          className="inline-flex items-center gap-2 px-4 py-2 bg-amber-600 hover:bg-amber-700 disabled:bg-slate-300 text-white text-sm font-medium rounded-lg transition"
        >
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
          Compute Attribution Maps
        </button>
      </div>

      {error && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 text-xs px-4 py-3 rounded-lg flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {explanation && (
        <div className="space-y-5">
          <div className="bg-sky-50 border border-sky-200 rounded-xl p-3.5 flex items-start gap-2.5 text-xs text-sky-900">
            <Info className="w-4 h-4 shrink-0 mt-0.5 text-sky-700" />
            <span>
              <strong>Scientific Caution:</strong> {explanation.note} (Model: <span className="font-mono">{explanation.model_used}</span>, Class: <span className="font-mono font-bold">{explanation.target_class}</span>)
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-800 mb-1">Lead-Wise Occlusion Importance (Δ Probability)</h3>
              <p className="text-[11px] text-slate-500 mb-2">Positive = masking lead reduced predicted probability (supporting evidence).</p>
              <PlotlyChart
                data={leadOccData}
                layout={{ yaxis: { title: 'Δ Probability' }, margin: { t: 16, r: 16, b: 36, l: 56 } }}
                style={{ height: 270 }}
              />
            </div>

            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-800 mb-1">Temporal Attribution Comparison</h3>
              <p className="text-[11px] text-slate-500 mb-2">Normalized importance over the 10-second cardiac rhythm window.</p>
              <PlotlyChart
                data={temporalData}
                layout={{
                  xaxis: { title: 'Time (s)' },
                  yaxis: { title: 'Norm Importance', range: [0, 1.05] },
                  legend: { orientation: 'h', y: 1.15, x: 0 },
                  margin: { t: 28, r: 16, b: 36, l: 48 },
                }}
                style={{ height: 270 }}
              />
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
            <h3 className="text-sm font-semibold text-slate-800 mb-2">12-Lead Integrated Gradients Attribution Heatmap</h3>
            <PlotlyChart
              data={heatmapData}
              layout={{
                xaxis: { title: 'Time (seconds)' },
                yaxis: { autorange: 'reversed' },
                margin: { t: 16, r: 24, b: 40, l: 48 },
              }}
              style={{ height: 340 }}
            />
          </div>

          <ECGGridViewer
            processedSignal={explanation.processed_signal}
            samplingRate={100}
            attribution={explanation.combined_temporal}
            leadImportance={explanation.lead_ig_importance}
            defaultMode="processed"
          />
        </div>
      )}
    </div>
  )
}
