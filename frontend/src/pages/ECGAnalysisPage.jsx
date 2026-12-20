import React, { useEffect, useState } from 'react'
import { AlertTriangle, CheckCircle2, FileUp, Loader2, Play, ShieldAlert, Sparkles } from 'lucide-react'
import { api } from '../api/client'
import ECGGridViewer from '../components/ECGGridViewer'

export default function ECGAnalysisPage({
  modelsInfo,
  activeSignal,
  setActiveSignal,
  activeResult,
  setActiveResult,
  onAnalysisComplete,
  onNavigate,
}) {
  const [samples, setSamples] = useState([])
  const [selectedModel, setSelectedModel] = useState('ensemble')
  const [selectedProfile, setSelectedProfile] = useState('diagnostic_standard')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [uploadRate, setUploadRate] = useState('')

  useEffect(() => {
    api.samples(20).then((d) => setSamples(d.samples || [])).catch(() => {})
  }, [])

  useEffect(() => {
    if (modelsInfo?.models?.length) {
      const hasEns = modelsInfo.models.some((m) => m.name === 'ensemble')
      if (!hasEns) setSelectedModel(modelsInfo.models[0].name)
    }
  }, [modelsInfo])

  async function handleFileUpload(e) {
    const file = e.target.files?.[0]
    if (!file) return
    setError('')
    setLoading(true)
    try {
      const res = await api.uploadFile(file, uploadRate ? Number(uploadRate) : undefined)
      setActiveSignal({
        signal: res.signal,
        sampling_rate_hz: res.sampling_rate_hz,
        filename: res.filename,
        source: 'upload',
        ground_truth: null,
        quality: res.signal_quality,
      })
      setActiveResult(null)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function loadSample(ecgId) {
    setError('')
    setLoading(true)
    try {
      const s = await api.sampleById(ecgId)
      setActiveSignal({
        signal: s.signal,
        sampling_rate_hz: s.sampling_rate_hz,
        filename: `ptbxl_test_ecg_${s.ecg_id}`,
        source: 'ptbxl_fold10_sample',
        ground_truth: s.ground_truth_labels,
        meta: s.metadata,
      })
      setActiveResult(null)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function runInference() {
    if (!activeSignal) {
      setError('Upload an ECG CSV/NPY file or select a real PTB-XL Fold 10 sample first.')
      return
    }
    setError('')
    setLoading(true)
    try {
      const res = await api.predict({
        signal: activeSignal.signal,
        sampling_rate_hz: activeSignal.sampling_rate_hz,
        model_name: selectedModel,
        profile: selectedProfile,
        filename: activeSignal.filename,
        source: activeSignal.source,
        mc_dropout_samples: 12,
        include_waveforms: true,
      })
      setActiveResult(res)
      if (onAnalysisComplete) onAnalysisComplete()
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const unc = activeResult?.uncertainty
  const sqi = activeResult?.signal_quality || activeSignal?.quality

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 tracking-tight">ECG Upload &amp; Multi-Label Inference</h1>
          <p className="text-sm text-slate-500 mt-1">
            Upload a 12-lead CSV/NPY recording or load a real held-out PTB-XL Fold 10 test signal to inspect preprocessing, predictions, and uncertainty.
          </p>
        </div>
        {activeResult && (
          <button
            onClick={() => onNavigate('explain')}
            className="inline-flex items-center gap-2 px-4 py-2 bg-amber-600 hover:bg-amber-700 text-white text-sm font-medium rounded-lg shadow-sm transition"
          >
            <Sparkles className="w-4 h-4" />
            Explain Prediction (XAI)
          </button>
        )}
      </div>

      {/* Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Upload Card */}
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm space-y-3">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-600">1. Upload ECG Signal (.csv / .npy)</h2>
          <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-200 hover:border-sky-400 rounded-lg p-4 cursor-pointer transition bg-slate-50/50">
            <FileUp className="w-6 h-6 text-sky-600 mb-1.5" />
            <span className="text-xs font-medium text-slate-700">Choose 12-lead ECG file</span>
            <span className="text-[11px] text-slate-400 mt-0.5">Shape (12, T) or (T, 12), max 10 MB</span>
            <input type="file" accept=".csv,.txt,.npy" onChange={handleFileUpload} className="hidden" />
          </label>
          <div className="flex items-center gap-2">
            <label className="text-xs text-slate-500 shrink-0">Override fs (Hz):</label>
            <input
              type="number"
              placeholder="Auto (100/500)"
              value={uploadRate}
              onChange={(e) => setUploadRate(e.target.value)}
              className="w-full text-xs border border-slate-200 rounded-md px-2 py-1 focus:outline-none focus:ring-2 focus:ring-sky-500"
            />
          </div>
        </div>

        {/* Real Sample Picker */}
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm space-y-2.5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-600">Or Load Held-Out PTB-XL Test ECG (Fold 10)</h2>
          <div className="max-h-36 overflow-y-auto space-y-1.5 pr-1">
            {samples.length ? samples.map((s) => (
              <button
                key={s.ecg_id}
                onClick={() => loadSample(s.ecg_id)}
                className={`w-full text-left px-2.5 py-1.5 rounded-lg border text-xs flex items-center justify-between transition ${
                  activeSignal?.filename === `ptbxl_test_ecg_${s.ecg_id}`
                    ? 'border-sky-500 bg-sky-50 text-sky-900'
                    : 'border-slate-200 hover:bg-slate-50 text-slate-700'
                }`}
              >
                <span className="font-mono font-medium">#{s.ecg_id}</span>
                <span className="text-[11px] text-slate-500">{s.sex}, {s.age ?? '?'}y</span>
                <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-100 text-slate-700">
                  {s.ground_truth_labels.join('+')}
                </span>
              </button>
            )) : (
              <div className="text-xs text-slate-400 py-4 text-center">No Fold 10 samples loaded yet.</div>
            )}
          </div>
        </div>

        {/* Model & Profile */}
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm flex flex-col justify-between space-y-3">
          <div className="space-y-3">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-600">2. Pipeline Configuration</h2>
            <div>
              <label className="text-xs text-slate-500 block mb-1">Model Architecture</label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full text-xs border border-slate-200 rounded-lg px-2.5 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-sky-500"
              >
                {(modelsInfo?.models || []).map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.name}{m.is_best_single ? ' (best single)' : ''}{m.type === 'ensemble' ? ' (weighted stack)' : ''}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="text-xs text-slate-500 block mb-1">Preprocessing Profile</label>
              <select
                value={selectedProfile}
                onChange={(e) => setSelectedProfile(e.target.value)}
                className="w-full text-xs border border-slate-200 rounded-lg px-2.5 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-sky-500"
              >
                {Object.keys(modelsInfo?.preprocessing_profiles || { diagnostic_standard: '' }).map((p) => (
                  <option key={p} value={p}>{p}</option>
                ))}
              </select>
            </div>
          </div>
          <button
            onClick={runInference}
            disabled={loading || !activeSignal}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 bg-sky-700 hover:bg-sky-800 disabled:bg-slate-300 text-white text-sm font-medium rounded-lg shadow-sm transition"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            Run Multi-Label Analysis
          </button>
        </div>
      </div>

      {error && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 text-xs px-4 py-3 rounded-lg flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Results Panel */}
      {activeResult && (
        <div className="space-y-4">
          {/* Abstention / Reliability Banner */}
          <div className={`rounded-xl border p-4 flex flex-wrap items-start justify-between gap-4 ${
            unc.abstain
              ? 'bg-rose-50 border-rose-200 text-rose-900'
              : unc.reliability_level === 'HIGH'
                ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
                : 'bg-amber-50 border-amber-200 text-amber-900'
          }`}>
            <div className="flex items-start gap-3">
              {unc.abstain ? <ShieldAlert className="w-5 h-5 mt-0.5 shrink-0" /> : <CheckCircle2 className="w-5 h-5 mt-0.5 shrink-0" />}
              <div>
                <div className="text-sm font-semibold">
                  {unc.abstain ? unc.message : `Reliability: ${unc.reliability_level}`}
                </div>
                <div className="text-xs mt-0.5 opacity-90">
                  {!unc.abstain ? unc.message : unc.reasons.join(' ')}
                </div>
              </div>
            </div>
            <div className="flex flex-wrap gap-3 text-xs font-mono">
              <span>SQI: <b>{sqi?.overall_score}</b> ({sqi?.status})</span>
              <span>MC std: <b>{unc.max_mc_dropout_std ?? '—'}</b></span>
              {unc.max_ensemble_disagreement !== null && <span>Ens std: <b>{unc.max_ensemble_disagreement}</b></span>}
              {unc.ood_mahalanobis_distance !== null && (
                <span>OOD: <b>{unc.ood_mahalanobis_distance}</b> / {unc.ood_threshold}</span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* Multi-label Probabilities */}
            <div className="lg:col-span-2 bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-slate-800">
                  Independent Multi-Label Probabilities ({activeResult.model_used})
                </h3>
                {activeSignal?.ground_truth && (
                  <span className="text-xs font-mono bg-slate-100 text-slate-700 px-2 py-0.5 rounded">
                    PTB-XL Fold 10 GT: {activeSignal.ground_truth.join(', ')}
                  </span>
                )}
              </div>
              <div className="space-y-3">
                {activeResult.predictions.map((p) => {
                  const pct = Math.round(p.probability * 1000) / 10
                  const thrPct = Math.round(p.threshold * 100)
                  return (
                    <div key={p.label} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-bold text-slate-900 w-12">{p.label}</span>
                          {p.predicted_positive && (
                            <span className="px-1.5 py-0.5 rounded bg-sky-100 text-sky-800 text-[10px] font-semibold">POSITIVE</span>
                          )}
                          <span className="text-slate-400 hidden sm:inline truncate max-w-xs">{p.description.split('(')[0]}</span>
                        </div>
                        <div className="font-mono tabular-nums text-slate-700">
                          <b>{pct.toFixed(1)}%</b>
                          <span className="text-slate-400 ml-1.5">thr {thrPct}%</span>
                        </div>
                      </div>
                      <div className="relative h-2.5 bg-slate-100 rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all ${p.predicted_positive ? 'bg-sky-600' : 'bg-slate-400'}`}
                          style={{ width: `${Math.min(100, pct)}%` }}
                        />
                        <div
                          className="absolute top-0 bottom-0 w-0.5 bg-rose-500"
                          style={{ left: `${thrPct}%` }}
                          title={`Validation-tuned threshold: ${thrPct}%`}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>

            {/* Signal Quality Details */}
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm space-y-2.5 text-xs">
              <h3 className="text-sm font-semibold text-slate-800">Signal Quality &amp; Preprocessing</h3>
              <div className="flex justify-between py-1 border-b border-slate-100">
                <span className="text-slate-500">Overall SQI</span>
                <span className="font-mono font-semibold">{sqi?.overall_score} ({sqi?.status})</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-100">
                <span className="text-slate-500">Estimated HR</span>
                <span className="font-mono">{sqi?.heart_rate?.estimated_hr_bpm ? `${sqi.heart_rate.estimated_hr_bpm} bpm` : 'Unavailable'}</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-100">
                <span className="text-slate-500">Bad / Flatline Leads</span>
                <span className="font-mono">{sqi?.bad_leads?.length ? sqi.bad_leads.join(', ') : 'None'}</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-100">
                <span className="text-slate-500">Sampling Rate</span>
                <span className="font-mono">{activeResult.raw_sampling_rate_hz} Hz → {activeResult.sampling_rate_hz} Hz</span>
              </div>
              <div className="pt-1">
                <span className="text-slate-500 block mb-1">Steps applied:</span>
                <div className="flex flex-wrap gap-1">
                  {(activeResult.preprocessing?.steps_applied || []).map((st, idx) => (
                    <span key={idx} className="px-1.5 py-0.5 bg-slate-100 text-slate-600 rounded font-mono text-[10px]">
                      {st}
                    </span>
                  ))}
                </div>
              </div>
              {sqi?.warnings?.length > 0 && (
                <div className="mt-2 p-2 bg-amber-50 border border-amber-200 rounded text-[11px] text-amber-800">
                  {sqi.warnings.join(' ')}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Waveform Viewer */}
      {activeSignal && (
        <ECGGridViewer
          rawSignal={activeResult?.raw_signal || activeSignal.signal}
          processedSignal={activeResult?.processed_signal || null}
          samplingRate={activeResult?.sampling_rate_hz || activeSignal.sampling_rate_hz}
          defaultMode={activeResult ? 'processed' : 'raw'}
        />
      )}
    </div>
  )
}
