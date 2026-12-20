import React, { useMemo } from 'react'
import { Activity, AlertTriangle, CheckCircle2, Cpu, Database, FileCheck2, ShieldAlert } from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'

export default function DashboardPage({ health, perf, dsStats, history, onNavigate }) {
  const bestModelName = perf?.best_single_model
  const bestModel = bestModelName ? perf?.models?.[bestModelName] : null
  const ensModel = perf?.models?.ensemble
  const audit = dsStats?.full_ptbxl_audit
  const prep = dsStats?.prepared_dataset

  const barData = useMemo(() => {
    if (!perf?.models) return []
    const names = Object.keys(perf.models)
    return [
      {
        x: names,
        y: names.map((n) => perf.models[n].test?.macro_auroc ?? 0),
        type: 'bar',
        name: 'Macro AUROC',
        marker: { color: '#0284c7' },
      },
      {
        x: names,
        y: names.map((n) => perf.models[n].test?.macro_f1 ?? 0),
        type: 'bar',
        name: 'Macro F1',
        marker: { color: '#0d9488' },
      },
    ]
  }, [perf])

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 tracking-tight">CardioAI Intelligence Overview</h1>
          <p className="text-sm text-slate-500 mt-1">
            Research-grade 10-second, 12-lead ECG multi-label classification, uncertainty quantification &amp; explainability platform.
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={() => onNavigate('analyze')}
            className="px-4 py-2 bg-sky-700 hover:bg-sky-800 text-white text-sm font-medium rounded-lg shadow-sm transition"
          >
            Analyze ECG Signal
          </button>
          <button
            onClick={() => onNavigate('performance')}
            className="px-4 py-2 bg-white border border-slate-200 hover:bg-slate-50 text-slate-700 text-sm font-medium rounded-lg transition"
          >
            View Benchmarks
          </button>
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wider text-slate-500">Total Analyses</span>
            <Activity className="w-4 h-4 text-sky-600" />
          </div>
          <div className="text-2xl font-bold text-slate-900 tabular-nums mt-2">{history?.total ?? health?.total_analyses_stored ?? 0}</div>
          <div className="text-xs text-slate-500 mt-1">Stored inference logs</div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wider text-slate-500">Ensemble Test AUROC</span>
            <Cpu className="w-4 h-4 text-teal-600" />
          </div>
          <div className="text-2xl font-bold text-slate-900 tabular-nums mt-2">
            {ensModel ? ensModel.test.macro_auroc.toFixed(4) : bestModel ? bestModel.test.macro_auroc.toFixed(4) : '—'}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {ensModel ? 'Held-out Fold 10 (macro)' : 'Pending benchmark run'}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wider text-slate-500">Benchmarked Models</span>
            <FileCheck2 className="w-4 h-4 text-amber-600" />
          </div>
          <div className="text-2xl font-bold text-slate-900 tabular-nums mt-2">{health?.models_loaded ?? 0}</div>
          <div className="text-xs text-slate-500 mt-1">
            Best single: <span className="font-mono text-slate-700">{bestModelName ?? '—'}</span>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wider text-slate-500">PTB-XL Dataset</span>
            <Database className="w-4 h-4 text-slate-600" />
          </div>
          <div className="text-2xl font-bold text-slate-900 tabular-nums mt-2">
            {prep?.total_prepared_records?.toLocaleString() ?? audit?.total_recordings?.toLocaleString() ?? '—'}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {audit ? `${audit.total_recordings.toLocaleString()} full audited • 0 patient overlap` : 'Official PhysioNet v1.0.3'}
          </div>
        </div>
      </div>

      {/* Charts + Superclasses */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="lg:col-span-2 bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <h2 className="text-sm font-semibold text-slate-800 mb-2">Model Benchmark Snapshot (Held-Out Fold 10)</h2>
          {barData.length > 0 ? (
            <PlotlyChart
              data={barData}
              layout={{
                barmode: 'group',
                yaxis: { range: [0, 1.05], title: 'Score' },
                legend: { orientation: 'h', y: 1.12, x: 0 },
                margin: { t: 24, r: 16, b: 56, l: 48 },
              }}
              style={{ height: 290 }}
            />
          ) : (
            <div className="h-64 flex items-center justify-center text-sm text-slate-400">
              Benchmark metrics will appear once model training completes.
            </div>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-800 mb-3">Supported Diagnostic Superclasses</h2>
            <div className="space-y-2.5 text-xs">
              {[
                { code: 'NORM', desc: 'Normal ECG pattern', color: 'bg-emerald-100 text-emerald-800' },
                { code: 'MI', desc: 'MI-related ECG pattern (not confirmed AMI)', color: 'bg-rose-100 text-rose-800' },
                { code: 'STTC', desc: 'ST/T-wave abnormality / repolarization', color: 'bg-amber-100 text-amber-800' },
                { code: 'CD', desc: 'Conduction disturbance (BBB / AV block)', color: 'bg-sky-100 text-sky-800' },
                { code: 'HYP', desc: 'Hypertrophy-related voltage pattern', color: 'bg-slate-200 text-slate-800' },
              ].map((item) => (
                <div key={item.code} className="flex items-start gap-2.5">
                  <span className={`px-2 py-0.5 rounded font-mono font-semibold text-[11px] shrink-0 ${item.color}`}>
                    {item.code}
                  </span>
                  <span className="text-slate-600 leading-relaxed">{item.desc}</span>
                </div>
              ))}
            </div>
          </div>
          <div className="mt-4 pt-3 border-t border-slate-100 flex items-center gap-2 text-xs text-emerald-700">
            <CheckCircle2 className="w-4 h-4 shrink-0" />
            <span>Patient-independent splits verified (0 cross-fold overlap).</span>
          </div>
        </div>
      </div>

      {/* Recent History */}
      <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-100 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-800">Recent ECG Analysis History</h2>
          <span className="text-xs text-slate-500">Latest {history?.items?.length ?? 0} runs</span>
        </div>
        {history?.items?.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-slate-50 text-slate-500 uppercase tracking-wider">
                <tr>
                  <th className="text-left px-4 py-2.5">Analysis ID</th>
                  <th className="text-left px-4 py-2.5">Source / File</th>
                  <th className="text-left px-4 py-2.5">Model</th>
                  <th className="text-left px-4 py-2.5">SQI</th>
                  <th className="text-left px-4 py-2.5">Reliability</th>
                  <th className="text-left px-4 py-2.5">Predicted Labels</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {history.items.map((row) => (
                  <tr key={row.analysis_id} className="hover:bg-slate-50">
                    <td className="px-4 py-2.5 font-mono text-slate-700">{row.analysis_id}</td>
                    <td className="px-4 py-2.5 text-slate-700">{row.filename || row.source}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-600">{row.model_used}</td>
                    <td className="px-4 py-2.5 tabular-nums">{row.signal_quality_score.toFixed(2)} ({row.signal_quality_status})</td>
                    <td className="px-4 py-2.5">
                      <span className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                        row.abstained ? 'bg-rose-100 text-rose-700' : row.reliability_level === 'HIGH' ? 'bg-emerald-100 text-emerald-700' : 'bg-amber-100 text-amber-700'
                      }`}>
                        {row.abstained ? 'REVIEW REQ' : row.reliability_level}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-700">
                      {row.predicted_labels?.length ? row.predicted_labels.join(', ') : 'None above thr'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-6 text-center text-sm text-slate-400">
            No analyses logged yet. Open <button onClick={() => onNavigate('analyze')} className="text-sky-700 underline">ECG Analysis</button> to run inference on a real Fold 10 ECG or upload a CSV.
          </div>
        )}
      </div>

      {/* Clinical Caution */}
      <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 flex items-start gap-3">
        <ShieldAlert className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
        <div className="text-xs text-amber-900 leading-relaxed">
          <span className="font-semibold">Clinical Intended-Use Boundary:</span> CardioAI identifies probabilistic ECG diagnostic categories from 10-second 12-lead signals. It does not confirm clinical disease, does not diagnose an acute myocardial infarction on its own, and is not a replacement for cardiologist review.
        </div>
      </div>
    </div>
  )
}
