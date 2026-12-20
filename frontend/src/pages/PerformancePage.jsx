import React, { useMemo, useState } from 'react'
import PlotlyChart from '../components/PlotlyChart'

export default function PerformancePage({ perf }) {
  const modelNames = useMemo(() => (perf?.models ? Object.keys(perf.models) : []), [perf])
  const [selected, setSelected] = useState('ensemble')

  const activeName = perf?.models?.[selected] ? selected : modelNames[0]
  const active = activeName ? perf?.models?.[activeName] : null

  const rocData = useMemo(() => {
    if (!active?.test_roc_curves) return []
    const traces = Object.entries(active.test_roc_curves).map(([cls, c]) => ({
      x: c.fpr,
      y: c.tpr,
      type: 'scatter',
      mode: 'lines',
      name: `${cls} (AUC ${(active.test.per_class[cls]?.auroc ?? 0).toFixed(3)})`,
      line: { width: 2.2 },
    }))
    traces.push({
      x: [0, 1],
      y: [0, 1],
      type: 'scatter',
      mode: 'lines',
      name: 'Chance',
      line: { color: '#94a3b8', dash: 'dash', width: 1.2 },
    })
    return traces
  }, [active])

  const prData = useMemo(() => {
    if (!active?.test_pr_curves) return []
    return Object.entries(active.test_pr_curves).map(([cls, c]) => ({
      x: c.recall,
      y: c.precision,
      type: 'scatter',
      mode: 'lines',
      name: `${cls} (AP ${(active.test.per_class[cls]?.auprc ?? 0).toFixed(3)})`,
      line: { width: 2.2 },
    }))
  }, [active])

  const reliabilityData = useMemo(() => {
    const bins = (active?.test?.calibration?.reliability_bins || []).filter((b) => b.count > 0)
    if (!bins.length) return []
    return [
      {
        x: [0, 1], y: [0, 1], type: 'scatter', mode: 'lines',
        name: 'Perfect', line: { color: '#94a3b8', dash: 'dash', width: 1.2 },
      },
      {
        x: bins.map((b) => b.mean_conf),
        y: bins.map((b) => b.accuracy),
        type: 'scatter', mode: 'lines+markers',
        name: `ECE = ${active.test.ece.toFixed(4)}`,
        line: { color: '#0284c7', width: 2.2 },
      },
    ]
  }, [active])

  const trainCurveData = useMemo(() => {
    if (!perf?.models) return []
    return Object.entries(perf.models)
      .filter(([, m]) => Array.isArray(m.history) && m.history.length > 0)
      .map(([name, m]) => ({
        x: m.history.map((h) => h.epoch),
        y: m.history.map((h) => h.val_macro_auroc),
        type: 'scatter',
        mode: 'lines+markers',
        name,
        line: { width: 1.8 },
        marker: { size: 4 },
      }))
  }, [perf])

  if (!perf?.models) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-10 text-center text-sm text-slate-500">
        No benchmark results loaded yet. Execute <code className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">python -m src.training.run_benchmarks</code> to generate real metrics.
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 tracking-tight">Model Performance &amp; Calibration</h1>
          <p className="text-sm text-slate-500 mt-1">
            Held-out PTB-XL Fold 10 evaluation ({perf.dataset_splits.test} test recordings, 0 patient overlap). Thresholds tuned strictly on Fold 9.
          </p>
        </div>
        <select
          value={activeName}
          onChange={(e) => setSelected(e.target.value)}
          className="text-sm font-medium border border-slate-200 rounded-lg px-3 py-2 bg-white shadow-sm"
        >
          {modelNames.map((n) => (
            <option key={n} value={n}>{n}</option>
          ))}
        </select>
      </div>

      {/* Comparison Table */}
      <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-100">
          <h2 className="text-sm font-semibold text-slate-800">Full Architecture Benchmark (with 95% Bootstrap CIs)</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="bg-slate-50 text-slate-500 uppercase tracking-wider">
              <tr>
                <th className="text-left px-4 py-2.5">Model</th>
                <th className="text-right px-3 py-2.5">Val AUROC</th>
                <th className="text-right px-3 py-2.5">Test Macro AUROC [95% CI]</th>
                <th className="text-right px-3 py-2.5">Micro AUROC</th>
                <th className="text-right px-3 py-2.5">Macro AUPRC</th>
                <th className="text-right px-3 py-2.5">Macro F1</th>
                <th className="text-right px-3 py-2.5">Brier</th>
                <th className="text-right px-3 py-2.5">ECE</th>
                <th className="text-right px-3 py-2.5">Params</th>
                <th className="text-right px-4 py-2.5">CPU ms/ECG</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {modelNames.map((name) => {
                const m = perf.models[name]
                const ci = m.bootstrap_ci_95?.macro_auroc
                return (
                  <tr
                    key={name}
                    onClick={() => setSelected(name)}
                    className={`cursor-pointer transition ${
                      name === activeName ? 'bg-sky-50/80' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="px-4 py-2.5 font-mono font-semibold text-slate-900">
                      {name}
                      {name === perf.best_single_model && (
                        <span className="ml-1.5 text-[10px] font-sans font-semibold px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-700">best</span>
                      )}
                    </td>
                    <td className="text-right px-3 py-2.5">{m.val.macro_auroc.toFixed(4)}</td>
                    <td className="text-right px-3 py-2.5 font-semibold text-sky-800">
                      {m.test.macro_auroc.toFixed(4)}
                      {ci && <span className="text-slate-400 font-normal ml-1">[{ci.ci_low.toFixed(3)}, {ci.ci_high.toFixed(3)}]</span>}
                    </td>
                    <td className="text-right px-3 py-2.5">{m.test.micro_auroc.toFixed(4)}</td>
                    <td className="text-right px-3 py-2.5">{m.test.macro_auprc.toFixed(4)}</td>
                    <td className="text-right px-3 py-2.5">{m.test.macro_f1.toFixed(4)}</td>
                    <td className="text-right px-3 py-2.5">{m.test.brier_score.toFixed(4)}</td>
                    <td className="text-right px-3 py-2.5">{m.test.ece.toFixed(4)}</td>
                    <td className="text-right px-3 py-2.5 text-slate-500">{m.num_parameters?.toLocaleString() ?? '—'}</td>
                    <td className="text-right px-4 py-2.5 text-slate-500">{m.cpu_latency_ms_per_ecg ?? '—'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* ROC & PR */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">ROC Curves — {activeName}</h3>
          <PlotlyChart
            data={rocData}
            layout={{ xaxis: { title: 'FPR (1 − Specificity)' }, yaxis: { title: 'TPR (Sensitivity)' }, legend: { x: 0.55, y: 0.05 }, margin: { t: 18, r: 16, b: 40, l: 48 } }}
            style={{ height: 320 }}
          />
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">Precision–Recall Curves — {activeName}</h3>
          <PlotlyChart
            data={prData}
            layout={{ xaxis: { title: 'Recall' }, yaxis: { title: 'Precision', range: [0, 1.05] }, legend: { x: 0.02, y: 0.05 }, margin: { t: 18, r: 16, b: 40, l: 48 } }}
            style={{ height: 320 }}
          />
        </div>
      </div>

      {/* Per-class confusion matrix & metrics */}
      {active && (
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">Per-Class Test Breakdown &amp; Confusion Matrices — {activeName}</h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            {Object.entries(active.test.per_class).map(([cls, m]) => (
              <div key={cls} className="border border-slate-200 rounded-lg p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-mono font-bold text-slate-900">{cls}</span>
                  <span className="text-[11px] font-mono text-slate-500">thr {m.threshold}</span>
                </div>
                <div className="grid grid-cols-2 gap-1 text-center text-[11px] font-mono">
                  <div className="bg-slate-100 rounded p-1.5"><div className="text-[9px] text-slate-500">TN</div><b>{m.confusion_matrix.tn}</b></div>
                  <div className="bg-rose-50 rounded p-1.5"><div className="text-[9px] text-rose-500">FP</div><b>{m.confusion_matrix.fp}</b></div>
                  <div className="bg-amber-50 rounded p-1.5"><div className="text-[9px] text-amber-600">FN</div><b>{m.confusion_matrix.fn}</b></div>
                  <div className="bg-emerald-50 rounded p-1.5"><div className="text-[9px] text-emerald-600">TP</div><b>{m.confusion_matrix.tp}</b></div>
                </div>
                <div className="text-[11px] text-slate-600 space-y-0.5 tabular-nums">
                  <div className="flex justify-between"><span>AUROC</span><b>{m.auroc?.toFixed(3)}</b></div>
                  <div className="flex justify-between"><span>F1</span><b>{m.f1.toFixed(3)}</b></div>
                  <div className="flex justify-between"><span>Sens / Spec</span><b>{m.recall_sensitivity.toFixed(2)} / {m.specificity.toFixed(2)}</b></div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Calibration & Training curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">Reliability Diagram — {activeName}</h3>
          <PlotlyChart
            data={reliabilityData}
            layout={{ xaxis: { title: 'Mean Predicted Probability', range: [0, 1] }, yaxis: { title: 'Empirical Positive Rate', range: [0, 1] }, legend: { x: 0.02, y: 0.98 }, margin: { t: 18, r: 16, b: 40, l: 48 } }}
            style={{ height: 300 }}
          />
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">Validation Macro AUROC Curves (Fold 9)</h3>
          <PlotlyChart
            data={trainCurveData}
            layout={{ xaxis: { title: 'Epoch' }, yaxis: { title: 'Val Macro AUROC' }, legend: { orientation: 'h', y: 1.16, x: 0 }, margin: { t: 32, r: 16, b: 40, l: 48 } }}
            style={{ height: 300 }}
          />
        </div>
      </div>

      {/* Ablations */}
      {perf.ablations && Object.keys(perf.ablations).length > 0 && (
        <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-100">
            <h2 className="text-sm font-semibold text-slate-800">Experiments 7 &amp; 8: Class-Imbalance Loss &amp; Augmentation Ablations (ResNet1D)</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-slate-50 text-slate-500 uppercase tracking-wider">
                <tr>
                  <th className="text-left px-4 py-2.5">Experiment</th>
                  <th className="text-left px-3 py-2.5">Loss</th>
                  <th className="text-left px-3 py-2.5">Augmentation</th>
                  <th className="text-right px-3 py-2.5">Val AUROC</th>
                  <th className="text-right px-3 py-2.5">Test AUROC</th>
                  <th className="text-right px-3 py-2.5">Test AUPRC</th>
                  <th className="text-right px-3 py-2.5">Test F1</th>
                  <th className="text-right px-4 py-2.5">ECE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {Object.entries(perf.ablations).map(([tag, a]) => (
                  <tr key={tag} className="hover:bg-slate-50">
                    <td className="px-4 py-2.5 font-mono text-slate-900">{tag}</td>
                    <td className="px-3 py-2.5 font-mono">{a.loss}</td>
                    <td className="px-3 py-2.5">{a.augmentation ? 'Enabled' : 'Disabled'}</td>
                    <td className="text-right px-3 py-2.5">{a.val_macro_auroc.toFixed(4)}</td>
                    <td className="text-right px-3 py-2.5 font-semibold">{a.test_macro_auroc.toFixed(4)}</td>
                    <td className="text-right px-3 py-2.5">{a.test_macro_auprc.toFixed(4)}</td>
                    <td className="text-right px-3 py-2.5">{a.test_macro_f1.toFixed(4)}</td>
                    <td className="text-right px-4 py-2.5">{a.test_ece.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
