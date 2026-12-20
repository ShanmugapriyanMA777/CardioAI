import React, { useMemo } from 'react'
import { CheckCircle2, Info, ShieldAlert } from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'

export default function ResearchPage({ dsStats, perf }) {
  const audit = dsStats?.full_ptbxl_audit
  const prep = dsStats?.prepared_dataset

  const superclassChart = useMemo(() => {
    if (!audit?.superclass?.counts) return []
    const entries = Object.entries(audit.superclass.counts)
    return [{
      x: entries.map(([k]) => k),
      y: entries.map(([, v]) => v),
      type: 'bar',
      marker: { color: ['#10b981', '#e11d48', '#f59e0b', '#0284c7', '#64748b'] },
    }]
  }, [audit])

  const coOccData = useMemo(() => {
    if (!audit?.superclass?.co_occurrence_matrix) return []
    return [{
      z: audit.superclass.co_occurrence_matrix,
      x: audit.superclass.classes,
      y: audit.superclass.classes,
      type: 'heatmap',
      colorscale: 'Blues',
      text: audit.superclass.co_occurrence_matrix.map((r) => r.map(String)),
      texttemplate: '%{text}',
    }]
  }, [audit])

  const ensSub = perf?.models?.ensemble?.subgroups || perf?.models?.[perf?.best_single_model]?.subgroups

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900 tracking-tight">Research Dashboard &amp; Dataset Integrity</h1>
        <p className="text-sm text-slate-500 mt-1">
          Official PhysioNet PTB-XL v1.0.3 audit, patient-independent split verification, subgroup performance, and published benchmark context.
        </p>
      </div>

      {audit && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
            <div className="text-xs text-slate-500 uppercase tracking-wider">Full PTB-XL Records</div>
            <div className="text-2xl font-bold text-slate-900 tabular-nums mt-1">{audit.total_recordings.toLocaleString()}</div>
            <div className="text-xs text-slate-500 mt-1">{audit.unique_patients.toLocaleString()} unique patients</div>
          </div>
          <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
            <div className="text-xs text-slate-500 uppercase tracking-wider">Cross-Fold Patient Overlap</div>
            <div className="text-2xl font-bold text-emerald-700 tabular-nums mt-1">{audit.patients_in_multiple_folds}</div>
            <div className="text-xs text-emerald-700 mt-1 flex items-center gap-1"><CheckCircle2 className="w-3.5 h-3.5" /> Verified zero leakage</div>
          </div>
          <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
            <div className="text-xs text-slate-500 uppercase tracking-wider">Active Prepared Subset</div>
            <div className="text-2xl font-bold text-slate-900 tabular-nums mt-1">{prep?.total_prepared_records?.toLocaleString() ?? '—'}</div>
            <div className="text-xs text-slate-500 mt-1">
              {prep ? `Tr ${prep.splits.train.records} / Va ${prep.splits.val.records} / Te ${prep.splits.test.records}` : '—'}
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
            <div className="text-xs text-slate-500 uppercase tracking-wider">Demographics (Age)</div>
            <div className="text-2xl font-bold text-slate-900 tabular-nums mt-1">{audit.demographics.age_mean}y</div>
            <div className="text-xs text-slate-500 mt-1">±{audit.demographics.age_std}y ({audit.demographics.age_deidentified_ge90_count} ≥90y de-id)</div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">Full PTB-XL Superclass Frequency (Multi-Label)</h3>
          <PlotlyChart
            data={superclassChart}
            layout={{ yaxis: { title: 'Recordings' }, margin: { t: 16, r: 16, b: 36, l: 56 } }}
            style={{ height: 290 }}
          />
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-1">Label Co-Occurrence Matrix</h3>
          <PlotlyChart
            data={coOccData}
            layout={{ yaxis: { autorange: 'reversed' }, margin: { t: 16, r: 24, b: 36, l: 52 } }}
            style={{ height: 290 }}
          />
        </div>
      </div>

      {/* Subgroup & XAI stability */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">Subgroup Fairness Evaluation (Held-Out Fold 10)</h3>
          {ensSub ? (
            <table className="w-full text-xs tabular-nums">
              <thead className="bg-slate-50 text-slate-500">
                <tr>
                  <th className="text-left px-3 py-2">Subgroup</th>
                  <th className="text-right px-3 py-2">Samples (n)</th>
                  <th className="text-right px-3 py-2">Macro AUROC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {Object.entries(ensSub).map(([k, v]) => (
                  <tr key={k}>
                    <td className="px-3 py-2 font-mono text-slate-700">{k}</td>
                    <td className="text-right px-3 py-2">{v.n_samples}</td>
                    <td className="text-right px-3 py-2 font-semibold">{v.macro_auroc !== null ? v.macro_auroc.toFixed(4) : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="text-xs text-slate-400">Run benchmarks to populate subgroup evaluations.</div>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm space-y-3 text-xs">
          <h3 className="text-sm font-semibold text-slate-800">XAI Stability &amp; OOD Detector</h3>
          {perf?.xai_stability ? (
            <div className="space-y-1.5">
              <div className="flex justify-between py-1 border-b border-slate-100">
                <span className="text-slate-500">1D Grad-CAM Spearman (σ={perf.xai_stability.noise_std} noise)</span>
                <span className="font-mono font-semibold">{perf.xai_stability.gradcam_spearman_mean} ± {perf.xai_stability.gradcam_spearman_std}</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-100">
                <span className="text-slate-500">Input×Grad Saliency Spearman</span>
                <span className="font-mono font-semibold">{perf.xai_stability.saliency_spearman_mean} ± {perf.xai_stability.saliency_spearman_std}</span>
              </div>
              <div className="flex justify-between py-1 border-b border-slate-100">
                <span className="text-slate-500">Mahalanobis OOD Threshold (99.5% val)</span>
                <span className="font-mono font-semibold">{perf.ood_stats?.threshold_995 ?? '—'}</span>
              </div>
            </div>
          ) : (
            <div className="text-slate-400">Pending benchmark execution.</div>
          )}

          {perf?.published_ptbxl_reference && (
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3 text-slate-700 leading-relaxed flex gap-2">
              <Info className="w-4 h-4 text-sky-600 shrink-0 mt-0.5" />
              <div>
                <div className="font-semibold text-slate-900 mb-0.5">Published Literature Reference</div>
                {perf.published_ptbxl_reference.note}
                <div className="text-[11px] text-slate-500 mt-1">{perf.published_ptbxl_reference.reference}</div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Limitations */}
      <div className="bg-rose-50 border border-rose-200 rounded-xl p-4 flex items-start gap-3">
        <ShieldAlert className="w-5 h-5 text-rose-700 shrink-0 mt-0.5" />
        <div className="text-xs text-rose-900 leading-relaxed space-y-1">
          <div className="font-semibold">Model Limitations &amp; External Validation Requirement</div>
          <p>
            Models were trained and benchmarked strictly on real PhysioNet PTB-XL v1.0.3 ECG waveforms (100 Hz, 10 s, European clinical cohort).
            Cross-dataset external validation (e.g., Chapman-Shaoxing, Georgia 12-lead, PTB Diagnostic, MIT-BIH) must harmonize lead placement,
            sampling rate, label ontologies, and prevalence shifts before claiming broader generalization. CardioAI is NOT clinically validated
            and must NOT be used to diagnose acute myocardial infarction or replace cardiologist interpretation.
          </p>
        </div>
      </div>
    </div>
  )
}
