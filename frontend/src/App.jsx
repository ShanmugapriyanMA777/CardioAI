import React, { useCallback, useEffect, useState } from 'react'
import { Activity, BarChart3, BookOpen, HeartPulse, LayoutDashboard, LogIn, LogOut, Sparkles, X } from 'lucide-react'
import { api } from './api/client'
import DashboardPage from './pages/DashboardPage'
import ECGAnalysisPage from './pages/ECGAnalysisPage'
import ExplainabilityPage from './pages/ExplainabilityPage'
import PerformancePage from './pages/PerformancePage'
import ResearchPage from './pages/ResearchPage'

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'analyze', label: 'ECG Analysis', icon: Activity },
  { id: 'explain', label: 'Explainable AI', icon: Sparkles },
  { id: 'performance', label: 'Model Performance', icon: BarChart3 },
  { id: 'research', label: 'Research & Data', icon: BookOpen },
]

export default function App() {
  const [page, setPage] = useState('dashboard')
  const [health, setHealth] = useState(null)
  const [modelsInfo, setModelsInfo] = useState(null)
  const [perf, setPerf] = useState(null)
  const [dsStats, setDsStats] = useState(null)
  const [history, setHistory] = useState(null)

  const [activeSignal, setActiveSignal] = useState(null)
  const [activeResult, setActiveResult] = useState(null)

  const [user, setUser] = useState(() => {
    try { return JSON.parse(localStorage.getItem('cardioai_user') || 'null') } catch { return null }
  })
  const [showAuth, setShowAuth] = useState(false)
  const [authEmail, setAuthEmail] = useState('researcher@cardioai.local')
  const [authPass, setAuthPass] = useState('CardioAI2026!')
  const [authErr, setAuthErr] = useState('')

  const refreshHistory = useCallback(() => {
    api.history(15).then(setHistory).catch(() => {})
    api.health().then(setHealth).catch(() => {})
  }, [])

  useEffect(() => {
    api.health().then(setHealth).catch(() => {})
    api.models().then(setModelsInfo).catch(() => {})
    api.performance().then(setPerf).catch(() => {})
    api.datasetStats().then(setDsStats).catch(() => {})
    api.history(15).then(setHistory).catch(() => {})
  }, [])

  async function handleLogin(e) {
    e.preventDefault()
    setAuthErr('')
    try {
      const res = await api.login(authEmail, authPass)
      localStorage.setItem('cardioai_token', res.access_token)
      localStorage.setItem('cardioai_user', JSON.stringify(res.user))
      setUser(res.user)
      setShowAuth(false)
    } catch (err) {
      setAuthErr(err.message)
    }
  }

  function handleLogout() {
    localStorage.removeItem('cardioai_token')
    localStorage.removeItem('cardioai_user')
    setUser(null)
  }

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Sidebar */}
      <aside className="w-60 bg-slate-900 text-slate-100 flex flex-col shrink-0 sticky top-0 h-screen">
        <div className="px-5 py-5 border-b border-slate-800 flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-sky-600 flex items-center justify-center shrink-0">
            <HeartPulse className="w-5 h-5 text-white" />
          </div>
          <div>
            <div className="font-bold text-sm tracking-tight leading-none">CardioAI</div>
            <div className="text-[10px] text-slate-400 mt-1">12-Lead ECG Platform</div>
          </div>
        </div>

        <nav className="flex-1 p-3 space-y-1">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setPage(id)}
              className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-sm font-medium transition ${
                page === id
                  ? 'bg-sky-600 text-white shadow-sm'
                  : 'text-slate-300 hover:bg-slate-800 hover:text-white'
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        <div className="p-4 border-t border-slate-800 space-y-3 text-xs">
          <div className="flex items-center justify-between text-slate-400">
            <span>API Status</span>
            <span className={`inline-flex items-center gap-1.5 font-medium ${health?.status === 'healthy' ? 'text-emerald-400' : 'text-rose-400'}`}>
              <span className={`w-2 h-2 rounded-full ${health?.status === 'healthy' ? 'bg-emerald-400' : 'bg-rose-400'}`} />
              {health?.status === 'healthy' ? 'Online' : 'Offline'}
            </span>
          </div>
          {user ? (
            <div className="flex items-center justify-between">
              <span className="truncate text-slate-300 max-w-[140px]" title={user.email}>{user.full_name}</span>
              <button onClick={handleLogout} className="text-slate-400 hover:text-white" title="Sign out">
                <LogOut className="w-4 h-4" />
              </button>
            </div>
          ) : (
            <button
              onClick={() => setShowAuth(true)}
              className="w-full inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 transition"
            >
              <LogIn className="w-3.5 h-3.5" />
              Sign In (Researcher)
            </button>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 flex flex-col">
        <div className="flex-1 max-w-7xl w-full mx-auto px-6 py-6">
          {page === 'dashboard' && (
            <DashboardPage health={health} perf={perf} dsStats={dsStats} history={history} onNavigate={setPage} />
          )}
          {page === 'analyze' && (
            <ECGAnalysisPage
              modelsInfo={modelsInfo}
              activeSignal={activeSignal}
              setActiveSignal={setActiveSignal}
              activeResult={activeResult}
              setActiveResult={setActiveResult}
              onAnalysisComplete={refreshHistory}
              onNavigate={setPage}
            />
          )}
          {page === 'explain' && (
            <ExplainabilityPage
              modelsInfo={modelsInfo}
              activeSignal={activeSignal}
              activeResult={activeResult}
              onNavigate={setPage}
            />
          )}
          {page === 'performance' && <PerformancePage perf={perf} />}
          {page === 'research' && <ResearchPage dsStats={dsStats} perf={perf} />}
        </div>

        <footer className="border-t border-slate-200 bg-white px-6 py-3 text-[11px] text-slate-500 flex flex-wrap items-center justify-between gap-2">
          <span>
            <strong>Research &amp; Decision-Support Only:</strong> Not a medical device. Does not diagnose acute heart attacks or replace cardiologists.
          </span>
          <span className="font-mono">PTB-XL v1.0.3 • PyTorch • FastAPI • Plotly</span>
        </footer>
      </main>

      {/* Login Modal */}
      {showAuth && (
        <div className="fixed inset-0 bg-slate-900/50 flex items-center justify-center z-50 p-4">
          <div className="bg-white rounded-xl shadow-xl border border-slate-200 w-full max-w-sm p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-bold text-slate-900">Researcher Sign In</h2>
              <button onClick={() => setShowAuth(false)} className="text-slate-400 hover:text-slate-700"><X className="w-4 h-4" /></button>
            </div>
            <form onSubmit={handleLogin} className="space-y-3">
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Email</label>
                <input
                  type="email" value={authEmail} onChange={(e) => setAuthEmail(e.target.value)}
                  className="w-full text-sm border border-slate-200 rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-sky-500"
                  required
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Password</label>
                <input
                  type="password" value={authPass} onChange={(e) => setAuthPass(e.target.value)}
                  className="w-full text-sm border border-slate-200 rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-sky-500"
                  required
                />
              </div>
              {authErr && <div className="text-xs text-rose-600">{authErr}</div>}
              <button type="submit" className="w-full py-2 bg-sky-700 hover:bg-sky-800 text-white text-sm font-medium rounded-lg">
                Sign In
              </button>
              <p className="text-[11px] text-slate-400 text-center">Local demo account pre-filled for verification.</p>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}
