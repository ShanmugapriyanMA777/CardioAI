const API_BASE = import.meta.env.VITE_API_BASE || ''

function getHeaders(extra = {}) {
  const token = localStorage.getItem('cardioai_token')
  const h = { ...extra }
  if (token) h.Authorization = `Bearer ${token}`
  return h
}

async function handleJson(res) {
  const text = await res.text()
  let data = null
  try {
    data = text ? JSON.parse(text) : {}
  } catch {
    throw new Error(text || `HTTP ${res.status}`)
  }
  if (!res.ok) {
    throw new Error(data.detail || `Request failed with HTTP ${res.status}`)
  }
  return data
}

export const api = {
  health: () => fetch(`${API_BASE}/api/health`).then(handleJson),
  models: () => fetch(`${API_BASE}/api/models`).then(handleJson),
  performance: () => fetch(`${API_BASE}/api/model/performance`).then(handleJson),
  datasetStats: () => fetch(`${API_BASE}/api/dataset/stats`).then(handleJson),
  samples: (limit = 20) => fetch(`${API_BASE}/api/samples?limit=${limit}`).then(handleJson),
  sampleById: (ecgId) => fetch(`${API_BASE}/api/samples/${ecgId}`).then(handleJson),
  history: (limit = 20) => fetch(`${API_BASE}/api/ecg/history?limit=${limit}`).then(handleJson),
  resultById: (id) => fetch(`${API_BASE}/api/ecg/results/${id}`).then(handleJson),

  uploadFile: (file, samplingRate) => {
    const fd = new FormData()
    fd.append('file', file)
    if (samplingRate) fd.append('sampling_rate_hz', String(samplingRate))
    return fetch(`${API_BASE}/api/ecg/upload`, {
      method: 'POST',
      headers: getHeaders(),
      body: fd,
    }).then(handleJson)
  },

  preprocess: (payload) =>
    fetch(`${API_BASE}/api/ecg/preprocess`, {
      method: 'POST',
      headers: getHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload),
    }).then(handleJson),

  predict: (payload) =>
    fetch(`${API_BASE}/api/ecg/predict`, {
      method: 'POST',
      headers: getHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload),
    }).then(handleJson),

  explain: (payload) =>
    fetch(`${API_BASE}/api/ecg/explain`, {
      method: 'POST',
      headers: getHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload),
    }).then(handleJson),

  login: (email, password) =>
    fetch(`${API_BASE}/api/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    }).then(handleJson),

  register: (email, password, full_name) =>
    fetch(`${API_BASE}/api/auth/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password, full_name }),
    }).then(handleJson),
}
