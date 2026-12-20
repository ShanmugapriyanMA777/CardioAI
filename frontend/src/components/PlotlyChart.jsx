import React, { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

export default function PlotlyChart({ data, layout, config, className = 'w-full h-full', style }) {
  const ref = useRef(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const mergedLayout = {
      autosize: true,
      paper_bgcolor: 'transparent',
      plot_bgcolor: 'transparent',
      font: { family: 'Inter, system-ui, sans-serif', size: 11, color: '#334155' },
      margin: { t: 28, r: 16, b: 36, l: 44 },
      ...layout,
    }
    const mergedConfig = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      ...config,
    }
    Plotly.react(el, data, mergedLayout, mergedConfig)
    const onResize = () => Plotly.Plots.resize(el)
    window.addEventListener('resize', onResize)
    return () => {
      window.removeEventListener('resize', onResize)
    }
  }, [data, layout, config])

  useEffect(() => {
    return () => {
      if (ref.current) {
        try { Plotly.purge(ref.current) } catch { /* ignore */ }
      }
    }
  }, [])

  return <div ref={ref} className={className} style={style} />
}
