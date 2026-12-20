"""Validate 500 Hz resampling, 50 Hz notch filtering & ST-preserving profiles on real PTB-XL data."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.ptbxl import load_wfdb_record
from src.preprocessing import ECGPreprocessor

raw_dir = Path("data/raw/ptb-xl")
hr_files = sorted((raw_dir / "records500").rglob("*.hea"))
print(f"Found {len(hr_files)} real 500 Hz PTB-XL recordings.")
rel = str(hr_files[0].relative_to(raw_dir).with_suffix("")).replace("\\", "/")
sig500, fs500 = load_wfdb_record(raw_dir, rel)
print(f"Loaded {rel}: shape={sig500.shape}, fs={fs500} Hz")

results = {}
for prof in ("diagnostic_standard", "st_preserving", "median_baseline", "wideband"):
    tgt_fs = 100 if prof != "wideband" else 500
    tgt_len = 1000 if prof != "wideband" else 5000
    p = ECGPreprocessor.from_profile(prof, target_sampling_rate=tgt_fs, target_length=tgt_len)
    out, rep = p.transform(sig500, sampling_rate=fs500, return_report=True)
    results[prof] = (out, rep)
    print(
        f"  {prof:20s} | out={out.shape} | notch={rep['notch_applied']} "
        f"| raw_SQI={rep['raw_quality']['overall_score']} | proc_SQI={rep['processed_quality']['overall_score']} "
        f"| steps={rep['steps_applied']}"
    )

fig, axes = plt.subplots(4, 1, figsize=(11, 7.5), sharex=True)
lead_idx = 1  # Lead II
for ax, (prof, (out, rep)) in zip(axes, results.items()):
    fs_o = rep["target_sampling_rate_hz"]
    t = np.arange(out.shape[1]) / fs_o
    m = (t >= 2.0) & (t <= 5.0)
    ax.plot(t[m], out[lead_idx, m], linewidth=1.3, color="#0369a1")
    ax.set_ylabel("z-score")
    ax.set_title(f"{prof} (fs_out={fs_o} Hz, notch_applied={rep['notch_applied']})", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25, color="#e11d48")
axes[-1].set_xlabel("Time (seconds) — Lead II ST/T Zoom")
fig.suptitle(f"Real PTB-XL 500 Hz Preprocessing Profile Comparison ({rel})", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.97])
Path("reports/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("reports/figures/filter_profile_comparison.png", dpi=150)
print("Saved reports/figures/filter_profile_comparison.png")
