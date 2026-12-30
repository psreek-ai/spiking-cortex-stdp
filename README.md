# spiking-cortex-stdp

**Zero-Dependency C++17 Biophysical Hodgkin–Huxley Axon Verifier & 1,000-Neuron Spiking Cortical Network (`800 E + 200 I`, `100,000` Synapses, `1–20 ms` Axonal Delays) with Biological STDP Plasticity & Zero-Backprop Polychronous Memory.**

> **[Launch the Live Spiking Cortex & Hodgkin–Huxley Oscilloscope →](https://psreek-ai.github.io/spiking-cortex-stdp/)**  
> *Watch 250 spiking neurons wire themselves via live STDP, inject spatiotemporal spike motifs (Pattern A vs Pattern B), and drive an exact 4-ODE Hodgkin–Huxley squid axon across its Hopf bifurcation.*

---

<p align="center">
  <img src="assets/cortex_dynamics.png" alt="4-panel biophysical Hodgkin-Huxley spike, 1,000-neuron cortical raster, bimodal STDP weight sculpting, and 97.1% zero-backprop polychronous recall" width="800" />
</p>

---

## Verified Biophysical & Cortical Metrics (`cortex_sim.cpp`)

| Experiment | Verified Metric | Scientific Meaning |
| :--- | :--- | :--- |
| **Part A — 4-ODE Hodgkin–Huxley Biophysics** | `V_rest = -65.00 mV` · `AP peak = +39.06 mV` · `undershoot = -76.17 mV` · Refractory blocked at `2 ms`, recovered at `10.5 ms` · Hopf bifurcation at **`I_crit = 6.3 µA/cm²`** (`52.37 Hz` jump) | Exact RK4 sodium/potassium conductance gating (`m, h, n`) verified |
| **Part B — 1,000-Neuron Spiking Cortex** | `800` Excitatory RS + `200` Inhibitory FS · `100,000` synapses · `1–20 ms` axonal conduction delays · Mean firing rate `5.05 Hz` | Emergent beta/gamma LFP rhythm peaking at **`19.0 Hz` (`8.31×` peak-to-mean)** |
| **Biological STDP Weight Sculpting** | `27.7%` depressed (`w < 1`) · `11.7%` potentiated (`w > 9`) | Asymmetric causal LTP/LTD sculpts initially uniform synapses into bimodal pathways |
| **Neuronal Avalanches (MEA `4 ms` bins)** | `1,142` avalanches · MLE power-law exponent **`α = 1.99`** (log-log slope `1.88`, `R² = 0.84`) | Heavy-tailed critical cascade statistics |
| **Zero-Backprop Polychronous Pattern Recall** | Decode accuracy **`45.7%` (pre-STDP chance) → `97.1%` (post-STDP)** · Selective neurons `23 → 95` (`mean |SI| = 0.793`) | Distinct spatiotemporal motifs (Pattern A vs B) learned **purely via unsupervised local STDP** (zero labels, zero backprop!) |

---

## Build & Run

```bash
git clone https://github.com/psreek-ai/spiking-cortex-stdp.git
cd spiking-cortex-stdp
make        # compiles cortex_sim with g++ -O3 -std=c++17
./cortex_sim
```

## License

MIT — see [`LICENSE`](LICENSE).
