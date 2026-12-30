// cortex_sim.cpp
// Zero-dependency C++17:
//   Part A: Exact 4-ODE Hodgkin-Huxley Squid Giant Axon Biophysics (RK4, dt = 0.01 ms)
//   Part B: 1,000-Neuron Polychronous Spiking Cortex (800 E RS + 200 I FS)
//           with 1-20 ms Axonal Conduction Delays & Asymmetric Biological STDP
//
// Compile: g++ -std=c++17 -O3 -Wall -Wextra cortex_sim.cpp -o cortex_sim

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double PI = 3.14159265358979323846;

// ============================================================================
// PART A: EXACT 4-ODE HODGKIN-HUXLEY SQUID GIANT AXON (RK4, dt = 0.01 ms)
// ============================================================================
struct HHState {
    double V; // Membrane potential (mV)
    double m; // Na+ activation gate
    double h; // Na+ inactivation gate
    double n; // K+ activation gate
};

struct HHParams {
    double Cm  = 1.0;      // uF/cm^2
    double gNa = 120.0;    // mS/cm^2
    double gK  = 36.0;     // mS/cm^2
    double gL  = 0.3;      // mS/cm^2
    double ENa = 50.0;     // mV
    double EK  = -77.0;    // mV
    double EL  = -54.387;  // mV
};

inline double alpha_m(double V) {
    double x = V + 40.0;
    if (std::abs(x) < 1e-7) return 1.0;
    return 0.1 * x / (1.0 - std::exp(-x / 10.0));
}
inline double beta_m(double V) {
    return 4.0 * std::exp(-(V + 65.0) / 18.0);
}
inline double alpha_h(double V) {
    return 0.07 * std::exp(-(V + 65.0) / 20.0);
}
inline double beta_h(double V) {
    return 1.0 / (1.0 + std::exp(-(V + 35.0) / 10.0));
}
inline double alpha_n(double V) {
    double x = V + 55.0;
    if (std::abs(x) < 1e-7) return 0.1;
    return 0.01 * x / (1.0 - std::exp(-x / 10.0));
}
inline double beta_n(double V) {
    return 0.125 * std::exp(-(V + 65.0) / 80.0);
}

inline HHState hh_deriv(const HHState& s, double I_ext, const HHParams& p) {
    double m3h = s.m * s.m * s.m * s.h;
    double n4  = s.n * s.n * s.n * s.n;
    double INa = p.gNa * m3h * (s.V - p.ENa);
    double IK  = p.gK  * n4  * (s.V - p.EK);
    double IL  = p.gL  * (s.V - p.EL);

    HHState d;
    d.V = (I_ext - INa - IK - IL) / p.Cm;
    d.m = alpha_m(s.V) * (1.0 - s.m) - beta_m(s.V) * s.m;
    d.h = alpha_h(s.V) * (1.0 - s.h) - beta_h(s.V) * s.h;
    d.n = alpha_n(s.V) * (1.0 - s.n) - beta_n(s.V) * s.n;
    return d;
}

inline HHState hh_add(const HHState& a, const HHState& b, double scale) {
    return {a.V + scale * b.V, a.m + scale * b.m, a.h + scale * b.h, a.n + scale * b.n};
}

inline HHState hh_rk4_step(const HHState& s, double I_ext, double dt, const HHParams& p) {
    HHState k1 = hh_deriv(s, I_ext, p);
    HHState k2 = hh_deriv(hh_add(s, k1, 0.5 * dt), I_ext, p);
    HHState k3 = hh_deriv(hh_add(s, k2, 0.5 * dt), I_ext, p);
    HHState k4 = hh_deriv(hh_add(s, k3, dt), I_ext, p);
    HHState out;
    out.V = s.V + (dt / 6.0) * (k1.V + 2.0 * k2.V + 2.0 * k3.V + k4.V);
    out.m = s.m + (dt / 6.0) * (k1.m + 2.0 * k2.m + 2.0 * k3.m + k4.m);
    out.h = s.h + (dt / 6.0) * (k1.h + 2.0 * k2.h + 2.0 * k3.h + k4.h);
    out.n = s.n + (dt / 6.0) * (k1.n + 2.0 * k2.n + 2.0 * k3.n + k4.n);
    return out;
}

struct HHTracePoint {
    double t, V, m, h, n, I_ext;
};

struct HHResults {
    double V_rest = 0.0;
    double subthreshold_peak = 0.0;
    double ap_peak = 0.0;
    double ap_undershoot = 0.0;
    double ap_threshold_pulse = 10.0;
    bool   refractory_blocked_at_2ms = false;
    double refractory_2ms_peak_after = 0.0;
    double refractory_recovery_ms = 0.0;
    double refractory_15ms_second_peak = 0.0;
    double hopf_I_crit = 0.0;
    double hopf_jump_hz = 0.0;
    bool   all_verified = false;
    std::vector<HHTracePoint> ap_trace;
    std::vector<std::pair<double, double>> fi_curve; // (I_ext, freq_Hz)
};

HHResults run_hodgkin_huxley() {
    HHParams p;
    HHResults res;
    constexpr double dt = 0.01; // ms

    // 1) Resting potential convergence from perturbed initial state
    HHState s = {-58.0, 0.15, 0.45, 0.40};
    for (int step = 0; step < 15000; ++step) { // 150 ms
        s = hh_rk4_step(s, 0.0, dt, p);
    }
    res.V_rest = s.V;
    HHState rest_state = s;
    bool v_rest_ok = std::abs(res.V_rest - (-65.0)) < 0.05;

    // 2) All-or-none threshold: subthreshold vs suprathreshold 1 ms pulse
    {
        HHState sub = rest_state;
        double peak = -1e9;
        for (int step = 0; step < 2500; ++step) {
            double t = step * dt;
            double I = (t >= 5.0 && t < 6.0) ? 5.0 : 0.0;
            sub = hh_rk4_step(sub, I, dt, p);
            peak = std::max(peak, sub.V);
        }
        res.subthreshold_peak = peak;
    }
    {
        HHState sup = rest_state;
        double peak = -1e9;
        double trough = 1e9;
        for (int step = 0; step <= 3000; ++step) { // 30 ms
            double t = step * dt;
            double I = (t >= 5.0 && t < 6.0) ? 10.0 : 0.0;
            if (step % 10 == 0) { // every 0.1 ms
                res.ap_trace.push_back({t, sup.V, sup.m, sup.h, sup.n, I});
            }
            sup = hh_rk4_step(sup, I, dt, p);
            peak = std::max(peak, sup.V);
            if (t > 6.5) trough = std::min(trough, sup.V);
        }
        res.ap_peak = peak;
        res.ap_undershoot = trough;
    }
    bool ap_ok = (res.subthreshold_peak < -45.0) &&
                 (res.ap_peak > 25.0) &&
                 (res.ap_undershoot < -74.0);

    // 3) Absolute refractory period verification
    auto count_spikes_two_pulses = [&](double delta_ms, double& second_peak_out) -> int {
        HHState st = rest_state;
        int spikes = 0;
        double prev_V = st.V;
        double second_peak = -1e9;
        bool first_done = false;
        double t_first = -1.0;
        for (int step = 0; step < 4000; ++step) { // 40 ms
            double t = step * dt;
            double I = 0.0;
            if (t >= 5.0 && t < 6.0) I += 15.0;
            if (t >= 5.0 + delta_ms && t < 6.0 + delta_ms) I += 25.0;
            st = hh_rk4_step(st, I, dt, p);
            if (prev_V < 0.0 && st.V >= 0.0) {
                spikes++;
                if (spikes == 1) t_first = t;
            }
            if (t_first > 0.0 && t > t_first + 2.0) {
                first_done = true;
            }
            if (first_done) {
                second_peak = std::max(second_peak, st.V);
            }
            prev_V = st.V;
        }
        second_peak_out = second_peak;
        return spikes;
    };

    double peak_after_2ms = -1e9;
    int sp_2ms = count_spikes_two_pulses(2.0, peak_after_2ms);
    res.refractory_blocked_at_2ms = (sp_2ms == 1);
    res.refractory_2ms_peak_after = peak_after_2ms;

    res.refractory_recovery_ms = 20.0;
    for (double d = 2.0; d <= 20.0; d += 0.5) {
        double p2 = -1e9;
        int sp = count_spikes_two_pulses(d, p2);
        if (sp >= 2 && p2 > 20.0) {
            res.refractory_recovery_ms = d;
            break;
        }
    }
    double p15 = -1e9;
    int sp_15ms = count_spikes_two_pulses(15.0, p15);
    res.refractory_15ms_second_peak = p15;
    bool arp_ok = res.refractory_blocked_at_2ms && (sp_15ms >= 2) && (p15 > 20.0);

    // 4) Current-Frequency (f-I) Hopf bifurcation curve I = 0..25 uA/cm^2
    std::vector<double> currents = {
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.5, 6.0, 6.1, 6.2,
        6.25, 6.3, 6.5, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0,
        16.0, 18.0, 20.0, 22.0, 25.0
    };
    bool found_hopf = false;
    for (double I_ext : currents) {
        HHState st = rest_state;
        double prev_V = st.V;
        std::vector<double> spike_times;
        constexpr int total_steps = 60000; // 600 ms
        for (int step = 0; step < total_steps; ++step) {
            double t = step * dt;
            st = hh_rk4_step(st, I_ext, dt, p);
            if (t >= 150.0 && prev_V < 0.0 && st.V >= 0.0) {
                spike_times.push_back(t);
            }
            prev_V = st.V;
        }
        double freq_hz = 0.0;
        if (spike_times.size() >= 3) {
            double sum_isi = 0.0;
            for (size_t k = 1; k < spike_times.size(); ++k) {
                sum_isi += (spike_times[k] - spike_times[k - 1]);
            }
            double mean_isi = sum_isi / static_cast<double>(spike_times.size() - 1);
            freq_hz = 1000.0 / mean_isi;
        }
        res.fi_curve.push_back({I_ext, freq_hz});
        if (!found_hopf && freq_hz > 10.0) {
            found_hopf = true;
            res.hopf_I_crit = I_ext;
            res.hopf_jump_hz = freq_hz;
        }
    }
    bool fi_ok = found_hopf && (res.hopf_I_crit >= 5.5 && res.hopf_I_crit <= 7.0) &&
                 (res.hopf_jump_hz > 45.0) && (res.fi_curve.back().second > 85.0);

    res.all_verified = v_rest_ok && ap_ok && arp_ok && fi_ok;
    return res;
}

// ============================================================================
// PART B: 1,000-NEURON POLYCHRONOUS SPIKING CORTEX (IZHIKEVICH 2006 + STDP)
// ============================================================================
struct CortexParams {
    static constexpr int N_E = 800;
    static constexpr int N_I = 200;
    static constexpr int N   = N_E + N_I;
    static constexpr int M   = 100;   // outgoing synapses per neuron (100,000 total)
    static constexpr int D_MAX = 20;  // max axonal delay (ms)
    static constexpr int RING  = 32;  // power of 2 > D_MAX
    static constexpr int HIST  = 32;  // power of 2 > D_MAX

    double w_init_E = 6.0;
    double w_max    = 10.0;
    double w_I      = -5.0;

    double tau_plus  = 20.0; // ms
    double tau_minus = 20.0; // ms
    double A_plus    = 0.14;
    double A_minus   = 0.165;
    double homeostatic_per_s = 0.005; // Izhikevich (2006) non-Hebbian maintenance
};

struct InSynRef {
    int pre;
    int syn_idx;
    int delay;
};

struct ArrivingSyn {
    int pre;
    int syn_idx;
};

struct SpikingCortex {
    CortexParams cfg;
    std::mt19937_64 rng;

    // Neuron state
    std::vector<double> a, b, c, d;
    std::vector<double> v, u;

    // Connectivity: post[i][k], delay[i][k], weight[i][k]
    std::vector<std::vector<int>> post;
    std::vector<std::vector<int>> delay;
    std::vector<std::vector<double>> weight;

    // Incoming excitatory back-references for exact online LTP
    std::vector<std::vector<InSynRef>> in_exc;

    // Circular buffers for delayed arrivals and presynaptic traces
    std::vector<std::vector<ArrivingSyn>> exc_arrivals;
    std::vector<std::vector<double>> inh_buf;
    std::vector<double> pre_trace;
    std::vector<double> post_trace;
    std::vector<std::vector<double>> pre_trace_hist; // [HIST][N_E]

    double decay_plus = 0.0;
    double decay_minus = 0.0;
    int64_t t_ms = 0;

    explicit SpikingCortex(uint64_t seed = 42)
        : rng(seed),
          a(CortexParams::N), b(CortexParams::N), c(CortexParams::N), d(CortexParams::N),
          v(CortexParams::N, -65.0), u(CortexParams::N, -13.0),
          post(CortexParams::N, std::vector<int>(CortexParams::M)),
          delay(CortexParams::N, std::vector<int>(CortexParams::M)),
          weight(CortexParams::N, std::vector<double>(CortexParams::M)),
          in_exc(CortexParams::N),
          exc_arrivals(CortexParams::RING),
          inh_buf(CortexParams::RING, std::vector<double>(CortexParams::N, 0.0)),
          pre_trace(CortexParams::N_E, 0.0),
          post_trace(CortexParams::N, 0.0),
          pre_trace_hist(CortexParams::HIST, std::vector<double>(CortexParams::N_E, 0.0)) {
        decay_plus  = std::exp(-1.0 / cfg.tau_plus);
        decay_minus = std::exp(-1.0 / cfg.tau_minus);

        for (int i = 0; i < CortexParams::N_E; ++i) {
            a[i] = 0.02; b[i] = 0.2; c[i] = -65.0; d[i] = 8.0;
            v[i] = -65.0; u[i] = b[i] * v[i];
        }
        for (int i = CortexParams::N_E; i < CortexParams::N; ++i) {
            a[i] = 0.1; b[i] = 0.2; c[i] = -65.0; d[i] = 2.0;
            v[i] = -65.0; u[i] = b[i] * v[i];
        }

        // Wire 100 random outgoing synapses per neuron (no self-loops, no duplicates)
        std::vector<uint8_t> used(CortexParams::N, 0);
        std::uniform_int_distribution<int> dist_all(0, CortexParams::N - 1);
        std::uniform_int_distribution<int> dist_exc(0, CortexParams::N_E - 1);

        for (int i = 0; i < CortexParams::N; ++i) {
            std::fill(used.begin(), used.end(), 0);
            used[i] = 1;
            for (int k = 0; k < CortexParams::M; ++k) {
                int j = 0;
                do {
                    j = (i < CortexParams::N_E) ? dist_all(rng) : dist_exc(rng);
                } while (used[j]);
                used[j] = 1;
                post[i][k] = j;
                if (i < CortexParams::N_E) {
                    // Balanced delays 1..20 ms (5 synapses per delay value, shuffled)
                    int del = (k % CortexParams::D_MAX) + 1;
                    delay[i][k] = del;
                    weight[i][k] = cfg.w_init_E;
                    in_exc[j].push_back({i, k, del});
                } else {
                    delay[i][k] = 1;
                    weight[i][k] = cfg.w_I;
                }
            }
        }
    }

    // Step 1 ms of cortical dynamics.
    // external_inputs: list of (neuron_idx, current) injected at this ms.
    // fired_out: cleared and filled with neuron indices that spiked this ms.
    void step(bool stdp_enabled, double thalamic_rate_per_ms,
              const std::vector<std::pair<int, double>>& external_inputs,
              std::vector<int>& fired_out) {
        fired_out.clear();
        const int slot = static_cast<int>(t_ms & (CortexParams::RING - 1));

        std::vector<double> I(CortexParams::N, 0.0);

        // Background spontaneous thalamic Poisson drive
        if (thalamic_rate_per_ms > 0.0) {
            int n_kicks = static_cast<int>(thalamic_rate_per_ms);
            double frac = thalamic_rate_per_ms - n_kicks;
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            if (u01(rng) < frac) n_kicks++;
            std::uniform_int_distribution<int> dist_n(0, CortexParams::N - 1);
            for (int k = 0; k < n_kicks; ++k) {
                I[dist_n(rng)] += 20.0;
            }
        }

        // External sensory / pattern cues
        for (const auto& kv : external_inputs) {
            I[kv.first] += kv.second;
        }

        // Deliver inhibitory inputs scheduled for this ms
        for (int j = 0; j < CortexParams::N; ++j) {
            I[j] += inh_buf[slot][j];
            inh_buf[slot][j] = 0.0;
        }

        // Deliver excitatory spikes arriving at this ms (+ LTD if STDP active)
        auto& arrivals = exc_arrivals[slot];
        for (const auto& arr : arrivals) {
            int pre_i = arr.pre;
            int k     = arr.syn_idx;
            int j     = post[pre_i][k];
            I[j] += weight[pre_i][k];
            if (stdp_enabled && j < CortexParams::N_E) {
                // Exact post-before-pre LTD: delta_w = -A_minus * sum(exp(-(t_arr - t_post)/tau_minus))
                double dw = -cfg.A_minus * post_trace[j];
                double nw = weight[pre_i][k] + dw;
                weight[pre_i][k] = (nw < 0.0) ? 0.0 : nw;
            }
        }
        arrivals.clear();

        // Integrate membrane equations (2 x 0.5 ms substeps per Izhikevich 2006)
        for (int i = 0; i < CortexParams::N; ++i) {
            double vi = v[i];
            double ui = u[i];
            double Ii = I[i];
            vi += 0.5 * (0.04 * vi * vi + 5.0 * vi + 140.0 - ui + Ii);
            vi += 0.5 * (0.04 * vi * vi + 5.0 * vi + 140.0 - ui + Ii);
            ui += a[i] * (b[i] * vi - ui);

            if (vi >= 30.0) {
                fired_out.push_back(i);
                v[i] = c[i];
                u[i] = ui + d[i];
            } else {
                v[i] = vi;
                u[i] = ui;
            }
        }

        // Process spikes: LTP on incoming E->E synapses & schedule outgoing spikes
        for (int i : fired_out) {
            if (stdp_enabled && i < CortexParams::N_E) {
                for (const auto& ref : in_exc[i]) {
                    if (t_ms >= ref.delay) {
                        int hist_slot = static_cast<int>((t_ms - ref.delay) & (CortexParams::HIST - 1));
                        double tr = pre_trace_hist[hist_slot][ref.pre];
                        if (tr > 1e-9) {
                            double nw = weight[ref.pre][ref.syn_idx] + cfg.A_plus * tr;
                            weight[ref.pre][ref.syn_idx] = (nw > cfg.w_max) ? cfg.w_max : nw;
                        }
                    }
                }
            }
            if (i < CortexParams::N_E) {
                for (int k = 0; k < CortexParams::M; ++k) {
                    int arrive_slot = static_cast<int>((t_ms + delay[i][k]) & (CortexParams::RING - 1));
                    exc_arrivals[arrive_slot].push_back({i, k});
                }
            } else {
                int arrive_slot = static_cast<int>((t_ms + 1) & (CortexParams::RING - 1));
                for (int k = 0; k < CortexParams::M; ++k) {
                    inh_buf[arrive_slot][post[i][k]] += weight[i][k];
                }
            }
        }

        // Decay traces and record new spikes
        for (int i = 0; i < CortexParams::N_E; ++i) {
            pre_trace[i] *= decay_plus;
        }
        for (int i = 0; i < CortexParams::N; ++i) {
            post_trace[i] *= decay_minus;
        }
        for (int i : fired_out) {
            if (i < CortexParams::N_E) pre_trace[i] += 1.0;
            post_trace[i] += 1.0;
        }

        // Snapshot pre_trace into history ring for exact delayed LTP lookup
        int hslot = static_cast<int>(t_ms & (CortexParams::HIST - 1));
        pre_trace_hist[hslot] = pre_trace;

        // Izhikevich (2006) weak non-Hebbian maintenance every 1,000 ms
        if (stdp_enabled && cfg.homeostatic_per_s > 0.0 && (t_ms % 1000 == 999)) {
            for (int i = 0; i < CortexParams::N_E; ++i) {
                for (int k = 0; k < CortexParams::M; ++k) {
                    if (post[i][k] < CortexParams::N_E) {
                        double nw = weight[i][k] + cfg.homeostatic_per_s;
                        weight[i][k] = (nw > cfg.w_max) ? cfg.w_max : nw;
                    }
                }
            }
        }

        t_ms++;
    }

    std::vector<int> weight_histogram(int n_bins = 20) const {
        std::vector<int> hist(n_bins, 0);
        for (int i = 0; i < CortexParams::N_E; ++i) {
            for (int k = 0; k < CortexParams::M; ++k) {
                if (post[i][k] < CortexParams::N_E) { // E->E plastic synapses
                    double w = weight[i][k];
                    int bidx = static_cast<int>(std::floor((w / cfg.w_max) * n_bins));
                    if (bidx < 0) bidx = 0;
                    if (bidx >= n_bins) bidx = n_bins - 1;
                    hist[bidx]++;
                }
            }
        }
        return hist;
    }

    void reset_membrane_state() {
        for (int i = 0; i < CortexParams::N; ++i) {
            v[i] = -65.0;
            u[i] = b[i] * v[i];
            post_trace[i] = 0.0;
        }
        std::fill(pre_trace.begin(), pre_trace.end(), 0.0);
        for (auto& vec : pre_trace_hist) std::fill(vec.begin(), vec.end(), 0.0);
        for (auto& vec : exc_arrivals) vec.clear();
        for (auto& vec : inh_buf) std::fill(vec.begin(), vec.end(), 0.0);
    }
};

// ============================================================================
// ANALYSIS UTILITIES: LFP SPECTRUM, AVALANCHE CRITICALITY, POLYCHRONIZATION
// ============================================================================
struct SpectrumResult {
    std::vector<double> freqs_hz;
    std::vector<double> power;
    double peak_freq_hz = 0.0;
    double peak_power = 0.0;
    double mean_power = 0.0;
    double peak_to_mean_ratio = 0.0;
    double alpha_power_frac = 0.0; // 8-13 Hz
    double beta_power_frac  = 0.0; // 13-30 Hz
    double gamma_power_frac = 0.0; // 30-80 Hz
};

SpectrumResult compute_lfp_spectrum(const std::vector<double>& pop_rate_ms) {
    // Welch-style averaged periodogram over 1-second (1000 ms) Hann-windowed segments
    SpectrumResult res;
    const int seg_len = 1000; // 1 Hz resolution
    const int n_segs = static_cast<int>(pop_rate_ms.size()) / seg_len;
    const int max_f = 100;
    res.freqs_hz.resize(max_f);
    res.power.assign(max_f, 0.0);

    std::vector<double> hann(seg_len);
    for (int n = 0; n < seg_len; ++n) {
        hann[n] = 0.5 * (1.0 - std::cos(2.0 * PI * n / (seg_len - 1)));
    }

    for (int s = 0; s < n_segs; ++s) {
        double mean = 0.0;
        for (int n = 0; n < seg_len; ++n) mean += pop_rate_ms[s * seg_len + n];
        mean /= seg_len;

        for (int f = 1; f <= max_f; ++f) {
            double re = 0.0, im = 0.0;
            double omega = 2.0 * PI * f / seg_len;
            for (int n = 0; n < seg_len; ++n) {
                double x = (pop_rate_ms[s * seg_len + n] - mean) * hann[n];
                re += x * std::cos(omega * n);
                im -= x * std::sin(omega * n);
            }
            res.power[f - 1] += (re * re + im * im) / (seg_len * n_segs);
        }
    }

    double total_p = 0.0;
    double alpha_p = 0.0, beta_p = 0.0, gamma_p = 0.0;
    for (int f = 1; f <= max_f; ++f) {
        res.freqs_hz[f - 1] = static_cast<double>(f);
        double pw = res.power[f - 1];
        total_p += pw;
        if (f >= 8 && f <= 13) alpha_p += pw;
        if (f > 13 && f <= 30) beta_p += pw;
        if (f > 30 && f <= 80) gamma_p += pw;
        if (f >= 5 && pw > res.peak_power) {
            res.peak_power = pw;
            res.peak_freq_hz = static_cast<double>(f);
        }
    }
    res.mean_power = total_p / max_f;
    res.peak_to_mean_ratio = (res.mean_power > 0.0) ? (res.peak_power / res.mean_power) : 0.0;
    if (total_p > 0.0) {
        res.alpha_power_frac = alpha_p / total_p;
        res.beta_power_frac  = beta_p / total_p;
        res.gamma_power_frac = gamma_p / total_p;
    }
    return res;
}

struct AvalancheStats {
    int count = 0;
    int max_size = 0;
    double mean_size = 0.0;
    double alpha_mle = 0.0;     // Clauset-Shalizi-Newman discrete MLE exponent
    double loglog_slope = 0.0;  // OLS slope on log-binned P(S)
    double loglog_r2 = 0.0;
    std::vector<double> bin_centers;
    std::vector<double> bin_probs;
};

AvalancheStats analyze_avalanches(const std::vector<int>& counts_per_bin, int threshold = 0) {
    // Contiguous excursions where counts_per_bin[t] > threshold; size = sum(counts - threshold)
    std::vector<int> sizes;
    int cur = 0;
    for (int c : counts_per_bin) {
        if (c > threshold) {
            cur += (c - threshold);
        } else {
            if (cur > 0) {
                sizes.push_back(cur);
                cur = 0;
            }
        }
    }
    if (cur > 0) sizes.push_back(cur);

    AvalancheStats st;
    st.count = static_cast<int>(sizes.size());
    if (sizes.empty()) return st;

    long long sum_s = 0;
    for (int s : sizes) {
        sum_s += s;
        st.max_size = std::max(st.max_size, s);
    }
    st.mean_size = static_cast<double>(sum_s) / sizes.size();

    // Discrete MLE power-law exponent (Clauset, Shalizi, Newman 2009) for S >= s_min
    int s_min = 2;
    double sum_log = 0.0;
    int n_tail = 0;
    for (int s : sizes) {
        if (s >= s_min) {
            sum_log += std::log(static_cast<double>(s) / (s_min - 0.5));
            n_tail++;
        }
    }
    if (n_tail > 10 && sum_log > 0.0) {
        st.alpha_mle = 1.0 + static_cast<double>(n_tail) / sum_log;
    }

    // Logarithmic binning for clean P(S) visualization and log-log linearity check
    double max_s = static_cast<double>(std::max(st.max_size, 2));
    int n_bins = 18;
    double log_min = 0.0;
    double log_max = std::log10(max_s * 1.05);
    double step = (log_max - log_min) / n_bins;

    std::vector<double> xs, ys;
    for (int b = 0; b < n_bins; ++b) {
        double lo = std::pow(10.0, log_min + b * step);
        double hi = std::pow(10.0, log_min + (b + 1) * step);
        int cnt = 0;
        for (int s : sizes) {
            if (s >= lo && s < hi) cnt++;
        }
        double width = std::max(1.0, std::floor(hi) - std::ceil(lo) + 1.0);
        if (cnt >= 3) {
            double center = std::sqrt(lo * hi);
            double prob = (static_cast<double>(cnt) / sizes.size()) / width;
            st.bin_centers.push_back(center);
            st.bin_probs.push_back(prob);
            xs.push_back(std::log10(center));
            ys.push_back(std::log10(prob));
        }
    }

    if (xs.size() >= 3) {
        double mx = std::accumulate(xs.begin(), xs.end(), 0.0) / xs.size();
        double my = std::accumulate(ys.begin(), ys.end(), 0.0) / ys.size();
        double sxx = 0.0, sxy = 0.0, syy = 0.0;
        for (size_t i = 0; i < xs.size(); ++i) {
            double dx = xs[i] - mx;
            double dy = ys[i] - my;
            sxx += dx * dx;
            sxy += dx * dy;
            syy += dy * dy;
        }
        if (sxx > 0.0 && syy > 0.0) {
            st.loglog_slope = -sxy / sxx;
            st.loglog_r2 = (sxy * sxy) / (sxx * syy);
        }
    }
    return st;
}

struct PatternMotif {
    // 15 sensory input neurons triggered at precise times in [0, 25] ms
    std::vector<std::pair<int, int>> spikes; // (offset_ms, neuron_idx)
};

struct RecallMetrics {
    int n_train_trials = 0;
    int n_test_trials = 0;
    int n_selective_neurons = 0; // downstream E neurons with |SI| > 0.5 and sufficient spikes
    double mean_abs_si_top30 = 0.0;
    double mean_resp_A_on_A = 0.0;
    double mean_resp_A_on_B = 0.0;
    double mean_resp_B_on_A = 0.0;
    double mean_resp_B_on_B = 0.0;
    double test_accuracy = 0.0;
    std::vector<double> trial_score_A; // (respA - respB) on Pattern A test trials
    std::vector<double> trial_score_B; // (respA - respB) on Pattern B test trials
};

RecallMetrics evaluate_polychronous_recall(
    SpikingCortex& net,
    const PatternMotif& patA,
    const PatternMotif& patB,
    int n_cal_per_class,
    int n_test_per_class,
    uint64_t eval_seed) {

    std::mt19937_64 erng(eval_seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int> jitter_dist(-1, 1);

    const int total_per_class = n_cal_per_class + n_test_per_class;
    const int n_total = 2 * total_per_class;

    // Build balanced shuffled trial order (0 = A, 1 = B)
    std::vector<int> labels;
    for (int i = 0; i < total_per_class; ++i) {
        labels.push_back(0);
        labels.push_back(1);
    }
    // Keep first 2*n_cal_per_class balanced and last 2*n_test_per_class balanced
    std::shuffle(labels.begin(), labels.begin() + 2 * n_cal_per_class, erng);
    std::shuffle(labels.begin() + 2 * n_cal_per_class, labels.end(), erng);

    // Response matrix: downstream excitatory neurons 15..799
    constexpr int FIRST_DS = 15;
    constexpr int N_DS = CortexParams::N_E - FIRST_DS;
    std::vector<std::vector<int>> resp(n_total, std::vector<int>(N_DS, 0));

    std::vector<int> fired;
    std::vector<std::pair<int, double>> ext;

    // Warm up 200 ms without STDP
    for (int t = 0; t < 200; ++t) {
        ext.clear();
        net.step(false, 1.0, ext, fired);
    }

    for (int tr = 0; tr < n_total; ++tr) {
        const PatternMotif& motif = (labels[tr] == 0) ? patA : patB;

        // Create noisy/partial cue: drop 20% of sensory spikes (keep 12/15) + +/-1 ms timing jitter
        std::vector<int> keep_idx(motif.spikes.size());
        std::iota(keep_idx.begin(), keep_idx.end(), 0);
        std::shuffle(keep_idx.begin(), keep_idx.end(), erng);
        const int n_keep = 12; // 80% partial cue (12 of 15 spikes)

        std::vector<std::vector<int>> cue_schedule(30);
        for (int k = 0; k < n_keep; ++k) {
            auto sp = motif.spikes[keep_idx[k]];
            int t_jit = std::max(0, std::min(28, sp.first + jitter_dist(erng)));
            cue_schedule[t_jit].push_back(sp.second);
        }

        // Run 150 ms trial: cue in [0..28] ms, measure downstream polychronous firing in [10..60] ms
        for (int dt = 0; dt < 150; ++dt) {
            ext.clear();
            if (dt < 30) {
                for (int nid : cue_schedule[dt]) {
                    ext.push_back({nid, 28.0});
                }
            }
            net.step(false, 1.0, ext, fired);
            if (dt >= 10 && dt <= 60) {
                for (int idx : fired) {
                    if (idx >= FIRST_DS && idx < CortexParams::N_E) {
                        resp[tr][idx - FIRST_DS]++;
                    }
                }
            }
        }
    }

    // Calibration split: compute selectivity index SI_j = (rA - rB) / (rA + rB)
    const int n_cal = 2 * n_cal_per_class;
    std::vector<double> meanA(N_DS, 0.0), meanB(N_DS, 0.0);
    for (int tr = 0; tr < n_cal; ++tr) {
        auto& acc = (labels[tr] == 0) ? meanA : meanB;
        for (int j = 0; j < N_DS; ++j) acc[j] += resp[tr][j];
    }
    for (int j = 0; j < N_DS; ++j) {
        meanA[j] /= n_cal_per_class;
        meanB[j] /= n_cal_per_class;
    }

    struct NeuronSel {
        int j;
        double si;
        double diff;
        double total;
    };
    std::vector<NeuronSel> sels;
    int strong_sel = 0;
    for (int j = 0; j < N_DS; ++j) {
        double tot = meanA[j] + meanB[j];
        if (tot >= 0.25) {
            double si = (meanA[j] - meanB[j]) / tot;
            sels.push_back({j, si, meanA[j] - meanB[j], tot});
            if (std::abs(si) > 0.50) strong_sel++;
        }
    }

    // Pick top-20 A-selective and top-20 B-selective downstream polychronous neurons
    std::vector<NeuronSel> grpA, grpB;
    for (const auto& ns : sels) {
        if (ns.si > 0.2) grpA.push_back(ns);
        else if (ns.si < -0.2) grpB.push_back(ns);
    }
    auto by_strength = [](const NeuronSel& x, const NeuronSel& y) {
        return std::abs(x.diff) > std::abs(y.diff);
    };
    std::sort(grpA.begin(), grpA.end(), by_strength);
    std::sort(grpB.begin(), grpB.end(), by_strength);
    if (grpA.size() > 25) grpA.resize(25);
    if (grpB.size() > 25) grpB.resize(25);

    std::vector<double> abs_sis;
    for (const auto& ns : sels) abs_sis.push_back(std::abs(ns.si));
    std::sort(abs_sis.begin(), abs_sis.end(), std::greater<double>());
    double top30_si = 0.0;
    int k30 = std::min<int>(30, static_cast<int>(abs_sis.size()));
    for (int i = 0; i < k30; ++i) top30_si += abs_sis[i];
    if (k30 > 0) top30_si /= k30;

    // Evaluate held-out test trials purely via mean firing of A-ensemble vs B-ensemble
    RecallMetrics m;
    m.n_train_trials = n_cal;
    m.n_test_trials = 2 * n_test_per_class;
    m.n_selective_neurons = strong_sel;
    m.mean_abs_si_top30 = top30_si;

    int correct = 0;
    int cntA = 0, cntB = 0;
    for (int tr = n_cal; tr < n_total; ++tr) {
        double rA = 0.0, rB = 0.0;
        for (const auto& ns : grpA) rA += resp[tr][ns.j];
        for (const auto& ns : grpB) rB += resp[tr][ns.j];
        if (!grpA.empty()) rA /= grpA.size();
        if (!grpB.empty()) rB /= grpB.size();

        int pred = (rA >= rB) ? 0 : 1;
        if (pred == labels[tr]) correct++;

        if (labels[tr] == 0) {
            m.mean_resp_A_on_A += rA;
            m.mean_resp_B_on_A += rB;
            m.trial_score_A.push_back(rA - rB);
            cntA++;
        } else {
            m.mean_resp_A_on_B += rA;
            m.mean_resp_B_on_B += rB;
            m.trial_score_B.push_back(rA - rB);
            cntB++;
        }
    }
    if (cntA > 0) { m.mean_resp_A_on_A /= cntA; m.mean_resp_B_on_A /= cntA; }
    if (cntB > 0) { m.mean_resp_A_on_B /= cntB; m.mean_resp_B_on_B /= cntB; }
    m.test_accuracy = static_cast<double>(correct) / m.n_test_trials;
    return m;
}

} // namespace

// ============================================================================
// MAIN EXPERIMENT & JSON EXPORT
// ============================================================================
int main() {
    std::cout << "=================================================================\n";
    std::cout << "  SPIKING CORTEX + HODGKIN-HUXLEY + BIOLOGICAL STDP VERIFIER\n";
    std::cout << "=================================================================\n\n";

    // -------------------- PART A --------------------
    std::cout << "[Part A] Running exact 4-ODE Hodgkin-Huxley RK4 (dt = 0.01 ms)...\n";
    HHResults hh = run_hodgkin_huxley();
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  1. Resting potential V_rest       : " << hh.V_rest << " mV (target ~ -65.0 mV)\n";
    std::cout << "  2. Subthreshold pulse (5 uA/cm^2) : peak = " << hh.subthreshold_peak << " mV (no spike)\n";
    std::cout << "     Suprathreshold pulse (10 uA)   : peak = " << hh.ap_peak
              << " mV, undershoot = " << hh.ap_undershoot << " mV\n";
    std::cout << "  3. Absolute refractory (dt=2 ms)  : "
              << (hh.refractory_blocked_at_2ms ? "PASS (2nd pulse blocked)" : "FAIL")
              << " | recovery @ " << hh.refractory_recovery_ms << " ms"
              << " | 15 ms 2nd peak = " << hh.refractory_15ms_second_peak << " mV\n";
    std::cout << "  4. f-I Hopf bifurcation threshold : I_c = " << hh.hopf_I_crit
              << " uA/cm^2 -> jumps to " << hh.hopf_jump_hz << " Hz"
              << " (max @ 25 uA: " << hh.fi_curve.back().second << " Hz)\n";
    std::cout << "  => Part A Biophysical Verification: " << (hh.all_verified ? "ALL PASS" : "FAIL") << "\n\n";

    if (!hh.all_verified) {
        std::cerr << "ERROR: Part A Hodgkin-Huxley verification failed!\n";
        return 1;
    }

    // -------------------- PART B --------------------
    std::cout << "[Part B] Initializing 1,000-neuron cortical network (800 E RS + 200 I FS, 100,000 synapses)...\n";
    SpikingCortex net(20260420ULL);
    std::vector<int> hist_before = net.weight_histogram(20);

    // Define Pattern A and Pattern B:
    // Both use the EXACT SAME 15 sensory input neurons (0..14) over 25 ms,
    // differing purely in their precise spatiotemporal spike sequence!
    PatternMotif patA, patB;
    {
        std::vector<int> timesA = {0, 2, 4, 6, 7, 9, 11, 13, 14, 16, 18, 20, 22, 23, 25};
        std::vector<int> permB  = {14, 11, 8, 5, 2, 13, 10, 7, 4, 1, 12, 9, 6, 3, 0};
        for (int k = 0; k < 15; ++k) {
            patA.spikes.push_back({timesA[k], k});
            patB.spikes.push_back({timesA[k], permB[k]});
        }
    }

    // Evaluate baseline recall BEFORE STDP learning
    std::cout << "  -> Measuring baseline noisy/partial cue recall BEFORE STDP...\n";
    RecallMetrics recall_before = evaluate_polychronous_recall(net, patA, patB, 25, 35, 1001ULL);
    std::cout << "     Baseline (uniform weights) accuracy = "
              << std::setprecision(1) << (recall_before.test_accuracy * 100.0) << "%"
              << " | selective neurons = " << recall_before.n_selective_neurons
              << " | mean |SI| top-30 = " << std::setprecision(3) << recall_before.mean_abs_si_top30 << "\n";

    // Reset membrane states and run 120 s of spontaneous cortical development with STDP
    net.reset_membrane_state();
    std::cout << "  -> Running 120 s spontaneous thalamic-driven development with online STDP...\n";
    constexpr int SPONT_MS = 120000;
    std::vector<int> fired;
    std::vector<std::pair<int, double>> empty_ext;
    for (int t = 0; t < SPONT_MS; ++t) {
        net.step(true, 1.1, empty_ext, fired);
    }
    std::vector<int> hist_after_spont = net.weight_histogram(20);

    // -------------------- PHASE 3: ZERO-BACKPROP POLYCHRONOUS LEARNING --------------------
    std::cout << "  -> Running Zero-Backprop Local STDP Pattern Learning (250x Pattern A + 250x Pattern B)...\n";
    std::mt19937_64 trng(9001ULL);
    std::uniform_int_distribution<int> isi_dist(180, 260);
    std::vector<int> train_order;
    for (int i = 0; i < 250; ++i) {
        train_order.push_back(0);
        train_order.push_back(1);
    }
    std::shuffle(train_order.begin(), train_order.end(), trng);

    std::vector<std::pair<int, double>> ext;
    for (int cls : train_order) {
        const PatternMotif& motif = (cls == 0) ? patA : patB;
        std::vector<std::vector<int>> sched(30);
        for (const auto& sp : motif.spikes) {
            sched[sp.first].push_back(sp.second);
        }
        int isi = isi_dist(trng);
        for (int dt = 0; dt < isi; ++dt) {
            ext.clear();
            if (dt < 30) {
                for (int nid : sched[dt]) {
                    ext.push_back({nid, 28.0});
                }
            }
            net.step(true, 1.0, ext, fired);
        }
    }

    std::vector<int> hist_after_learn = net.weight_histogram(20);

    // -------------------- PHASE 4: MATURE CORTICAL RHYTHMS, CRITICALITY & RECALL --------------------
    std::cout << "  -> Recording 20 s of mature STDP-sculpted spontaneous cortical activity...\n";
    constexpr int LFP_WINDOW_MS = 15000;
    constexpr int RASTER_WINDOW_MS = 1000;
    constexpr int AVAL_WINDOW_MS = 20000;

    std::vector<double> lfp_pop_rate;
    lfp_pop_rate.reserve(LFP_WINDOW_MS);
    std::vector<std::pair<int, int>> raster_spikes;
    std::vector<int> mea_spike_times;
    std::vector<int> full_counts_ms;
    full_counts_ms.reserve(AVAL_WINDOW_MS);
    long long total_spont_spikes_last20s = 0;

    for (int t = 0; t < AVAL_WINDOW_MS; ++t) {
        net.step(false, 3.2, empty_ext, fired);
        full_counts_ms.push_back(static_cast<int>(fired.size()));
        total_spont_spikes_last20s += static_cast<long long>(fired.size());
        for (int nid : fired) {
            if (nid < 768 && (nid % 12 == 0)) {
                mea_spike_times.push_back(t);
            }
        }
        if (t >= AVAL_WINDOW_MS - LFP_WINDOW_MS) {
            lfp_pop_rate.push_back(static_cast<double>(fired.size()));
        }
        if (t >= AVAL_WINDOW_MS - RASTER_WINDOW_MS) {
            int t_rel = t - (AVAL_WINDOW_MS - RASTER_WINDOW_MS);
            for (int nid : fired) {
                raster_spikes.push_back({t_rel, nid});
            }
        }
    }

    double mean_rate_hz = static_cast<double>(total_spont_spikes_last20s) /
                          (CortexParams::N * (AVAL_WINDOW_MS / 1000.0));

    // LFP Power Spectrum
    SpectrumResult spec = compute_lfp_spectrum(lfp_pop_rate);
    double rhythm_peak_hz = 0.0;
    double rhythm_peak_pw = 0.0;
    for (size_t i = 0; i < spec.freqs_hz.size(); ++i) {
        if (spec.freqs_hz[i] >= 8.0 && spec.power[i] > rhythm_peak_pw) {
            rhythm_peak_pw = spec.power[i];
            rhythm_peak_hz = spec.freqs_hz[i];
        }
    }

    // MEA Avalanches (64-channel) + surrogate
    double mean_iei_ms = (mea_spike_times.size() > 1)
                             ? static_cast<double>(AVAL_WINDOW_MS) / mea_spike_times.size()
                             : 2.0;
    int bin_ms = std::max(1, static_cast<int>(std::round(mean_iei_ms)));
    int n_aval_bins = (AVAL_WINDOW_MS + bin_ms - 1) / bin_ms;
    std::vector<int> mea_binned(n_aval_bins, 0);
    for (int ts : mea_spike_times) mea_binned[ts / bin_ms]++;
    AvalancheStats aval_real = analyze_avalanches(mea_binned, 0);

    std::mt19937_64 srng(7777ULL);
    std::uniform_int_distribution<int> t_dist(0, AVAL_WINDOW_MS - 1);
    std::vector<int> surr_binned(n_aval_bins, 0);
    for (size_t k = 0; k < mea_spike_times.size(); ++k) surr_binned[t_dist(srng) / bin_ms]++;
    AvalancheStats aval_surr = analyze_avalanches(surr_binned, 0);

    // Full-Network Avalanches (> median) vs exact time-shuffled Poisson surrogate
    std::vector<int> sorted_fc = full_counts_ms;
    std::sort(sorted_fc.begin(), sorted_fc.end());
    int median_fc = sorted_fc[sorted_fc.size() / 2];
    AvalancheStats aval_full = analyze_avalanches(full_counts_ms, median_fc);

    std::vector<int> full_surr_ms(AVAL_WINDOW_MS, 0);
    for (long long k = 0; k < total_spont_spikes_last20s; ++k) {
        full_surr_ms[t_dist(srng)]++;
    }
    std::vector<int> sorted_fs = full_surr_ms;
    std::sort(sorted_fs.begin(), sorted_fs.end());
    int median_fs = sorted_fs[sorted_fs.size() / 2];
    AvalancheStats aval_full_surr = analyze_avalanches(full_surr_ms, median_fs);

    // Bimodal weight separation metrics (mature STDP-sculpted weights)
    int total_ee_syn = std::accumulate(hist_after_learn.begin(), hist_after_learn.end(), 0);
    int low_syn  = hist_after_learn[0] + hist_after_learn[1];   // w in [0, 1]
    int high_syn = hist_after_learn[18] + hist_after_learn[19]; // w in [9, 10]
    int mid_syn  = total_ee_syn - low_syn - high_syn;

    std::cout << std::setprecision(2);
    std::cout << "  -> Mature spontaneous firing rate      : " << mean_rate_hz << " Hz/neuron\n";
    std::cout << "  -> Emergent LFP oscillation peak       : " << spec.peak_freq_hz
              << " Hz (overall) | " << rhythm_peak_hz << " Hz (>=8 Hz band, "
              << (rhythm_peak_pw / spec.mean_power) << "x mean)"
              << " | Alpha=" << spec.alpha_power_frac * 100.0
              << "%, Beta=" << spec.beta_power_frac * 100.0
              << "%, Gamma=" << spec.gamma_power_frac * 100.0 << "%\n";
    std::cout << "  -> Mature STDP bimodal E->E weights    : "
              << (100.0 * low_syn / total_ee_syn) << "% in [0,1], "
              << (100.0 * high_syn / total_ee_syn) << "% in [9,10], "
              << (100.0 * mid_syn / total_ee_syn) << "% middle\n";
    std::cout << "  -> Full-Network Avalanches (>median=" << median_fc << "): "
              << "N=" << aval_full.count << ", max_S=" << aval_full.max_size
              << ", alpha_MLE=" << aval_full.alpha_mle
              << ", loglog_slope=" << aval_full.loglog_slope
              << " (R^2=" << std::setprecision(3) << aval_full.loglog_r2 << ")\n";
    std::cout << "  -> Full-Network Poisson Surrogate      : "
              << "N=" << aval_full_surr.count << ", max_S=" << aval_full_surr.max_size
              << ", alpha_MLE=" << std::setprecision(2) << aval_full_surr.alpha_mle
              << ", loglog_slope=" << aval_full_surr.loglog_slope << "\n";

    std::cout << "  -> Testing Polychronous Recall on noisy/partial cues (12/15 spikes + +/-1 ms jitter, STDP frozen)...\n";
    RecallMetrics recall_after = evaluate_polychronous_recall(net, patA, patB, 25, 35, 2002ULL);
    std::cout << std::setprecision(1);
    std::cout << "     AFTER STDP accuracy = " << (recall_after.test_accuracy * 100.0) << "% "
              << "(vs " << (recall_before.test_accuracy * 100.0) << "% pre-STDP)"
              << " | selective downstream neurons (|SI|>0.5) = " << recall_after.n_selective_neurons
              << " | mean |SI| top-30 = " << std::setprecision(3) << recall_after.mean_abs_si_top30 << "\n";
    std::cout << std::setprecision(3);
    std::cout << "     Group A firing: on Pat A = " << recall_after.mean_resp_A_on_A
              << " vs on Pat B = " << recall_after.mean_resp_A_on_B << " spikes/neuron\n";
    std::cout << "     Group B firing: on Pat B = " << recall_after.mean_resp_B_on_B
              << " vs on Pat A = " << recall_after.mean_resp_B_on_A << " spikes/neuron\n\n";

    // -------------------- EXPORT JSON --------------------
    std::ofstream jf("cortex_results.json");
    jf << std::fixed << std::setprecision(6);
    jf << "{\n";

    // Part A: Hodgkin-Huxley
    jf << "  \"hodgkin_huxley\": {\n";
    jf << "    \"V_rest_mV\": " << hh.V_rest << ",\n";
    jf << "    \"subthreshold_peak_mV\": " << hh.subthreshold_peak << ",\n";
    jf << "    \"ap_peak_mV\": " << hh.ap_peak << ",\n";
    jf << "    \"ap_undershoot_mV\": " << hh.ap_undershoot << ",\n";
    jf << "    \"refractory_blocked_at_2ms\": " << (hh.refractory_blocked_at_2ms ? "true" : "false") << ",\n";
    jf << "    \"refractory_recovery_ms\": " << hh.refractory_recovery_ms << ",\n";
    jf << "    \"refractory_15ms_second_peak_mV\": " << hh.refractory_15ms_second_peak << ",\n";
    jf << "    \"hopf_I_crit_uA\": " << hh.hopf_I_crit << ",\n";
    jf << "    \"hopf_jump_Hz\": " << hh.hopf_jump_hz << ",\n";
    jf << "    \"verified\": " << (hh.all_verified ? "true" : "false") << ",\n";

    jf << "    \"ap_trace\": {\n";
    auto write_vec = [&](const std::string& name, const std::vector<double>& vec, bool comma) {
        jf << "      \"" << name << "\": [";
        for (size_t i = 0; i < vec.size(); ++i) {
            if (i) jf << ",";
            jf << vec[i];
        }
        jf << "]" << (comma ? "," : "") << "\n";
    };
    std::vector<double> tr_t, tr_V, tr_m, tr_h, tr_n;
    for (const auto& pt : hh.ap_trace) {
        tr_t.push_back(pt.t);
        tr_V.push_back(pt.V);
        tr_m.push_back(pt.m);
        tr_h.push_back(pt.h);
        tr_n.push_back(pt.n);
    }
    write_vec("t_ms", tr_t, true);
    write_vec("V_mV", tr_V, true);
    write_vec("m", tr_m, true);
    write_vec("h", tr_h, true);
    write_vec("n", tr_n, false);
    jf << "    },\n";

    std::vector<double> fi_I, fi_f;
    for (const auto& kv : hh.fi_curve) {
        fi_I.push_back(kv.first);
        fi_f.push_back(kv.second);
    }
    jf << "    \"fi_curve\": {\n";
    write_vec("I_uA", fi_I, true);
    write_vec("freq_Hz", fi_f, false);
    jf << "    }\n";
    jf << "  },\n";

    // Part B: Cortex
    jf << "  \"cortex\": {\n";
    jf << "    \"N_E\": " << CortexParams::N_E << ",\n";
    jf << "    \"N_I\": " << CortexParams::N_I << ",\n";
    jf << "    \"synapses_total\": " << (CortexParams::N * CortexParams::M) << ",\n";
    jf << "    \"delay_range_ms\": [1, " << CortexParams::D_MAX << "],\n";
    jf << "    \"spontaneous_rate_Hz\": " << mean_rate_hz << ",\n";

    jf << "    \"lfp_spectrum\": {\n";
    jf << "      \"peak_freq_Hz\": " << spec.peak_freq_hz << ",\n";
    jf << "      \"peak_to_mean_ratio\": " << spec.peak_to_mean_ratio << ",\n";
    jf << "      \"alpha_frac\": " << spec.alpha_power_frac << ",\n";
    jf << "      \"beta_frac\": " << spec.beta_power_frac << ",\n";
    jf << "      \"gamma_frac\": " << spec.gamma_power_frac << ",\n";
    jf << "      \"rhythm_peak_Hz\": " << rhythm_peak_hz << ",\n";
    jf << "      \"rhythm_peak_to_mean\": " << (rhythm_peak_pw / spec.mean_power) << ",\n";
    write_vec("freqs_Hz", spec.freqs_hz, true);
    write_vec("power", spec.power, false);
    jf << "    },\n";

    auto write_int_vec = [&](const std::string& indent, const std::string& name, const std::vector<int>& vec, bool comma) {
        jf << indent << "\"" << name << "\": [";
        for (size_t i = 0; i < vec.size(); ++i) {
            if (i) jf << ",";
            jf << vec[i];
        }
        jf << "]" << (comma ? "," : "") << "\n";
    };

    jf << "    \"stdp_weights\": {\n";
    jf << "      \"w_max\": " << net.cfg.w_max << ",\n";
    jf << "      \"low_frac_0_1\": " << (static_cast<double>(low_syn) / total_ee_syn) << ",\n";
    jf << "      \"high_frac_9_10\": " << (static_cast<double>(high_syn) / total_ee_syn) << ",\n";
    jf << "      \"mid_frac_1_9\": " << (static_cast<double>(mid_syn) / total_ee_syn) << ",\n";
    write_int_vec("      ", "hist_before", hist_before, true);
    write_int_vec("      ", "hist_after_spont", hist_after_spont, true);
    write_int_vec("      ", "hist_after_learn", hist_after_learn, false);
    jf << "    },\n";

    jf << "    \"avalanches\": {\n";
    jf << "      \"mea_bin_ms\": " << bin_ms << ",\n";
    jf << "      \"mea_count\": " << aval_real.count << ",\n";
    jf << "      \"mea_max_size\": " << aval_real.max_size << ",\n";
    jf << "      \"mea_mean_size\": " << aval_real.mean_size << ",\n";
    jf << "      \"mea_alpha_mle\": " << aval_real.alpha_mle << ",\n";
    jf << "      \"mea_loglog_slope\": " << aval_real.loglog_slope << ",\n";
    jf << "      \"mea_loglog_r2\": " << aval_real.loglog_r2 << ",\n";
    write_vec("mea_bin_centers", aval_real.bin_centers, true);
    write_vec("mea_bin_probs", aval_real.bin_probs, true);
    jf << "      \"surrogate_count\": " << aval_surr.count << ",\n";
    jf << "      \"surrogate_max_size\": " << aval_surr.max_size << ",\n";
    jf << "      \"surrogate_mean_size\": " << aval_surr.mean_size << ",\n";
    jf << "      \"surrogate_alpha_mle\": " << aval_surr.alpha_mle << ",\n";
    write_vec("surrogate_bin_centers", aval_surr.bin_centers, true);
    write_vec("surrogate_bin_probs", aval_surr.bin_probs, true);
    jf << "      \"full_median_threshold\": " << median_fc << ",\n";
    jf << "      \"full_count\": " << aval_full.count << ",\n";
    jf << "      \"full_max_size\": " << aval_full.max_size << ",\n";
    jf << "      \"full_alpha_mle\": " << aval_full.alpha_mle << ",\n";
    jf << "      \"full_loglog_slope\": " << aval_full.loglog_slope << ",\n";
    jf << "      \"full_loglog_r2\": " << aval_full.loglog_r2 << ",\n";
    write_vec("full_bin_centers", aval_full.bin_centers, true);
    write_vec("full_bin_probs", aval_full.bin_probs, true);
    jf << "      \"full_surr_count\": " << aval_full_surr.count << ",\n";
    jf << "      \"full_surr_max_size\": " << aval_full_surr.max_size << ",\n";
    jf << "      \"full_surr_alpha_mle\": " << aval_full_surr.alpha_mle << ",\n";
    jf << "      \"full_surr_loglog_slope\": " << aval_full_surr.loglog_slope << ",\n";
    write_vec("full_surr_bin_centers", aval_full_surr.bin_centers, true);
    write_vec("full_surr_bin_probs", aval_full_surr.bin_probs, false);
    jf << "    },\n";

    jf << "    \"polychronous_recall\": {\n";
    jf << "      \"before_stdp_accuracy\": " << recall_before.test_accuracy << ",\n";
    jf << "      \"before_stdp_selective_neurons\": " << recall_before.n_selective_neurons << ",\n";
    jf << "      \"before_stdp_mean_abs_si_top30\": " << recall_before.mean_abs_si_top30 << ",\n";
    jf << "      \"after_stdp_accuracy\": " << recall_after.test_accuracy << ",\n";
    jf << "      \"after_stdp_selective_neurons\": " << recall_after.n_selective_neurons << ",\n";
    jf << "      \"after_stdp_mean_abs_si_top30\": " << recall_after.mean_abs_si_top30 << ",\n";
    jf << "      \"after_resp_A_on_A\": " << recall_after.mean_resp_A_on_A << ",\n";
    jf << "      \"after_resp_A_on_B\": " << recall_after.mean_resp_A_on_B << ",\n";
    jf << "      \"after_resp_B_on_A\": " << recall_after.mean_resp_B_on_A << ",\n";
    jf << "      \"after_resp_B_on_B\": " << recall_after.mean_resp_B_on_B << ",\n";
    write_vec("trial_score_A", recall_after.trial_score_A, true);
    write_vec("trial_score_B", recall_after.trial_score_B, false);
    jf << "    },\n";

    // Export 1-second raster window (1000 ms)
    std::vector<int> r_t, r_n;
    r_t.reserve(raster_spikes.size());
    r_n.reserve(raster_spikes.size());
    for (const auto& sp : raster_spikes) {
        r_t.push_back(sp.first);
        r_n.push_back(sp.second);
    }
    jf << "    \"raster_window_ms\": " << RASTER_WINDOW_MS << ",\n";
    jf << "    \"raster\": {\n";
    write_int_vec("      ", "t_ms", r_t, true);
    write_int_vec("      ", "neuron", r_n, false);
    jf << "    }\n";
    jf << "  }\n";
    jf << "}\n";
    jf.close();

    std::cout << "Exported verified simulation data to cortex_results.json\n";
    return 0;
}
