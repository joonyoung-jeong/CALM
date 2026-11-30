# CALM: UE-Side Mobility Management for Integrated TN-NTN Networks

CALM (Cost-Aware Lightweight Mobility-control) is a UE-side mobility control
layer that runs on top of a network-side RRM in integrated terrestrial and
non-terrestrial networks. In every 250 ms slot, each UE decides whether to
relax measurement, prepare a conditional handover, probe the satellite, fall
back to it, or return to the terrestrial network.

## Two versions

There are two versions in this repo:
- Current version (branch `main`): the same simulator, rewritten for readability and brought closer to the 3GPP specifications the paper cites and real-world setup.
- camera-ready version (tag `mswim2026-camera-ready`): the code that outputs the numbers in the paper.

For readers to reproduce the numbers in the paper, please check out the tag via:

```
git checkout mswim2026-camera-ready
```

The current version gives slightly different numbers. After the camera ready, the channel model (TR 38.901 path loss and O2I loss, TR 38.811 satellite link) and the radio link monitoring (TS 38.331) were corrected against the specifications. With the corrected simulator, the UMa failure probability of the schemes that prepare handovers is 0.91-0.94% (1.2-1.25% in the paper), and CALM (reactive) saves about 40% of the UE control cost against A3-CHO in both UMa and RMa setups (those were 39% and 28% in the paper), at a failure probability within 0.01 percentage points of A3-CHO.

## CALM package layout

```
calm/
  config.py: all parameters are defined as one dataclass
  scenario.py: UE mobility, TR 38.901 and TR 38.811 channels, RLM, handovers are defined
  slow_layer.py: it takes care of network-side RRM, once per slow slot
  fast_layer.py: it takes care of CALM and the baseline policies, UE control cost, and failure outcome
  algorithm1.py: two-timescale loop of Algorithm 1, risk estimator, KPIs are defined
fig2_efficiency_figs.py: for Figure 2 (cost and failure probability per scheme)
fig3_pareto_frontier.py: for Figure 3 (cost-reliability trade-off)
fig4_sensitivity_figs.py: for Figure 4 (sensitivity to the energy weights)
noise_sweep.py: for risk-estimate noise sweep in Section IV-A
deploy_sweep.py: for cell area and UE density sweep in Section IV-B
proactive_regime.py: for high-speed, dense-cell stress test in Section IV-C
```

## Setup and run

```
pip install -r requirements.txt
python fig2_efficiency_figs.py
```

Those were tested with Python 3.12, NumPy 1.26, SciPy 1.11 and Matplotlib 3.6.

The figure scripts save PDF and PNG files to `results/`, and the sweep scripts
print a table.

## License

MIT, see `LICENSE`.
