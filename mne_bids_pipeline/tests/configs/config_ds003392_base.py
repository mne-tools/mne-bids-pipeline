"""ds003392: hMT+ Localizer.

See [OpenNeuro](https://openneuro.org/datasets/ds003392) for more information.
"""

bids_root = "~/mne_data/ds003392"
deriv_root = "~/mne_data/derivatives/mne-bids-pipeline/ds003392_base"
ignore_warnings = [
    "Internal Active Shielding data",  # until MNE-BIDS releases a fix for ERM finding
]
subjects = ["01"]

task = "localizer"
# usually a good idea to use True, but we know no bads are detected for this dataset
find_flat_channels_meg = False
find_noisy_channels_meg = False
use_maxwell_filter = True
mf_extra_kws = {"bad_condition": "warning"}
ch_types = ["meg"]

mf_cal_missing = "warn"
mf_ctc_missing = "warn"

l_freq = 1.0
h_freq = 40.0
raw_resample_sfreq = 250
crop_runs = (0, 180)

# Artifact correction.
spatial_filter = "ica"
process_raw_clean = False
ica_algorithm = "jamica"
ica_max_iterations = 1000
# 1e-6 is a good tolerance (default 1e-9 is rarely reached); 1e-5 finds the same ECG
# component here in ~1/3 the iterations, so use it for speed
ica_fit_params = dict(min_dll=1e-5)
ica_l_freq = 1.0
ica_n_components = 0.99

# Epochs
epochs_tmin = -0.2
epochs_tmax = 1.0
baseline = (None, 0)

# Conditions / events to consider when epoching
conditions = ["coherent", "incoherent"]

# Decoding
decode = True
decoding_time_generalization = True
decoding_time_generalization_decim = 4
contrasts = [("incoherent", "coherent")]
decoding_csp = True
decoding_csp_times = []
decoding_csp_freqs = {
    "alpha": (8, 12),
}

# Noise estimation
noise_cov = "emptyroom"

report_image_format = dict(raster="png")
