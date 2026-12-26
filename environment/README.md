original_project_env_pip_freeze.txt: pip freeze of the SageMaker conda environment used for the ORIGINAL submission's runs (unireps-plm-harm).
  Key versions: torch 2.12.1, transformers 4.57.6, scikit-learn 1.7.2, numpy 1.26.4, scipy 1.15.3, pandas 2.3.3, safetensors 0.8.0, accelerate 1.15.0.
  It also lists many unrelated SageMaker/Jupyter packages; only the ML packages matter.
venv_pip_freeze.txt: the .venv (Python 3.10.22) used for the REVISION runs (geometry, stats, baselines, causal, new controls, D5 re-runs).
  Key versions: torch 2.14.1, transformers 4.57.6, scikit-learn 1.7.2, numpy 2.2.6, scipy 1.15.3, pandas 2.3.3, safetensors 0.8.0, accelerate 1.15.0. GPU: NVIDIA A10G, driver 595.91.07, CUDA 13.2.
Differences between the two environments: torch (2.12.1 vs 2.14.1) and numpy (1.26.4 vs 2.2.6). scikit-learn, scipy, pandas and transformers are the same.
mmseqs2: not on PATH in the shell where the freeze was taken; the build used for the revision (clustering, leakage re-run) is commit 6b89b5ca0e0135b6a41fce80add4d17c3f586fb7 (leakage_rederived/mmseqs_version.txt).
