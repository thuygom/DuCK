# Third-Party Open-Source Software, Models, and Data Licenses

The code authored in this repository is released under the [MIT License](LICENSE). No third-party model weights, patient records, or derived MIMIC tables are redistributed in this repository. External software libraries, benchmarks, pretrained models, and credentialed datasets used in the study remain governed by their respective licenses and terms of use listed below.

## 1. Python Dependencies

| Package | Role in Repository | License |
| --- | --- | --- |
| `numpy` | Array operations, bootstrap resampling, scoring | BSD-3-Clause |
| `pandas` | Tabular clinical state and evaluation frame handling | BSD-3-Clause |
| `pyarrow` | Parquet I/O for local benchmark tables | Apache-2.0 |
| `scikit-learn` | AUROC, AUPRC, logistic/GBM evaluation helpers | BSD-3-Clause |
| `scipy` | Statistical utilities (`te_evidence_need.py`) | BSD-3-Clause |
| `duckdb` | Local SQL extraction from MIMIC-IV CSV tables (`extract_state.py`) | MIT |

## 2. External Benchmarks and Pretrained Models (Not Redistributed)

| Resource | Role in Study | License / Terms |
| --- | --- | --- |
| MedMod (`nyuad-cai/MedMod`) | Multimodal clinical benchmark split and task definitions | Apache-2.0 |
| MedFuse (`nyuad-cai/MedFuse`) | Frozen uni-EHR LSTM base predictor architecture/weights (IHM, Pheno) | Upstream repository terms (see citation in manuscript) |
| LAYA | Pretrained non-autoregressive decision model fine-tuned as IHM Trigger | Upstream release terms (Preprints 2026110781) |
| Qwen3.8-27B & Qwen3.8-Flash-Next | Primary and larger-scale same-family LLM resolvers | Apache-2.0 |
| Baichuan-M2-32B | External medical LLM resolver | Apache-2.0 |
| MedGemma 27B & MedGemma 2 (26B-A4B) | External medical LLM resolvers (open weights) | Google Health AI Developer Foundations (HAI-DEF) Terms of Use |

## 3. Credentialed Clinical Datasets (Not Redistributed)

| Dataset | Version | PhysioNet DOI | License |
| --- | --- | --- | --- |
| MIMIC-IV | 3.1 | `10.13026/kpb9-mt58` | PhysioNet Credentialed Health Data License 1.5.0 |
| MIMIC-CXR Database | 2.1.0 | `10.13026/4jqj-jw95` | PhysioNet Credentialed Health Data License 1.5.0 |
| MIMIC-CXR-JPG | 2.1.0 | `10.13026/jsn5-t979` | PhysioNet Credentialed Health Data License 1.5.0 |

Access to all MIMIC resources requires credentialing on PhysioNet, completion of Collaborative Institutional Training Initiative (CITI) Program coursework, and acceptance of the PhysioNet Credentialed Health Data Use Agreement.
