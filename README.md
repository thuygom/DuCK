# DuCK: Conflict-Aware Selective Review of Clinical Predictions Using Dual Clinical Knowledge Graphs

![An ostrich with its head in the sand represents keeping the original prediction. An alert mallard represents DuCK reviewing the competing interpretations.](docs/figures/ostrich-and-duck.webp)

At the same ICU prediction time, the **Ostrich control (Native)** keeps the frozen model’s prediction. Its name borrows the operating-system strategy of leaving a deadlock alone. **DuCK** checks selected predictions for findings that support two conflicting clinical interpretations. At those points, a large language model (LLM) reviews the evidence, keeps or revises the prediction, and records its reason.

[System as run](docs/SYSTEM_AS_RUN.md) · [Executable clauses](dkg_task_20261117/clauses/) · [Study registrations](registrations/)

## A deadlock in the record

Consider the study’s 24-hour mortality task (Decomp). High creatinine can indicate acute kidney failure, but it can also be a patient’s chronic baseline. The C3 rule opens this question when high creatinine coincides with a history of chronic kidney disease or dialysis and either renal replacement therapy or low urine output.

![The C3 kidney rule branches into acute kidney failure and chronic baseline. Both readings lead to a lookup of earlier creatinine values and one LLM review.](docs/figures/duck-deadlock.webp)

DuCK looks up the lowest creatinine in the year before admission and the first value during this admission. It passes along each value available by the prediction time. The reviewer sees these alongside the current findings and the native estimate, then returns a 24-hour mortality probability with its reason. The Ostrich control keeps the original probability in either case. [C3 predicate](medmod_three_tasks_20261113/scc_points.py) · [Record lookup](medmod_three_tasks_20261113/scc_en.py) · [Resolver prompt](docs/SYSTEM_AS_RUN.md#duck---decomp)

## Which predictions reach the reviewer?

1. **Select a prediction.** A gate flags predictions from the frozen model by their estimated likelihood of error. Predictions outside the gate keep their native output.
2. **Execute the clauses.** The two knowledge graphs encode what supports a judgment and what defeats that support. In phenotyping (Pheno), clauses that agree can decide a label in code. In Decomp, remaining length of stay (LoS) and in-hospital mortality (IHM), the conditions locate conflicting readings.
3. **Review an open conflict.** One LLM call covers all open conditions at the selected prediction point. Decomp retrieves records specified for the condition. Pheno routes evidence by diagnosis label. LoS and IHM present the competing readings with the existing patient state.

The Test runs used prespecified pairs of mutually rebutting readings. Each pair forms a two-node strongly connected component (SCC). The manuscript also examines how often SCCs arise in the full clause graph in a separate coverage analysis. [Evaluated conditions](docs/SYSTEM_AS_RUN.md#s1-deadlock-conditions-evaluated-on-test) · [Graph analysis](dkg_task_20261117/argue.py)

## Try the kidney example

From the repository root, give the coverage-analysis code an already-open C3 condition. This example uses only Python’s standard library and runs without patient data or a model server.

```bash
PYTHONPATH=dkg_task_20261117 python3 - <<'PY'
from argue import analyse_x

graph = analyse_x({}, "decomp", ["C3_kidney"])
print(graph["deadlocks"])
PY
```

The two clause IDs appear in one component. Their readings are listed in the [deadlock pairs](dkg_task_20261117/deadlock_pairs.json).

```text
[['pattern.C3_kidney.a', 'pattern.C3_kidney.b']]
```

## Explore the study

| If you want to inspect… | Start here |
| --- | --- |
| The exact calls, prompts, answer schemas and decision rules | [System as run](docs/SYSTEM_AS_RUN.md) |
| Clinical state at the cutoff, error ranking and rank-stratified sampling | [State and sampling code](medmod_three_tasks_20261113/) |
| Task-specific clauses, their sources and the coverage analysis | [Dual KG implementation](dkg_task_20261117/) |
| Re-read, Review, All-evidence (Decomp only) and DuCK | [Structured-task runners and scoring](three_arm_20261115/) · [Pheno runner and prompts](prompt_lab_20261115/) |
| Review models and frozen Test designs | [Model comparisons](model_test_20261120/) · [Registrations, manifests and label-opening records](registrations/) |

To rebuild the execution guide from the released files, run these commands in a Python 3.10+ environment.

```bash
python3 -m pip install numpy pandas pyarrow scikit-learn scipy duckdb
python3 docs/make_docs.py
```

## Run a review with credentialed inputs

The public release contains the Stage 2--4 DuCK code, executable clinical clauses, prompts, scoring scripts, model wrappers (all five review models including MedGemma 2), and study registrations. For inference, supply the prepared benchmark tables with the native probabilities and Trigger flags, the task-specific clinical inputs, and a chat-completions endpoint that supports the runner’s model ID and strict JSON-schema responses. Patient records, derived features, model outputs, outcomes, and model weights trained on credentialed MIMIC-IV data (the frozen native predictors and Trigger selectors) are held outside this release to comply with the PhysioNet Credentialed Health Data Use Agreement. MIMIC-IV v3.1, MIMIC-CXR v2.1.0, and MIMIC-CXR-JPG v2.1.0 require credentialed access through PhysioNet. [MIMIC-IV v3.1](https://doi.org/10.13026/kpb9-mt58) · [MIMIC-CXR v2.1.0](https://doi.org/10.13026/4jqj-jw95) · [MIMIC-CXR-JPG v2.1.0](https://doi.org/10.13026/jsn5-t979)

From the repository root, copy the example configuration. Set `base_url` to your endpoint and `token_file` to the path of your local token file. You can also point `DUCK_LLM_CONFIG` to a configuration elsewhere, and set `MIMIC_IV_ROOT` when running `medmod_three_tasks_20261113/extract_state.py`.

```bash
cp llm_config.example.json llm_config.json
export DUCK_DATA=/path/to/benchmark/tables
```

For one LoS development example, place the prepared `train_los.parquet` and its row-aligned `train_los_meta.parquet` in `medmod_three_tasks_20261113/_private/state_features_pop/`. The runner selects one eligible deadlock point and writes its response under `three_arm_20261115/_private/`.

```bash
ARM=S LIMIT=1 python3 three_arm_20261115/prog_think.py los train
```

For Pheno, prepare `points.parquet` and `bundles/<key>.json` under `prompt_lab_20261115/_private/pheno/train/`. Each point identifies its key and fold (A or B). This prompt variant uses the bundle’s `blocks_long` record field.

```bash
python3 prompt_lab_20261115/lab.py run pheno train AB r_route_long_nohist --limit 1
```

For a structured-task Test run, set `DUCK_FINALIZE` to the directory containing the frozen design manifest. Existing scripts that set `EVIDAR_FINALIZE` continue to work. The Korean protocols and their [original release files](registrations/README.md) are available together. [Model settings](docs/SYSTEM_AS_RUN.md#s6-models-and-run-settings) · [Registered designs](registrations/)

## Differences from the registered files

The registration manifests pin the files used in the experiments. The release uses DuCK names for runtime configuration and HTTP requests. The [initial public code snapshot](https://github.com/thuygom/DuCK/tree/cedb4d178c446024ea6107e4787562f8497a1473) preserves the previous runner files. The release adapted machine-specific paths, removed an unused prompt-screening backend from the Pheno runner, removed working notes from docstrings, and replaced drafting-tool names with generic labels in clause metadata and one registration. These edits account for differences from the pinned hashes. The prompts, predicates, clause conditions and premises, and scoring match the study runs.

## Citation and license

J. Kim and M.-H. Song, “DuCK: Conflict-Aware Selective Review of Clinical Predictions Using Dual Clinical Knowledge Graphs,” 2026.

The code in this repository is available under the MIT License. Third-party open-source packages, external models (including open-weight models under their respective terms), and credentialed datasets are documented separately. [Code license](LICENSE) · [Third-party licenses](THIRD_PARTY_LICENSES.md) · [MIMIC-IV v3.1](https://doi.org/10.13026/kpb9-mt58) · [MIMIC-CXR v2.1.0](https://doi.org/10.13026/4jqj-jw95) · [MIMIC-CXR-JPG v2.1.0](https://doi.org/10.13026/jsn5-t979)
