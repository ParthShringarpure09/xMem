# Lifetime Rule Experiments

Notebooks and results used to develop and evaluate the 10% lifetime rule. For how to use the rule in xMem, see the
[main README](../README.md#how-to-run-with-the-10-rule).

| Notebook | Purpose | Environment used |
|----------|---------|------------------|
| [01_cpu_allocation_analysis.ipynb](01_cpu_allocation_analysis.ipynb) | Finds allocations missing from xMem's layer summary in a small network (TinyNet) | Apple Silicon Mac, CPU, PyTorch 2.6.0 |
| [02_gpu_memory_validation.ipynb](02_gpu_memory_validation.ipynb) | Compares estimates with and without the rule against GPU measurements | Google Colab, NVIDIA Tesla T4, PyTorch 2.11.0 |

Both notebooks apply the rule on top of the original xMem at commit `1ee4bd08`. They do not use the `--untagged` option
in this repository, which is a separate implementation of the same rule.

## Results

`results/cpu/` contains the output of the first notebook, and `results/gpu/` the output of the second.

| File | Contents |
|------|----------|
| `cpu/all_cpu_allocations.csv` | All allocations in the analysed TinyNet iteration |
| `cpu/cpu_selected_allocations.csv` | Allocations selected by the rule |
| `cpu/cat_add_decisions.csv` | Comparison of the `cat` and `add` allocations |
| `cpu/cpu_named_module_cat.csv` | Control run with `cat` wrapped in a named module |
| `gpu/benchmark_with_errors.csv` | Measured and estimated memory, with errors, for the five workloads |
| `gpu/gpu_repeated_measurements.csv` | Individual GPU measurements |
| `gpu/mape_summary.csv` | Mean absolute percentage errors |
| `gpu/threshold_sensitivity.csv`, `gpu/threshold_sensitivity_summary.csv` | Results at 5%, 10%, 20% and 30% thresholds |
| `gpu/untagged_rule_breakdown.csv` | Number and size of the selected allocations |
| `gpu/allocation_diagnostics/` | Allocation details for the 16x128 workload |

`run_metadata.json` in each folder records the software versions and settings.

## Running the notebooks

Start each notebook from its own folder, or upload it to Google Colab. The second notebook needs an NVIDIA GPU. Both
download the required xMem revision if it is not already present. Profiling times vary between runs, so lifetimes will
not match exactly.
