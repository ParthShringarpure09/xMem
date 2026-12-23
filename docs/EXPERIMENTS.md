# Running the Experiments

This guide explains how to reproduce the experiments in the xMem paper. For normal use of xMem, see the
[main README](../README.md). Run all commands from the root of the repository unless stated otherwise.

## Hardware Compatibility

| Hardware      | Compatibility |
|---------------|---------------|
| NVIDIA GPU    | Supported     |
| Intel CPU     | Supported     |
| AMD CPU       | Unknown       |
| AMD GPU       | Unknown       |
| Apple Silicon | Not supported |

## Installation

### Miniconda
This project requires Miniconda for Python package management and Docker to run the evaluation experiments.
Please install them before proceeding:
- [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install)
- [Docker](https://docs.docker.com/engine/install/)

First, create and activate a new Conda environment for this project:

```shell
conda create -n xmem-exp python=3.11 -y
```

```shell
conda activate xmem-exp
```

Next, install PyTorch. The following command installs the version used in our experiments (PyTorch 2.6.0 for CUDA 12.4).

```shell
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```
For other CUDA versions, please refer to the [PyTorch 2.6.0 installation documentation](https://pytorch.org/get-started/previous-versions/).

### Install Dependencies
Finally, install the remaining Python packages using the provided requirements file:

```shell
pip install notebook # For Jupyter Notebook
pip install -r requirement-r.txt
```

### Docker Images

#### 1. Pull the base images

First, pull the base PyTorch images from Docker Hub, which are required to build the specific environments for xMem
and the baseline estimators. The exact image link for version 2.3.1 can be found [here](https://hub.docker.com/layers/pytorch/pytorch/2.3.1-cuda12.1-cudnn8-devel/images/sha256-a22a1fca37f8361c8a1e859cd6eb6bd9d1fb384f9c0dcb2cfc691a178eb03d17?context=explore)

```shell
docker pull pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel
```

```shell
docker pull pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel
```

```shell
docker pull pytorch/pytorch:2.0.1-cuda11.7-cudnn8-devel
```

#### 2. Build the runtime images

> [!WARNING]
> Set `PYTHONPATH` to the root directory of the project before running the experiments.

The LLMem baseline requires a custom Docker image due to specific dependencies. Build it using the following commands:

> [!TIP]
> You can also build the environment yourself by following the [LLMem repository](https://github.com/taehokim20/LLMem).

```bash
cd exp/baselines/LLmem
docker build -t llmem .
cd ../../..
```

This creates a base image called `llmem`:

```text
REPOSITORY        TAG                           IMAGE ID       CREATED          SIZE
llmem             latest                        1af477f97e32   54 seconds ago   13.7GB
pytorch/pytorch   2.6.0-cuda12.4-cudnn9-devel   7d57e307bd9c   3 months ago     13.2GB
pytorch/pytorch   2.3.1-cuda12.1-cudnn8-devel   b40b101922fd   11 months ago    17.1GB
pytorch/pytorch   2.0.1-cuda11.7-cudnn8-devel   42a0e9b621e2   2 years ago      13.2GB
```

Then return to the root of the project and run the script that builds the remaining images:

```shell
python apps.py experiments prepare
```

#### 3. Check the runtime images

Check that all images were built successfully:

```shell
docker images
```

The output should look like this:

```text
repository              tag                           image id       created         size
llmem-estimator         latest                        100b183a6cc8   2 minutes ago   13.8gb
schedtun-estimator      latest                        006e83a1937f   2 minutes ago   18.7gb
paper-experiments       latest                        8ae7c8a4b68c   2 minutes ago   18.2gb
paper-estimator         latest                        ebe543382d65   4 minutes ago   13.9gb
paper-experiments-llm   latest                        0eadd4567983   4 minutes ago   13.8gb
llmem                   latest                        1af477f97e32   9 minutes ago   13.7gb
pytorch/pytorch         2.6.0-cuda12.4-cudnn9-devel   7d57e307bd9c   3 months ago    13.2gb
pytorch/pytorch         2.3.1-cuda12.1-cudnn8-devel   b40b101922fd   11 months ago   17.1gb
pytorch/pytorch         2.0.1-cuda11.7-cudnn8-devel   42a0e9b621e2   2 years ago     13.2gb
```

## Running

> [!WARNING]
> Do not run any GPU-related tasks on the GPUs used during the experiment, as they will be occupied for specific purposes.

> [!WARNING]
> The experiments create several directories:
> - `~/CNN-Exp` stores results for CNN models
> - `~/Transformer-Exp` stores results for Transformer models
> - `~/Large-Transformer-Exp` stores results for Qwen3 0.6B and Pythia 1B

### ANOVA experiment

> [!IMPORTANT]
> Select the correct interpreter for the Jupyter environment. The full ANOVA experiment usually takes more than a week.

> [!CAUTION]
> The results are only valid, and can only be plotted, once the entire experiment has finished, because every sample is
> run once with xMem and with each baseline.

> [!CAUTION]
> The ANOVA experiment creates thousands of Docker containers each time it runs.

Variables in the notebook:
- `conf_index`: index of the test configuration (0-2):
  - `0`: CNN models. The data is used for Research Question 1-4 in the Paper.
  - `1`: Transformer models. The data is used for Research Question 1-4 in the Paper.
  - `2`: Larger Transformer models. The data is used for Research Question 5 in the Paper.
- `config.repeats = 5`: number of times each test configuration is repeated. The default is 5
- `config.gpu_id = 0`: Index of GPU
- `config.result_verification = True`: do not change, as it enables estimated memory verification on the GPU.
- `config.debug = False`: do not change

Run the experiment with [Experiments-ANOVA.ipynb](../exp/Experiments-ANOVA.ipynb).

### Monte Carlo experiment

> [!IMPORTANT]
> Select the correct interpreter for the Jupyter environment.

> [!CAUTION]
> The Monte Carlo experiment creates as many Docker containers as the value of `total_run` in the notebook.
>
> The original experiment used two GPUs, so the default value of `gpu_ids` is `[0, 1]`. Change this list if needed.

Variables in the notebook:
- **`total_run`**: The total number of random configurations to sample and run. A minimum of 20 is recommended.
- **`gpu_ids`**: A list of GPU device indices (e.g., `[0, 1]`) from which the experiment will randomly select a GPU for each run.
- **`config.repeats`**: Must remain `1` for Monte Carlo experiments because each random test configuration should run only once.
- **`config.gpu_id`**: This value is ignored and will be overwritten by a randomly selected index from `gpu_ids` for each run.
- **`config.result_verification`**: do not change, as it enables estimated memory verification on the GPU.

Run the experiment with [Experiments-Monte Carlo.ipynb](../exp/Experiments-Monte%20Carlo.ipynb).

## Clean Up (Optional)

### Docker
> [!IMPORTANT]
> This command removes **all** stopped containers and dangling images on the machine, not only those created by xMem. Do
> not run it if you need to keep any of them.

```shell
python apps.py cleanup
```

### Conda Environment

```shell
conda deactivate
```

```shell
conda env remove --name xmem-exp
```
