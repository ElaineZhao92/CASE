<p align="center">
  <img src="assets/title-banner.svg" width="100%" alt="CASE: Learning at and Beyond the Competence Boundary. Select informative tasks at the boundary and generate targeted tasks beyond it.">
</p>

<h1 align="center">Learning at and Beyond the Competence Boundary for On-Policy Post-Training</h1>


<p align="center">
  <a href="https://elainezhao92.github.io/"><b>Yilei Zhao</b></a><sup>1</sup> ·
  <a href="#"><b>Wentao Zhang</b></a><sup>1</sup> ·
  <a href="#"><b>Xuan Wang</b></a><sup>1</sup> ·
  <a href="#"><b>Lei Xiao</b></a><sup>2</sup> ·
  <a href="#"><b>Wei Yang Bryan Lim</b></a><sup>1,*</sup>
</p>


<p align="center">
  <sup>1</sup>Nanyang Technological University &nbsp;&nbsp;
  <sup>2</sup>Alibaba Group &nbsp;&nbsp;
  <sup>*</sup>Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.06757">
    <img src="https://img.shields.io/badge/arXiv-2612.06757-b31b1b.svg" alt="arXiv">
  </a>
  <a href="https://elainezhao92.github.io/CASE/">
    <img src="https://img.shields.io/badge/🌐%20Webpage-CASE-blue" alt="Webpage">
  </a>
  <a href="https://huggingface.co/ElaineZhao/CASE">
  <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Model-yellow" alt="Hugging Face Model">
</a>
  <img src="https://img.shields.io/badge/Python-3.11-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Task-LLM%20Post Training-green.svg" alt="Task">
</p>

<p align="center">
  <a href="README.md">English</a> &middot; <a href="README.zh-CN.md">简体中文</a>
</p>


---

| **Boundary-aware** task selection | **Failure-guided** task generation | **Adaptive** on-policy training | **3** teacher models | **9** out-of-domain benchmarks |
|:---:|:---:|:---:|:---:|:---:|
| Learn from mixed rollout outcomes | Generate and verify tasks targeting recurring failures | Refine the curriculum across GRPO rounds | GPT-5.6 Sol · Claude Opus-5 · Kimi-K3 | Improved pass@1 across code, math, and finance |

<p align="center">
  <a href="#1-what-is-the-competence-boundary-of-llm"><strong>Motivation</strong></a> ·
  <a href="#2-how-can-a-teacher-guide-a-students-learning"><strong>Method</strong></a> ·
  <a href="#3-empirical-results"><strong>Results</strong></a> ·
  <a href="#4-repository-structure"><strong>Code</strong></a> ·
  <a href="#5-quick-start"><strong>Quick Start</strong></a> ·
  <a href="#7-citation"><strong>Citation</strong></a>
</p>

## 1. What is the Competence Boundary of LLM?

Our motivation comes from GRPO's group-relative advantages vanishing when all rollouts for a task either pass or fail. We characterize an LLM's **empirical competence boundary** through tasks with mixed outcomes, where successful and unsuccessful responses provide an informative learning signal. If we can estimate this boundary from rollout outcomes and ask a teacher to generate tasks tailored to the student's current abilities, could the student continually acquire new knowledge and expand its competence boundary?

[![Empirical competence boundary from on-policy rollouts.](assets/motivation.png)](assets/motivation.png)

*Mixed-outcome tasks provide GRPO learning signals at the competence boundary, while persistent failures guide targeted task generation beyond it.*

## 2. How Can a Teacher Guide a Student's Learning?

In **CASE**, the teacher guides the student's practice across successive rounds of adaptive on-policy post-training. The student's rollout outcomes identify informative tasks in the accumulated pool, and reports of its recurring validation failures guide the teacher in generating new and verified tasks. The student then trains on the combined pool using fresh on-policy trajectories and GRPO. After training, evaluation provides failure feedback for the next round of task generation and a performance signal for selecting the next round's initial checkpoint.

[![Workflow of CASE.](assets/workflow.png)](assets/workflow.png)



## 3. Empirical Results


With *Qwen-3.5-9B* as the student and *GPT-5.6 Sol, Claude Opus-5, Kimi-K3* as the teacher, CASE improved pass@1 on all **nine** out-of-domain benchmarks. The mean gain over the base student was 7.64%. These code, math, and finance benchmarks were held outside the curriculum loop.

[![Empirical results of CASE.](assets/exp%20results.png)](assets/exp%20results.png)

Scores are pass@1 (%). The paper also compares teacher models and isolates the effects of task selection and targeted generation.



## 4. Repository Structure

```text
CASE/
├── src/
│   ├── verl/     
│   │   ├── run_round_mix.sh         # Pool construction, training, and evaluation per round
│   │   ├── run_grpo.sh              # GRPO/DAPO training launcher
│   │   ├── make_round_dataset.py    # Task selection and teacher-problem integration
│   │   ├── convert_datasets.py      # Convert benchmarks to a unified parquet format
│   │   ├── eval_suite.py            # In-loop validation and checkpoint selection
│   │   ├── grader.py                # Shared code execution and grading
│   │   └── reward_code.py           # Code-task rewards for training
│   ├── eval/                      
│   │   ├── run_eval.sh              # Benchmark evaluation launcher
│   │   ├── eval_local.py            # Local model evaluation with vLLM
│   │   └── eval_api.py              # API-based model evaluation
│   ├── setup_bcb_env.sh             # BigCodeBench environment setup
│   ├── bcb_docker_python.sh         # Docker-based BigCodeBench execution wrapper
│   └── model_smoke.py               # Student model loading and generation check
├── verl/                            # Bundled verl training framework
├── assets/ 
├── webpage/                         # Project webpage
└── README.md 
```

Prepared datasets, model weights, and experiment artifacts go under `workdir/`, runtime logs go under `logs/`.

## 5. Quick Start

Run the following from the repository root on a CUDA-capable Linux server.

**5.1 Set up the training environment**

Install compatible PyTorch, vLLM, Transformers, and FlashAttention builds for your GPU and CUDA environment.

```bash
conda create -y -n case python=3.11 pip
conda activate case
python -m pip install -r verl/requirements.txt
python -m pip install --no-deps -e ./verl
python -m pip install flash-attn --no-build-isolation
```

**5.2 Download the student model**

```bash
hf download Qwen/Qwen3.5-9B \
  --local-dir workdir/verl_data/Qwen3.5-9B
printf '%s\n' "$PWD/workdir/verl_data/Qwen3.5-9B" > workdir/verl_data/model_path.txt
```

**5.3 Prepare the datasets**

Use APPS for training and APPS test, LiveCodeBench `release_v6`, and BigCodeBench for model selection. Convert each split to one problem per row with the columns `id`, `source`, `difficulty`, `prompt`, `test_type`, and `test_json`, following the schema in [convert_datasets.py](src/verl/convert_datasets.py).

Serialize `test_json` as a JSON string and write each split with `pandas.DataFrame(rows).to_parquet(...)` to the following paths relative to the repository root:

```text
workdir/datasets/
├── apps_train.parquet
├── apps_test.parquet
├── lcb_test.parquet
└── bcb_test.parquet
```

**5.4 Configure runtime environments and interpreter paths**

Replace `path_to_python_env` in `src/verl/run_round_mix.sh` (`VERL_PY`) and `src/verl/run_grpo.sh` (`PYBIN`) with the absolute path to your environment's Python. Check other scripts for `path_to_` placeholders before using them.

For BigCodeBench evaluation, create a separate environment and point `BCB_PYTHON` to its interpreter:

```bash
bash src/setup_bcb_env.sh
export BCB_PYTHON="$(conda info --base)/envs/bcb/bin/python"
```

**5.5 Configure a teacher backend**

For example, add the following to a local, untracked `.env` file, replacing the key:

```dotenv
OPENAI_API_BASE=https://api.openai.com/v1
OPENAI_API_KEY=your-api-key
```

The same workflow supports `claude-code` and `kimi` with their corresponding credentials and model IDs. Claude Code supervises the loop for all three backends; prepare its environment:

```bash
conda create -y -n claude_sdk python=3.11 pip
conda run -n claude_sdk python -m pip install claude-agent-sdk
```

## 6. Run Scripts

**6.1 Launch Round 0**

The following is *GPT-5.6 sol* as teacher example. Adjust the GPU IDs and batch size for your server:

```bash
conda activate case
mkdir -p logs

TEACHER_BACKEND=openai TEACHER_MODEL=gpt-5.6-sol \
TRAIN_GPUS=0,1,2,3 \
TRAIN_BS=32 \
STEPS=15 \
BCB_PYTHON="$(conda info --base)/envs/bcb/bin/python" \
bash src/verl/run_round_mix.sh case_sol 0 \
  > logs/case_sol_r00.log 2>&1
```

**6.2 Start the teacher loop**

We recommend a dedicated tmux session to run Claude Code from the `claude_sdk` environment and monitor the whole experiment. Run the following from the repository root. The project skill `.claude/skills/teacher/` is required for `/teacher` and must be added to the current checkout.

```bash
conda activate claude_sdk
claude --permission-mode auto
```

Inside Claude Code, enter:

```text
/teacher 
Supervise the manually launched round 0 and continue the teacher loop for experiment case_sol, MAX_ROUND=6. Use the pinned backend and model from workdir/case_sol/teacher.env. Start bash .claude/skills/teacher/scripts/monitor.sh case_sol 6 as a persistent background task via the Monitor tool and handle its events. Wait for each failures.json, analyze failures, author and verify the next round's problems, then launch that round immediately. Keep monitoring until DONE.
```

The teacher skill specifies running the monitor through Claude Code's `Monitor` tool so its output becomes notifications. The script checks round artifacts and emits `NEED_ANALYSIS`, `NEED_PROBLEMS`, or `NEED_LAUNCH`; Claude Code handles these events to analyze failures, author and verify problems, and launch training. Running the script alone only emits events. `MAX_ROUND=6` covers rounds 00–05. Keep the Claude Code session running until `DONE`.


## 7. Citation

```bibtex
@article{zhao2026learning,
  title={Learning at and Beyond the Competence Boundary for On-Policy Post-Training},
  author={Zhao, Yilei and Zhang, Wentao and Wang, Xuan and Xiao, Lei and Lim, Wei Yang Bryan},
  journal={arXiv preprint arXiv:2612.06757},
  year={2026}
}
```
