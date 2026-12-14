<p align="center">
  <img src="assets/title-banner.svg" width="100%" alt="CASE：在能力边界及其之外学习。在边界处选择有效任务，并在边界之外定向生成新任务。">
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

| **能力边界感知**的任务选择 | **失败反馈引导**的任务生成 | **自适应**同策略训练 | **3** 个教师模型 | **9** 个分布外基准 |
|:---:|:---:|:---:|:---:|:---:|
| 从成功与失败并存的采样结果中学习 | 针对反复出现的失败生成并验证任务 | 在多轮 GRPO 训练中动态调整课程 | GPT-5.6 Sol · Claude Opus-5 · Kimi-K3 | 代码、数学和金融基准的 pass@1 均提升 |

<p align="center">
  <a href="#1-什么是大语言模型的能力边界"><strong>动机</strong></a> ·
  <a href="#2-教师模型如何引导学生模型学习"><strong>方法</strong></a> ·
  <a href="#3-实验结果"><strong>结果</strong></a> ·
  <a href="#4-仓库结构"><strong>代码</strong></a> ·
  <a href="#5-快速开始"><strong>部署</strong></a> ·
  <a href="#7-引用"><strong>引用</strong></a>
</p>

## 1. 什么是大语言模型的能力边界？

我们的研究动机来自 GRPO 的训练现象：当同一任务的所有采样回答全部成功或全部失败时，组内相对优势会消失。我们通过采样结果中既有成功也有失败的任务，来刻画大语言模型的**经验能力边界**，这些任务中的成功与失败回答能够提供有效的学习信号。如果采样结果能估计出边界，并让教师模型生成适合学生模型当前能力的任务，学生模型能否持续获取新知识，拓展自身的能力边界？

[![基于同策略采样结果刻画的经验能力边界。](assets/motivation.png)](assets/motivation.png)

*成功与失败并存的任务在能力的边界处为 GRPO 提供学习信号，而持续失败的任务则为边界外的定向任务生成提供依据。*

## 2. 教师模型如何引导学生模型学习？

在本文方法 **CASE** 中，教师模型通过多轮自适应同策略后训练，引导学生模型练习。我们根据学生模型的采样结果，从累积任务池中筛选出能够提供有效学习信号的任务，并利用验证过程中反复出现的错题，生成错因报告，并引导教师模型据此生成和验证新任务。随后，学生模型在合并后的任务池上，使用新采样的同策略轨迹和 GRPO 进行训练。训练后的评估既为下一轮任务生成提供失败反馈，也为选择下一轮的初始检查点提供性能依据。

[![CASE 的工作流程。](assets/workflow.png)](assets/workflow.png)



## 3. 实验结果


以 *Qwen-3.5-9B* 为学生模型，分别以 *GPT-5.6 Sol、Claude Opus-5、Kimi-K3* 为教师模型，CASE 全部 **9 个**OOD基准上均提升了 pass@1，相较于基础学生模型的平均增益为 7.64%。这些代码、数学和金融基准均未纳入课程训练循环，是完全的OOD数据集。

[![CASE 的实验结果。](assets/exp%20results.png)](assets/exp%20results.png)

图中分数为 pass@1（%）。论文还比较了不同教师模型，并分别分析了任务选择与定向生成的作用。



## 4. 仓库结构

```text
CASE/
├── src/
│   ├── verl/     
│   │   ├── run_round_mix.sh         # 每轮的任务池构建、训练与评估
│   │   ├── run_grpo.sh              # GRPO/DAPO 训练启动脚本
│   │   ├── make_round_dataset.py    # 任务选择与教师生成题目的整合
│   │   ├── convert_datasets.py      # 将基准数据转换为统一的 parquet 格式
│   │   ├── eval_suite.py            # 循环内验证与检查点选择
│   │   ├── grader.py                # 通用代码执行与评分
│   │   └── reward_code.py           # 训练中的代码任务奖励
│   ├── eval/                      
│   │   ├── run_eval.sh              # 基准评估启动脚本
│   │   ├── eval_local.py            # 使用 vLLM 评估本地模型
│   │   └── eval_api.py              # 通过 API 评估模型
│   ├── setup_bcb_env.sh             # BigCodeBench 环境配置
│   ├── bcb_docker_python.sh         # 基于 Docker 的 BigCodeBench 执行封装
│   └── model_smoke.py               # 学生模型加载与生成检查
├── verl/                            # 仓库内附带的 verl 训练框架
├── assets/ 
├── webpage/                         # 项目网页
└── README.md 
```

准备好的数据集、模型权重和实验产物存储在 `workdir/` 下，运行日志存储在 `logs/` 下。

## 5. 快速开始

请在支持 CUDA 的 Linux 服务器上，从仓库根目录执行以下操作。

**5.1 配置训练环境**

根据 GPU 和 CUDA 环境，安装相互兼容的 PyTorch、vLLM、Transformers 和 FlashAttention 版本。

```bash
conda create -y -n case python=3.11 pip
conda activate case
python -m pip install -r verl/requirements.txt
python -m pip install --no-deps -e ./verl
python -m pip install flash-attn --no-build-isolation
```

**5.2 下载学生模型**

```bash
hf download Qwen/Qwen3.5-9B \
  --local-dir workdir/verl_data/Qwen3.5-9B
printf '%s\n' "$PWD/workdir/verl_data/Qwen3.5-9B" > workdir/verl_data/model_path.txt
```

**5.3 准备数据集**

使用 APPS 进行训练，使用 APPS 测试集、LiveCodeBench `release_v6` 和 BigCodeBench 进行模型选择。按照 [convert_datasets.py](src/verl/convert_datasets.py) 中的数据结构，将各数据划分转换为每行一道题的格式，包含 `id`、`source`、`difficulty`、`prompt`、`test_type` 和 `test_json` 字段。

将 `test_json` 序列化为 JSON 字符串，并使用 `pandas.DataFrame(rows).to_parquet(...)` 将各数据划分写入以下路径（相对于仓库根目录）：

```text
workdir/datasets/
├── apps_train.parquet
├── apps_test.parquet
├── lcb_test.parquet
└── bcb_test.parquet
```

**5.4 配置运行环境与解释器路径**

将 `src/verl/run_round_mix.sh` 中的 `VERL_PY` 和 `src/verl/run_grpo.sh` 中的 `PYBIN` 所使用的 `path_to_python_env` 占位符，替换为对应环境中 Python 解释器的绝对路径。使用其他脚本前，也请检查其中的 `path_to_` 占位符。

评估 BigCodeBench 时，请创建独立环境，并将 `BCB_PYTHON` 指向该环境的解释器：

```bash
bash src/setup_bcb_env.sh
export BCB_PYTHON="$(conda info --base)/envs/bcb/bin/python"
```

**5.5 配置API Key**

例如，在本地未纳入 Git 版本控制的 `.env` 文件中添加以下内容，并替换 API 密钥：

```dotenv
OPENAI_API_BASE=https://api.openai.com/v1
OPENAI_API_KEY=your-api-key
```

同一工作流也支持 `claude-code` 和 `kimi`，需配置对应的凭据和模型 ID。三种后端均由 Claude Code 监督训练循环；请先准备其运行环境：

```bash
conda create -y -n claude_sdk python=3.11 pip
conda run -n claude_sdk python -m pip install claude-agent-sdk
```

## 6. 运行脚本

**6.1 启动第 0 轮**

以下以 *GPT-5.6 sol* 为教师模型。请根据服务器配置调整 GPU 编号和批大小：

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

**6.2 启动教师循环**

建议使用独立的 tmux 会话，在 `claude_sdk` 环境中运行 Claude Code，监控整个实验。请从仓库根目录执行以下命令。`/teacher` 依赖项目技能 `.claude/skills/teacher/`，需先将该技能添加到当前工作副本中。

```bash
conda activate claude_sdk
claude --permission-mode auto
```

在 Claude Code 中输入：

```text
/teacher 
Supervise the manually launched round 0 and continue the teacher loop for experiment case_sol, MAX_ROUND=6. Use the pinned backend and model from workdir/case_sol/teacher.env. Start bash .claude/skills/teacher/scripts/monitor.sh case_sol 6 as a persistent background task via the Monitor tool and handle its events. Wait for each failures.json, analyze failures, author and verify the next round's problems, then launch that round immediately. Keep monitoring until DONE.
```

教师技能要求通过 Claude Code 的 `Monitor` 工具运行监控脚本，使脚本输出转为通知。脚本检查各轮产物并发出 `NEED_ANALYSIS`、`NEED_PROBLEMS` 或 `NEED_LAUNCH` 事件；Claude Code 处理这些事件，分析失败、生成并验证题目，以及启动训练。单独运行脚本只会发出事件。`MAX_ROUND=6` 对应第 00–05 轮。请保持 Claude Code 会话运行，直到收到 `DONE`。


## 7. 引用
```bibtex
@article{zhao2026learning,
  title={Learning at and Beyond the Competence Boundary for On-Policy Post-Training},
  author={Zhao, Yilei and Zhang, Wentao and Wang, Xuan and Xiao, Lei and Lim, Wei Yang Bryan},
  journal={arXiv preprint arXiv:2612.06757},
  year={2026}
}
```
