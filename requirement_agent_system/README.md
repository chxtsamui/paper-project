# 基于需求分析与错误感知路由的多智能体代码生成系统

这是一个不依赖 LangGraph、LangChain 或复杂 Agent 框架的纯 Python Pipeline 项目。系统从自然语言需求出发，完成需求分析、多方案生成、方案评分、代码与测试生成、执行验证、错误分析、修复或切换方案，并把失败经验写入 Failure Memory。

没有 `DASHSCOPE_API_KEY` 时会自动进入 mock 模式。如果当前环境有 API key 但网络不可用，可以设置 `DASHSCOPE_MOCK=true` 强制使用 mock。

## 系统流程

```text
Requirement Document
  -> Requirement Analysis Agent
  -> Development Strategy Agent
  -> Initial Scoring
  -> Code Generation Agent
  -> Executor Agent
  -> Error Analyzer Agent
  -> Repair current code or switch plan
  -> Failure Memory
```

## 5 个 Agent

- `RequirementAnalysisAgent`：抽取需求摘要、功能点、输入输出、约束、边界情况和可测试点。
- `DevelopmentStrategyAgent`：生成 2-3 个开发方案，并用 Python 代码计算 `initial_score`。
- `CodeGenerationAgent`：根据选中方案生成 `main.py` 和 `test_main.py`，失败后可进入 repair 模式。
- `ExecutorAgent`：在临时目录写入文件，运行 `python -m py_compile main.py` 和 `pytest test_main.py -q`。
- `ErrorAnalyzerAgent`：基于规则判断错误类型，并决定 `success`、`repair` 或 `switch_plan`。

## InitialScore 评分公式

```text
InitialScore =
0.35 * RequirementCoverage
+ 0.20 * Simplicity
+ 0.20 * Testability
+ 0.15 * ArchitectureClarity
+ 0.10 * LowRisk
- FailurePenalty
```

其中 `high=1.0`、`medium=0.6`、`low=0.3`，`FailurePenalty` 来自 `FailureMemory.compute_penalty()`，范围为 `0.0` 到 `0.4`。

## Error Analyzer 路由规则

小错误通常进入 `repair`：

- `SyntaxError`
- `ImportError`
- `NameError`
- `TypeError`
- 少量断言失败
- `test_pass_rate >= 0.5`
- repair 次数未超过上限

大错误通常进入 `switch_plan`：

- repair 次数达到上限
- `test_pass_rate < 0.4`
- 大多数测试失败
- 生成文件缺失或架构明显不匹配
- pytest 无法正常运行且不是简单语法或导入问题

## Failure Memory

失败经验保存在 `data/failure_memory.json`，每条记录包括失败方案、架构、错误类型、错误级别、失败原因和惩罚分。当前版本使用简单规则：

- 同一架构发生过 large failure，会复用历史 penalty。
- 方案名称存在明显相似词，使用一半 penalty。
- penalty 最大不超过 `0.4`。

后续可以把 `compute_penalty()` 替换为 embedding 相似度检索。

## 千问 API 配置

```cmd
cd /d D:\paper-project\requirement_agent_system
copy .env.example .env
```

在 `.env` 中填写：

```env
DASHSCOPE_API_KEY=你的key
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_NAME=qwen-plus
DASHSCOPE_MOCK=false
FALLBACK_TO_MOCK_ON_ERROR=true
```

也可以使用 `qwen-turbo`、`qwen-max`、`qwen-coder-plus`、`qwen-coder-turbo`。

## Mock 模式

如果没有设置 `DASHSCOPE_API_KEY`，系统会自动进入 mock 模式。mock 模式会返回固定的需求分析、开发方案、代码和测试，保证 `run_demo.py` 能跑完整流程。

cmd 强制 mock：

```cmd
set DASHSCOPE_MOCK=true
python run_demo.py
```

PowerShell 强制 mock：

```powershell
$env:DASHSCOPE_MOCK="true"
python run_demo.py
```

## 运行 Demo

```cmd
cd /d D:\paper-project\requirement_agent_system
python -m pip install -r requirements.txt
python run_demo.py
```

运行结果：

- 汇总结果：`results/demo_results.json`
- 单条需求结果：`results/{id}_result.json`
- 生成代码的临时目录：见每条 `execution_result.workdir`

## 仓库级代码生成模式

原始模式是：

```text
Requirement -> CodeGenerationAgent -> main.py/test_main.py -> pytest
```

仓库级模式是：

```text
Requirement + Repo
  -> RequirementAnalysisAgent
  -> RepoContextAgent
  -> DevelopmentStrategyAgent
  -> CodeGenerationAgent
  -> ExecutorAgent
  -> ErrorAnalyzerAgent
```

`RepoContextAgent` 会扫描仓库结构，提取 Python 函数、类、方法和 import，识别测试文件，选择相关业务文件，给出可复用函数/类建议，并推荐应该修改或创建的文件。

仓库级模式不会直接修改原始仓库。`ExecutorAgent` 会把仓库复制到临时目录，再把生成文件写入临时仓库中运行测试。

运行示例：

```cmd
python run_repo_demo.py
```

示例仓库：

```text
examples/repos/contact_project
```

示例需求：

```text
在已有联系人管理项目中，新增根据手机号查询联系人的功能，并补充测试。
```

结果保存到：

```text
results/repo_demo_result.json
```

数据集样本可以加入 `repo_path` 字段：

```json
{
  "id": "contact_add_phone_search",
  "requirement": "在已有联系人管理项目中，新增根据手机号查询联系人的功能，并补充测试。",
  "repo_path": "examples/repos/contact_project",
  "source": "repo_demo"
}
```

`scripts/run_ours.py` / `scripts/run_dataset.py` 会自动识别 `repo_path`。有该字段时调用仓库级流程，没有该字段时仍走原始从零生成流程。

## 运行数据集实验

运行自建需求集：

```cmd
python scripts/run_ours.py --dataset datasets/custom_requirements.json --output results/custom/ours_results.json
```

运行更偏软件开发需求的数据集：

```cmd
python scripts/run_ours.py --dataset datasets/software_dev_50.json --output results/software_dev/ours_results.json --max-items 10
```

准备 MBPP：

```cmd
python -m pip install datasets
python scripts/prepare_mbpp.py
```

运行 MBPP：

```cmd
python scripts/run_ours.py --dataset datasets/mbpp_50.json --output results/mbpp/ours_results.json
```

准备 HumanEval：

```cmd
python -m pip install evalplus
python scripts/prepare_humaneval.py
```

运行 HumanEval：

```cmd
python scripts/run_ours.py --dataset datasets/humaneval_30.json --output results/humaneval/ours_results.json
```

跑 baseline 对比：

```cmd
python scripts/run_baseline_direct.py --dataset datasets/custom_requirements.json --output results/custom/direct_results.json
python scripts/run_baseline_multiplan.py --dataset datasets/custom_requirements.json --output results/custom/multiplan_results.json
python scripts/run_ours.py --dataset datasets/custom_requirements.json --output results/custom/ours_results.json
```

软件开发需求集 baseline 对比：

```cmd
python scripts/run_baseline_direct.py --dataset datasets/software_dev_50.json --output results/software_dev/direct_results.json
python scripts/run_baseline_multiplan.py --dataset datasets/software_dev_50.json --output results/software_dev/multiplan_results.json
python scripts/run_ours.py --dataset datasets/software_dev_50.json --output results/software_dev/ours_results.json
python scripts/analyze_results.py --inputs results/software_dev/direct_results.json results/software_dev/multiplan_results.json results/software_dev/ours_results.json --names Direct MultiPlan Ours --output results/comparisons/software_dev_summary.json
```

统计对比：

```cmd
python scripts/analyze_results.py --inputs results/custom/direct_results.json results/custom/multiplan_results.json results/custom/ours_results.json --names Direct MultiPlan Ours --output results/comparisons/custom_summary.json
```

常用参数：

```cmd
python scripts/run_ours.py --dataset datasets/custom_requirements.json --output results/custom/ours_results.json --max-items 10 --max-plans 3 --max-repair-attempts 2 --memory data/failure_memory.json
```

## 数据集与结果目录

```text
datasets/
├── custom_requirements.json
├── software_dev_50.json
├── repo_demo_requirements.json
├── mbpp_50.json
└── humaneval_30.json

results/
├── custom/
├── mbpp/
├── humaneval/
└── comparisons/
```

每条样本会额外保存到输出目录下的 `sample_results/{id}.json`。

## 后续扩展

- MBPP：保留官方 `assert` 测试，需求中包含“给定测试用例”时会强制写入 `test_main.py`。
- HumanEval：将函数签名和 docstring 拼成需求文档，要求生成代码遵守指定函数名。
- 自建需求数据集：按 `datasets/custom_requirements.json` 的格式增加 `id` 和 `requirement`。
- 更强 Failure Memory：把失败记录向量化，按需求摘要、架构和错误类型做相似度检索。
- 更严格执行沙箱：当前执行器限制在临时目录并只允许 Python/pytest 命令，生产环境可进一步接容器或系统级隔离。

## 项目结构

```text
requirement_agent_system/
├── agents/
├── memory/
├── prompts/
├── data/
├── datasets/
├── examples/
├── results/
├── scripts/
├── llm_client.py
├── scoring.py
├── pipeline.py
├── run_demo.py
├── requirements.txt
├── .env.example
└── README.md
```
