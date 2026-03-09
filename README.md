# LLM Inference Project for 9 Psychotherapy Tasks

这个项目位于 `infer/`，专门用 OpenAI 兼容大模型 API 对你关心的 9 个任务做推理。

它整体模仿 `therapy_inference/` 的工作方式：
- 用 `.env` 管理 `base_url` / `api_key` / `model`
- 用任务专属 prompt 模板驱动推理
- 对分类任务做标签解析与准确率统计
- 对生成任务保存生成结果与参考答案，并输出简单汇总指标

## 任务覆盖

### 4 个单轮分类任务：Label Selection Prompt
- `cei` → counselor intervention label
- `cap` → client emotional valence
- `csa` → client basic emotion
- `cra` → client response label

### 2 个多轮分类任务：Multi-turn Label Selection Prompt
- `dtc` → dialogue topic classification
- `dtr` → therapy method classification

### 3 个推理生成任务：Reasoning Evaluation Prompt
- `cer` → client emotion reasoning
- `csr` → counselor intervention reasoning
- `crr` → client response reasoning

## 缩写映射说明

你给出的缩写在原仓库里没有统一定义，我在这里做了如下映射：
- `CEI` = Counselor Intervention
- `CAP` = Client Affective Polarity（对应 `client_emotional_valence`）
- `CSA` = Client Basic Emotion / State Affect（对应 `client_basic_emotion`）
- `CRA` = Client Response Act（对应 `client_response_label`）
- `DTC` = Dialogue Topic Classification
- `DTR` = Dialogue Therapy Recognition
- `CER` = Client Emotion Reasoning
- `CSR` = Counselor Strategy / Intervention Reasoning
- `CRR` = Client Response Reasoning

如果你后面希望我把缩写名改成你论文里的正式定义，我可以继续统一。

## 配置

先编辑 `infer/.env`：

```env
# GUIJI vendor
GUIJI_BASE_URL=http://localhost:8000/v1
GUIJI_API_KEY=your-guiji-api-key-here
GUIJI_MODEL=[Qwen/Qwen3-32B,
             internlm/internlm2_5-7b-chat]

# TUZI vendor
TUZI_BASE_URL=http://localhost:8000/v1
TUZI_API_KEY=your-tuzi-api-key-here
TUZI_MODEL=deepseek-ai/DeepSeek-V3

LLM_TEMPERATURE=0.1
LLM_CLASSIFICATION_MAX_TOKENS=32
LLM_REASONING_MAX_TOKENS=192
LLM_TIMEOUT_SECONDS=120
LLM_TRUST_ENV=false

DEFAULT_DATA_DIR=../final_data
DEFAULT_OUTPUT_DIR=./results
```

## 安装依赖

```bash
cd /Users/sijuzheng/internship/gml/data/infer
pip install -r requirements.txt
```

其中用于自动计算指标的关键依赖包括：
- `scikit-learn`：分类任务的 `Macro F1-Score`
- `rouge-score`：生成任务的 `ROUGE-L (R-L)`
- `bert-score`：生成任务的 `BERTScore (FBERT)`

## 使用方式

### 查看支持的任务

```bash
python3 main.py --list-tasks
```

### 查看 GUIJI 的模型

```bash
python3 main.py --vendor guiji --list-models
```

### 查看 TUZI 的模型

```bash
python3 main.py --vendor tuzi --list-models
```

### 查看可用 prompt id

```bash
python3 main.py --list-prompts
```

### 跑全部 9 个任务

```bash
python3 main.py --tasks all --num-workers 8 --num_prompt 10
```

### 指定 TUZI 某一个模型运行

```bash
python3 main.py --vendor tuzi --tasks all --model-name deepseek-ai/DeepSeek-V3 --num-workers 8 --num_prompt 3
```

### 指定 GUIJI 运行

```bash
python3 main.py --vendor guiji --tasks all --num-workers 8 --num_prompt 3
```

### 只跑指定 prompt id

```bash
python3 main.py --tasks all --prompt-ids prompt_04_paraphrase_d --shots 0 --num-workers 8
```

### 跑 0-shot

```bash
python3 main.py --tasks cei cap csa cra dtc dtr cer csr crr --shots 0 --num-workers 8 --num_prompt 10
```

### 跑 3-shot

```bash
python3 main.py --tasks all --shots 3 --seed 42 --num-workers 8 --num_prompt 10
```

### 快速 smoke test

```bash
python3 main.py --tasks all --shots 0 --num-items 5 --num-workers 8 --num_prompt 2
```

### 设置最大重试次数

```bash
python3 main.py --tasks all --shots 0 --num-items 20 --num-workers 8 --num_prompt 3 --max-attempts 5
```

### 只测试前 3 个 prompt

```bash
python3 main.py --tasks all --shots 0 --num-items 20 --num-workers 8 --num_prompt 3
```

### 生成任务使用预测标签而不是金标签

```bash
python3 main.py --tasks cer csr crr --label-source predicted --shots 3 --seed 42 --num-items 20 --num-workers 8 --num_prompt 10
```

## 双供应商配置

现在 `infer/.env` 使用两套供应商变量：
- `GUIJI_BASE_URL` / `GUIJI_API_KEY` / `GUIJI_MODEL`
- `TUZI_BASE_URL` / `TUZI_API_KEY` / `TUZI_MODEL`

约定如下：
- `GUIJI_MODEL`：`Qwen/Qwen3-32B` 和 `internlm/internlm2_5-7b-chat`
- `TUZI_MODEL`：`deepseek-ai/DeepSeek-V3`

命令行可以通过 `--vendor guiji` 或 `--vendor tuzi` 显式选择供应商。

### 供应商脚本

项目新增两个脚本：
- `infer/scripts/run_guiji_inference.sh`
- `infer/scripts/run_tuzi_inference.sh`

用法示例：

```bash
bash infer/scripts/run_guiji_inference.sh --tasks all --shots 0 --num-workers 8
bash infer/scripts/run_tuzi_inference.sh --tasks all --model-name deepseek-ai/DeepSeek-V3 --shots 0 --num-workers 8
```

## 多模型配置

- `LLM_MODEL` 现在既支持单个字符串，也支持多个模型组成的数组
- 当前项目会从 `infer/.env` 中解析出 `model_names`
- 默认运行时会选第一个模型；你也可以用 `--model-name` 显式覆盖
- 如果你在 `.env` 里配置了 3 个模型，就可以配合批量脚本依次跑完它们

## 批量实验脚本

项目新增了批量脚本：`infer/scripts/run_27_experiments.sh`

默认实验矩阵如下：
- 每个模型 `3-shot`：`3` 个 prompt（固定 seed） + `3` 个 seed（固定 prompt） = `6` 组
- 每个模型 `0-shot`：`3` 个 prompt = `3` 组
- 如果 `.env` 中有 `3` 个模型，则总共运行 `27` 组

脚本默认使用：
- `3-shot` prompt sweep：`prompt_04_paraphrase_d`、`prompt_07_paraphrase_g`、`prompt_10_paraphrase_j`
- `3-shot` prompt sweep fixed seed：`42`
- `3-shot` seed sweep fixed prompt：`prompt_04_paraphrase_d`
- `3-shot` seed sweep seeds：`42`、`52`、`62`
- `0-shot` prompts：`prompt_04_paraphrase_d`、`prompt_07_paraphrase_g`、`prompt_10_paraphrase_j`

运行方式：

```bash
cd /Users/sijuzheng/internship/gml/data/infer
bash scripts/run_27_experiments.sh
```

可选环境变量：
- `NUM_WORKERS=4 bash scripts/run_27_experiments.sh`
- `NUM_ITEMS=20 bash scripts/run_27_experiments.sh`  ← 只跑前 20 条做 smoke test
- `PYTHON_BIN=/path/to/python bash scripts/run_27_experiments.sh`
- `THREE_SHOT_PROMPT_SWEEP_FIXED_SEED=52 bash scripts/run_27_experiments.sh`
- `THREE_SHOT_SEED_SWEEP_PROMPT=prompt_07_paraphrase_g bash scripts/run_27_experiments.sh`

## 并发参数

- `--num-workers 8`：并发发送 API 请求的 worker 数量，默认值是 `8`
- `--num_prompt 10`：按代码中定义的 prompt 顺序，依次跑前 `10` 个 prompt 版本
- `--vendor guiji|tuzi`：选择使用哪一套供应商配置
- `--prompt-ids ...`：只运行指定的 prompt id；设置后会覆盖 `--num_prompt`
- `--model-name ...`：从当前供应商配置的模型列表中显式选择当前要跑的模型
- `--max-attempts 5`：单条请求的最大尝试次数；失败后会回到全局队列尾部重试
- `LLM_TRUST_ENV=false`：默认不读取 `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` 等环境代理，避免请求被本地代理程序改写；如果你明确需要代理，再设成 `true`
- 当 `num_workers=1` 时，行为等价于串行执行
- 当 `num_workers>1` 时，分类与生成任务都会并发请求，以提高吞吐量

注意：
- 并发越高，越容易触发 API 速率限制或上游排队
- 如果你发现报错增多、超时或限流，建议先降到 `--num-workers 2` 或 `4`

## Prompt 设计

现在代码内置了 `10` 个 prompt 版本，但它们都刻意保持与原始 prompt 的语义接近，主要只做同义改写、措辞调整和表达顺序变化，用来尽量隔离“表述差异”对结果的影响。运行时会按下面顺序选择前 `n` 个 prompt，其中 `n = --num_prompt`。

1. `prompt_04_paraphrase_d`：原始 prompt 的轻度同义改写 D
2. `prompt_07_paraphrase_g`：原始 prompt 的轻度同义改写 G
3. `prompt_10_paraphrase_j`：原始 prompt 的轻度同义改写 J
4. `prompt_01_paraphrase_a`：原始 prompt 的轻度同义改写 A
5. `prompt_02_paraphrase_b`：原始 prompt 的轻度同义改写 B
6. `prompt_03_paraphrase_c`：原始 prompt 的轻度同义改写 C
7. `prompt_05_paraphrase_e`：原始 prompt 的轻度同义改写 E
8. `prompt_06_paraphrase_f`：原始 prompt 的轻度同义改写 F
9. `prompt_08_paraphrase_h`：原始 prompt 的轻度同义改写 H
10. `prompt_09_paraphrase_i`：原始 prompt 的轻度同义改写 I

### 1. Label Selection Prompt
用于单轮分类任务（`CEI`, `CAP`, `CSA`, `CRA`）：
- 输入：一组 `context role -> target role`
- 输出：候选标签中的唯一标签

### 2. Multi-turn Label Selection Prompt
用于多轮分类任务（`DTC`, `DTR`）：
- 输入：整段对话的全部轮次
- 输出：最能反映全局主题/互动模式的唯一标签

### 3. Reasoning Evaluation Prompt
用于生成任务（`CER`, `CSR`, `CRR`）：
- 输入：上下文、目标回应、选定标签
- 输出：简洁解释，说明该标签为何适合该回应

## 固定候选标签

为避免运行时动态扫描数据集，我已经把 6 个分类任务的候选标签固定在代码配置里；大模型只能在这些范围内选择。

### `cei`
- `Challenge/Promotion`
- `Content Summary`
- `Emotional Response`
- `Guidance/Suggestion`
- `Insight/Interpretation`
- `Questioning/Exploration`
- `Relational Immediacy`
- `Support/Encouragement`

### `cap`
- `Negative`
- `Positive`

### `csa`
- `Anger`
- `Anticipation`
- `Disgust`
- `Fear`
- `Joy`
- `Sadness`
- `Surprise`
- `Trust`

### `cra`
- `Agreement/Affirmation`
- `Direct Emotional Expression`
- `Emotional Withdrawal`
- `Insight/Realization`
- `Intention to Act`
- `Problem Description`
- `Resistance/Rebuttal`
- `Self-Reflection`

### `dtc`
- `Career`
- `Education`
- `Emotion & Stress`
- `Family Relationship`
- `Love & Marriage`
- `Other`
- `Self-growth`
- `Sex`
- `Social Relationship`
- `Substance Use`

### `dtr`
- `Cognitive Behavioral Therapy`
- `Family Therapy`
- `Humanistic Therapy`
- `Integrative Therapy`
- `Other Therapies`
- `Postmodern Therapy`
- `Psychoanalytic Therapy`

生成任务 `cer` / `csr` / `crr` 分别继承 `csa` / `cei` / `cra` 的固定标签空间。

## Few-shot 机制

- `--shots 0` = 0-shot
- `--shots 3` = 3-shot
- `--shots N` = 从对应任务的训练集里自动抽取 N 条示例
- `--seed S` = 用种子 `S` 控制示例选择；同一个 `S` 可复现，不同 `S` 会得到不同的示例组合
- `--num_prompt P` = 按固定顺序测试前 `P` 个 prompt 版本；每个 prompt 会完整跑一轮实验，few-shot 逻辑保持不变
- `--num-workers W` = 控制并发请求数；同样的 seed 下，不同并发数不会改变 few-shot 示例本身

示例选择规则如下：
- 先从对应任务的 `train` 集读取示例
- 再按 `gold_label` 分桶
- 保持“按标签轮询”的总体策略
- 如果设置了 `--seed`：
  - 用 seed 决定标签轮询的起始位置
  - 用 seed 打乱每个标签桶内部的样本顺序
- 如果不设置 `--seed`：
  - 使用固定的标签排序顺序
  - 每个标签桶使用原始数据顺序

因此这套机制同时满足：
- **可复现**：同一个 seed 总会选到同一组 exemplars
- **可多次重复实验**：换不同 seed 可以得到不同 exemplars，从而统计平均值和方差

## 输出结构

每次运行会在 `infer/results/run_YYYYMMDD_HHMMSS/` 生成：

```text
run_YYYYMMDD_HHMMSS/
├── failed_requests.json
├── model_config.json
├── run_summary.json
├── prompt_04_paraphrase_d/
│   ├── run_summary.json
│   ├── cei/
│   │   ├── predictions.jsonl
│   │   ├── ref.json                # 仅在 shots > 0 时生成
│   │   └── summary.json
│   ├── cap/
│   ├── csa/
│   ├── cra/
│   ├── dtc/
│   ├── dtr/
│   ├── cer/
│   ├── csr/
│   └── crr/
├── prompt_07_paraphrase_g/
├── ...
└── prompt_09_paraphrase_i/
```

### 分类任务输出
- `prompt_id`
- `prompt_name`
- `gold_label`
- `predicted_label`
- `is_correct`
- `raw_response`
- `error`

分类任务的 `summary.json -> metrics` 会额外包含：
- `accuracy`
- `macro_f1`  ← 对应 `Macro F1-Score`
- `per_label`

### `model_config.json`
- `model.model_name`
- `model.base_url`
- `model.timeout_seconds`
- `model.api_key_configured`
- `inference_config.temperature`
- `inference_config.classification_max_tokens`
- `inference_config.reasoning_max_tokens`
- `inference_config.max_attempts`
- `inference_config.shots`
- `inference_config.seed`
- `inference_config.num_prompt`
- `inference_config.label_source`
- `task_ids`
- `prompt_variants`

### `ref.json`（仅非 0-shot）
- `task_id`
- `display_name`
- `shots`
- `seed`
- `model`
- `inference_config`
- `prompt_type`
- `prompt_variant`
- `system_prompt`
- `candidate_labels`
- `num_examples`
- `examples`

其中每个 `examples[i]` 包含：
- `example_index`
- `record`：结构化原始示例内容
- `user_message`：真正放进 prompt 的示例 user 消息
- `assistant_message`：真正放进 prompt 的示例 assistant 消息

### 生成任务输出
- `prompt_id`
- `prompt_name`
- `gold_label`
- `label_used`
- `reference_reasoning`
- `generated_reasoning`
- `raw_response`
- `error`

生成任务的 `summary.json -> metrics` 会包含：
- `rougeL_f1`  ← 对应 `ROUGE-L (R-L)`
- `bertscore_f1`  ← 对应 `BERTScore (FBERT)`
- `exact_match_rate`
- `avg_prediction_words`
- `avg_reference_words`
- `label_accuracy`（当 `label_source` 可比较时）

### `failed_requests.json`
- 记录所有达到最大重试次数后仍然失败的请求
- 包含失败条数、对应任务、prompt、record_id、最终错误、最终回答以及每次尝试历史

### `summary.json` / `run_summary.json`
- 都会显示：
  - `shots`
  - `seed`
  - `model`
  - `inference_config`
- prompt 级 `run_summary.json` 还会显示当前 `prompt_variant`
- 顶层 `run_summary.json` 会把所有 prompt 实验汇总到 `prompt_experiments`
- 因此你可以直接从结果文件中看到：
  - 使用的是哪个模型
  - 模型相关配置
  - few-shot 使用的 seed
  - 当前是哪一个 prompt 版本

## 数据来源

默认从仓库根目录的 `final_data/` 读取：
- `final_data/client/client_{train,test}.json`
- `final_data/counselor/counselor_{train,test}.json`
- `final_data/therapy/therapy_{train,test}.json`
- `final_data/topic/topic_{train,test}.json`

所以这套项目不依赖 `generate_model/final_data/` 的副本。
