# 面向 AI 写作场景的文本检测与改写对照研究

这里用中文问答考察三个问题。检测器会误报谁？同一份文字经过编辑，判定会不会改变？当“更像人写”与“保留原意”相冲突时，教师应核实哪些材料？

- 直接阅读 [实验与伦理报告](report/文本AI检测与改写对照实验报告.pdf) 或 [参考文献](REFERENCES.md)。
- 将项目下载到本地，双击 **review.html** 可以试用“稿间”。页面不需要服务器、账号或模型。
- [实验设计](PROTOCOL.md) 说明数据拆分、预先选择的处理及阈值。[标记模拟](MARKER.md) 给出独立教学实验的计数和理论值。
- 研究限于技术原理与受控验证。请勿用来隐瞒代写、消除版权溯源标记或自动处分学生。

## 已记录的结果

使用 620 对 HC3-Chinese 问答，训练、开发、测试各 400、100、120 对。分类正类是模型回答。在开发集用 100 份人类样本设阈值，再在相同的测试题上比较。表中百分数分别以各自类别的 120 份回答为分母。

| 方法 | 原文召回率 | 原文误报率 | 80 字符摘录召回率 | 80 字符摘录误报率 |
|---|---:|---:|---:|---:|
| 长度基线 | 73.3% | 5.8% | 0.0% | 0.0% |
| 文体回归 | 91.7% | 4.2% | 70.8% | 6.7% |
| 字二元组 | 100.0% | 7.5% | 98.3% | 12.5% |
| BERT 设定阈值 | 96.7% | 5.0% | 80.8% | 6.7% |
| 同一 BERT 默认阈值 | 96.7% | 5.0% | 80.0% | 5.0% |

![同题对照](figures/variants.png)

另有本地 Qwen 的 20 对生成和编辑文本。BERT 的 6 份阳转阴稿件中，AI 辅助审读认为 4 份明显偏离原意。全部 20 对均保留，包含表述错误、过度重复和编辑失败的记录。它们仅供分析，不应直接当作知识答案或操作建议。

部分上游人类回答的长度集中在约 200 个字符。外部模型训练语料可能与 HC3 重叠。测试数据不代表所有中文作业，分数也不是作者身份概率。报告第 9 页的三种模型文本比例是明确标记的假设情景。

## 离线演示

1. 打开 review.html，先看设计好的虚构打印队列示例。原稿为 5 分钟，修订稿为 6 分钟。对照示例记录，修正后核对提示会更新。
2. 选择“清空记录”后，可用自己有权处理的脱敏文字练习。记录来源和 AI 使用范围。工具只做规则提示，不提供自动代写、来源判断或降分功能。
3. 在“教师复核”中核对原文、截图及口述或书面说明。四类材料分别填写状态。两处矛盾可能同源，仍需人工确认。页面只提示下一步，无法判定作弊。
4. 如需保存，点“导出记录”。导出的 JSON 含文字和备注，不含图片、音频和附件名。刷新会清空页面。导入的记录可编辑，不应当成不可更改的证据。

## 复现实验

在项目根目录执行下列命令。记录环境为 Windows、Python 3.14.4、CPU。建议在副本中运行，脚本会更新对应输出。查看 PDF、HTML、CSV 无需安装依赖。

### 1. 用已保存的外部分数复算

公开仓库不含 HC3 正文。仅在缺少 data/base.jsonl 时先执行第一条下载命令。课程压缩包已带筛选样本，可跳过第一条。下载源和文件哈希均已固定，若网络受限可通过 python prepare_corpus.py --input 本地文件路径 提供相同的 open_qa.jsonl。

```powershell
python prepare_corpus.py
python -m pip install -r requirements.txt
python make_inputs.py
python detectors.py
python analyze.py
python watermark_lab.py
python plot_results.py
python -B -m unittest discover -s tests -v
```

预期为 1,200 条文本输入、6,000 条判定记录、20 行方法与条件组合、1,200 条标记模拟记录，7 项实验测试全部通过。BERT 的两种阈值共用相同分数。排版和标点条件可能产生与原文相同的文本，不把这些行解释为独立新增样本。绘图需安装微软雅黑或脚本列出的其他中文字体。

### 2. 重新运行外部模型（可选）

以下命令在项目目录下载并核验固定版本的量化权重和分词器，再做单条 CPU 推理。只需重算统计时不用下载。处理器和运行库差异可能导致浮点结果略有变化。analyze.py 会校验外部输入输出哈希，以免将旧分数套到新文本。

```powershell
python -m pip install -r requirements-model.txt
python external_detector.py --model-dir models/external --download --threads 4
python analyze.py
python plot_results.py
python -B -m unittest discover -s tests -v
```

### 3. 重做本地生成（可选）

查阅 [生成元数据](data/generation_info.json) 与 [资源链接](REFERENCES.md)。把 Q4_K_M 权重放在 models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf，把 llama.cpp b6672 的命令行程序及同版依赖放在 models/llm/bin。可用 --llm-dir 或 --cli 指向本机文件。生成脚本只运行固定的 20 题，不读取检测结果。

```powershell
python generate_pairs.py --pilot --out reproduction/pilot
python generate_pairs.py --out reproduction/main
```

两次输出独立保存在 reproduction 下，已有文件不会被覆盖。若新生成内容有差异，要重新审读再计算，不能套用原有审读标签。本次语义判断系 AI 辅助审读，尚无独立人工双评。

### 4. 检查离线界面（可选）

本机装有 Microsoft Edge 时可执行下列两条命令。测试只使用临时合成材料，不需要真人录音。屏幕尺寸测试为模拟视口。

```powershell
python -m pip install playwright==1.60.0
python tests/check_ui.py
```

37 个检查点的记录见 [tests/ui_cases.csv](tests/ui_cases.csv)。它们用于验证交互和本地数据处理，未对教学成效做统计推断。

## 数据和文件索引

| 路径 | 内容与读法 |
|---|---|
| data/corpus_info.json、prepare_corpus.py | 语料来源、过滤计数、索引、去重规则、许可、版本与 620 个题号 |
| data/base.jsonl、data/eval_inputs.jsonl | 课程包里的配对材料与实际待测文本，公开版可用脚本重建 |
| data/paired_pilot.jsonl、data/paired_rewrites.jsonl | 预试验与正式 Qwen 输出，含原始输出和终止标记 |
| data/rewrite_audit.csv | 每题语义保留情况及具体理由。保留、部分保留、明显偏移和无有效改写为四种可选类别 |
| outputs/baselines.csv、external_scores.csv | 以 uid 对齐的三基线与 BERT 分数，同目录 info 文件记录参数及环境 |
| outputs/predictions.csv、thresholds.csv | 每份文本的分数、阈值及 positive 判定。1 表示阳性，0 表示阴性 |
| outputs/metrics.csv、errors.csv | 每组混淆矩阵、准确率、精确率、召回率、F1、误报率、漏报率、AUC、Wilson 区间及原文错误明细 |
| outputs/paired_changes.csv | 配对翻转、实际变化数、百分点评估及区间。kind 为 human 时表示误报变化，ai 时表示召回变化 |
| outputs/qwen_changes.csv、qwen_audit_join.csv | 全部 20 对及语义保留子集汇总，每题四种方法的变化 |
| outputs/base_rates.csv | 1%、10%、50% 三种情景的期望数量和精确率 |
| data/marker_examples.jsonl、outputs/marker_*.csv | 自编材料、二项尾概率和 3 组统计标记识别结果 |
| figures/、report/ | 四张统计图、两张工具截图和课程报告 |

表中率为 0 至 1 的小数，后缀 _pp 表示百分点。分母为零时精确率留空。id 为题号，uid 由题号、来源、条件构成。样本类型为 human、ai、qwen，条件为 original、layout、punctuation、excerpt、edited。

## 许可与披露

项目代码使用 [MIT 许可](LICENSE)。语料、权重和文献各自遵循原来源的条款，详见 [数据说明](data/NOTICE.md)。AI 参与了程序编写、拟题、语义审读与文档整理，实测结果来自本地脚本。请勿将个人导出记录、非公开作业或模型权重提交到公开仓库。
