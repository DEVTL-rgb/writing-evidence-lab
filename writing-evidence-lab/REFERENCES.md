# 参考文献与实验资源

本项目直接使用了 [2] 的语料、[3] 的量化检测器和 [9] 的本地生成环境。其余条目用于说明研究背景、方法原理与伦理边界。论文年份取自出版记录或首次预印时间，模型版本年份取自相应仓库的提交记录。

### [1] HC3 的研究设计

Biyang Guo, Xin Zhang, Ziyuan Wang, Minqi Jiang, Jinran Nie, Yuxuan Ding, Jianwei Yue, Yupeng Wu. 2023. [How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection](https://arxiv.org/abs/2301.07597). arXiv:2301.07597.

原论文介绍了人类和 ChatGPT 回答的来源、语言差异与检测实验。本项目沿用同题比较思路，另行筛选数据和划分训练集、开发集及测试集。

### [2] HC3 中文问答数据 · 实测

Hello-SimpleAI（Guo 等）. 2023. [HC3-Chinese](https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese). Hugging Face Datasets. [本次使用的 open_qa.jsonl](https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/blob/09a687b8dc164b89e7df95abf15df3b216bc31c2/open_qa.jsonl).

实验从中文开放问答中筛选 620 对回答，保留来源标签，并派生排版、标点和摘录版本。文件哈希和筛选计数见 `data/corpus_info.json`。

数据卡标注 [CC BY-SA 4.0（署名、相同方式共享）](https://creativecommons.org/licenses/by-sa/4.0/)。[作者在 GitHub 的数据授权说明](https://github.com/Hello-SimpleAI/chatgpt-comparison-detection#dataset-copyright)列出中文 open_qa 的上游为 WebTextQA 与 BaikeQA，表中标注 MIT，并说明更严格的上游条款优先。若分发改编数据，应保留来源、说明改动并遵守适用许可。代码许可不替代数据许可。

### [3] 中文 BERT 检测器 · 实测

Eslzzyl. 2026. [aigc-detector-zh-onnx](https://huggingface.co/Eslzzyl/aigc-detector-zh-onnx). [本次使用的量化版本](https://huggingface.co/Eslzzyl/aigc-detector-zh-onnx/tree/e6c77fd62955fac134e76deb5396806f6d35fd30). 原模型为 yuchuantian. 2025. [AIGC_detector_zhv3](https://huggingface.co/yuchuantian/AIGC_detector_zhv3).

实际运行的是 INT8 动态量化版本，未另行运行原始权重。按模型卡采用第二列（下标 1）的 AI 类 softmax 分值，默认规则为分值严格大于 0.5。模型训练集详情不足，无法排除与 HC3 重叠。文件校验值、推理环境和耗时见 `outputs/external_info.json`。

### [4] 零样本检测原理

Eric Mitchell, Yoonho Lee, Alexander Khazatsky, Christopher D. Manning, Chelsea Finn. 2023. [DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature](https://proceedings.mlr.press/v202/mitchell23a.html). ICML, PMLR 202, 24950–24962.

该研究利用语言模型对原文及邻近文本的对数概率变化进行判别，可用于理解零样本检测与监督分类的区别。本项目没有运行 DetectGPT。

### [5] 文本改写与检测可靠性

Vinu Sankar Sadasivan, Aounon Kumar, Sriram Balasubramanian, Wenxiao Wang, Soheil Feizi. 2023. [Can AI-Generated Text be Reliably Detected?](https://arxiv.org/abs/2303.11156). arXiv:2303.11156，2025 年修订至 v4。

论文讨论文本改写对多种检测方法的影响。本项目只做预先指定的对照和一次简洁化编辑，不根据检测结果筛选改写版本。

### [6] 生成阶段的统计水印

John Kirchenbauer, Jonas Geiping, Yuxin Wen, Jonathan Katz, Ian Miers, Tom Goldstein. 2023. [A Watermark for Large Language Models](https://proceedings.mlr.press/v202/kirchenbauer23a.html). ICML, PMLR 202, 17061–17084.

论文说明生成时引入统计偏好、检测时检验累计信号的原理。本项目的 [无密钥句库模拟](MARKER.md) 为独立教学示例，未复现论文算法，也未对第三方水印进行操作。

### [7] 误报与群体公平

Weixin Liang, Mert Yuksekgonul, Yining Mao, Eric Wu, James Zou. 2023. [GPT detectors are biased against non-native English writers](https://arxiv.org/abs/2304.02819). arXiv:2304.02819.

该文研究英语母语和非母语写作者之间的误报差异。它为检查群体公平性提供依据，其误报率不能直接套用于中文学生。本项目未收集学生母语等个人属性。

### [8] 教学处置与隐私

Vanderbilt University, Brightspace. 2023-08-16. [Guidance on AI Detection and Why We’re Disabling Turnitin’s AI Detector](https://www.vanderbilt.edu/brightspace/2023/08/16/guidance-on-ai-detection-and-why-were-disabling-turnitins-ai-detector/).

这份教学说明讨论误报、学生数据隐私以及与学生沟通的必要性。项目据此提出教师复核建议，未测试 Turnitin。该校当时的决定仅作案例，具体课程以本校规定为准。

### [9] Qwen 本地生成与编辑 · 实测

Qwen Team. 2024. [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF). [Q4_K_M 版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf). ggml-org 与 llama.cpp 贡献者. 2025-10-02. [llama.cpp b6672](https://github.com/ggml-org/llama.cpp/releases/tag/b6672).

同一模型在本地 CPU 上针对 20 个固定问题各生成一次答复，再进行一次简洁化编辑。两版都属于模型文本，只能评估阳性率和配对变化。提示词、输出约束、运行参数与哈希见 `data/generation_info.json`。
