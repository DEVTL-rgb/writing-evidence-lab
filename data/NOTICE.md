# 数据来源与使用范围

## 公开问答

课程包内 base.jsonl 及 eval_inputs.jsonl 中以 O 开头的记录来自 Guo 等人发布的 [HC3-Chinese](https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese)，使用 open_qa 子集。原作者、年份和版本见 [参考文献 1、2](../REFERENCES.md)。本项目对公开问答做了筛选、去重、配对、切分，并另存排版、标点与摘录条件。未改动原始类别标注。追溯可用 source_line（从 1 起）以及两个答案索引（从 0 起）。网络问答未经事实审查，请不要当成操作指南。

上述材料沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 及适用的上游条款。保留署名、变更说明和许可。HC3 项目列出的中文开放问答上游为 WebTextQA 和 BaikeQA，详见[作者说明](https://github.com/Hello-SimpleAI/chatgpt-comparison-detection#dataset-copyright)。公开代码目录不附带这些问答正文。准备脚本只从指定来源取得语料并核验哈希。

## 自建材料

Q 开头的题号为本项目的固定问答，原答和改写均由 Qwen 在本机生成，审读说明为 AI 辅助判断。模型输出可能有事实、文字和操作错误，只作实验样本。M 开头的材料由自编句库与固定随机数生成，不涉及真实版权标记。页面中的打印示例、临时截图与静音测试材料均为虚构或程序生成。

模型链接、版本、校验信息见 generation_info.json 与 ../outputs/external_info.json。本项目不分发模型、运行时或第三方软件，代码许可不将第三方资源重新授权。不要向项目目录放入带有个人信息的草稿、作业、录音或导出的复核 JSON。
