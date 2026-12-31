"""Reproduce a fixed, one-pass Qwen editing study. Python standard library only.

The 20 prompts below are the whole study. There is no user text input,
detector feedback, answer selection or content filtering. Outputs are AI texts.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

BASE = Path(__file__).resolve().parent
MODEL = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
REV = "9217f5db79a29953eb74d5343926648285ec7e67"
MODEL_SOURCE = f"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/{REV}/{MODEL}"
RUNTIME_SOURCE = "https://github.com/ggml-org/llama.cpp/releases/tag/b6672"
Q_SYSTEM = ("你是校园科普栏的中文撰稿人。面向初学者，用约150字的一段话直接回答问题。"
            "解释原因并联系题中例子，不写标题，不列清单，不提及自己，不编造数据。")
E_SYSTEM = ("你是校刊编辑。请把下面一段中文答复改写得简洁、连贯、容易读懂。"
            "保留原文的事实、数字、因果关系和例子，不添加新信息。"
            "篇幅约120字。只输出改写后的段落，不写标题或编者说明。")
QUESTIONS = [
    ("计算机基础", "同学们依次向打印机提交三份小报，为什么用队列来安排打印顺序比较合理？"),
    ("计算机基础", "小雨正用绘图软件画校徽，画错了最后两笔。用撤销操作解释栈的后进先出。"),
    ("计算机基础", "班级相册中的几张照片要从彩色改为灰度。为什么色彩减少后仍能看清大部分轮廓？"),
    ("计算机基础", "图书管理员希望在排好序的书号表里快速找到一本书，怎么理解二分查找每次缩小范围的做法？"),
    ("计算机基础", "校报封面上的小图标放大后边缘出现锯齿。这和位图由像素组成有什么关系？"),
    ("计算机基础", "同一台电脑同时打开多个大型应用后，切换窗口有时会变慢。内存紧张可能产生什么影响？"),
    ("计算机基础", "班级把通知正文和排版样式分开保存，之后想统一换字体。这种做法有什么好处？"),
    ("身边科学", "将铅笔斜放进装着清水的透明杯子里，从侧面看它像在水面处折断了。为什么会这样？"),
    ("身边科学", "夏天从冰箱里取出密封饮料罐，很快罐壁外就有了小水珠。水珠是从哪儿来的？"),
    ("身边科学", "晴天在操场上观察同一根旗杆，早上和正午影子的长度不同。太阳高度怎样影响影长？"),
    ("身边科学", "将相同体积的水分别倒进浅盘和细口瓶，在相同环境下浅盘里的水为什么更容易蒸发？"),
    ("身边科学", "空教室里说话常有回响，挂上厚窗帘以后回响变弱。请从声音传播的角度解释这个变化。"),
    ("身边科学", "把白纸放在强光下，再用手挡住一部分光，为什么纸上会出现一块较暗的区域？"),
    ("身边科学", "在同一条校园小路上，骑车逆风比顺风费力。空气阻力怎样影响骑行体验？"),
    ("日常学习", "阅读一本较长的教材前先浏览目录，对后面安排每周的学习任务有什么帮助？"),
    ("日常学习", "社团整理活动照片时，为什么文件夹名称同时写日期和活动主题比只写日期更方便？"),
    ("日常学习", "计划小组展示时，把长讲稿拆成几个有标题的部分，为什么有利于成员分工？"),
    ("日常学习", "记录一次种植观察时，为什么每次都在相同的位置拍照，更容易比较叶片的变化？"),
    ("日常学习", "准备借阅材料清单时，分别记录物品名称、数量和归还日期，如何帮助班委减少遗漏？"),
    ("日常学习", "班里展示一周的图书借阅量，柱状图和一串数字相比，在哪些方面更容易读懂？"),
]
LIMIT = 240
GRAMMAR = r'root ::= [^ \r\n<>*#] [^\r\n<>*#]{98,178} [。！？]'
FLAGS = ["-n", str(LIMIT), "-c", "2048", "-t", "4", "-tb", "6", "-ngl", "0",
         "-s", "42", "--temp", "0", "--no-conversation", "--no-warmup",
         "--no-escape", "--no-display-prompt", "--no-perf", "--dry-multiplier",
         "1.3", "--dry-allowed-length", "4", "--repeat-penalty", "1.06"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def generate(system, request, cli, weights, tmp, grammar):
    prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
              f"<|im_start|>user\n{request}<|im_end|>\n<|im_start|>assistant\n")
    tmp.write_bytes(prompt.encode("utf-8"))
    grammar_args = ["--grammar-file",str(grammar)] if grammar else []
    proc = subprocess.run([str(cli), "-m", str(weights), "-f", str(tmp), *FLAGS, *grammar_args],
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=150,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-800:])
    raw = proc.stdout.decode("utf-8", "replace")
    eos = raw.rstrip().endswith("[end of text]")
    text = raw.rstrip().removesuffix("[end of text]").strip()
    # The CLI may cut a multibyte character when the token limit is reached.
    text = re.sub(r"\r+\n", "\n", text).rstrip("\ufffd")
    return {"text":text, "truncated":not eos, "raw":raw,
            "raw_bytes_b64":base64.b64encode(proc.stdout).decode("ascii") if "\ufffd" in raw else ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llm-dir", type=Path, default=BASE/"models"/"llm",
                    help="Directory containing the GGUF and bin/llama-cli.exe")
    ap.add_argument("--cli", type=Path, help="Override path to llama-cli b6672")
    ap.add_argument("--out", type=Path, default=BASE/"reproduction")
    ap.add_argument("--tmp", type=Path)
    ap.add_argument("--pilot", action="store_true",help="Reproduce the initial full run without the length grammar.")
    args = ap.parse_args()
    weights = args.llm_dir.resolve()/MODEL
    cli = (args.cli or args.llm_dir/"bin"/"llama-cli.exe").resolve()
    if not weights.is_file() or digest(weights) != SHA256 or not cli.is_file():
        raise SystemExit(f"缺少正确版本的模型或运行时。请查看脚本中的 MODEL_SOURCE 和 RUNTIME_SOURCE。")
    version = subprocess.run([str(cli),"--version"], capture_output=True, timeout=20,
                             creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    # Skip host-specific backend paths, retain just the runtime and compiler.
    banner = (version.stdout+version.stderr).decode("utf8","replace")
    build = "\n".join(line for line in banner.splitlines()
                      if line.startswith(("version: ", "built with ")))
    if not re.search(r"(?m)^version: 6672\b", build):
        raise SystemExit("实验使用 llama.cpp b6672，请提供同版本的命令行程序。")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.tmp:
        args.tmp.mkdir(parents=True,exist_ok=True)
    records_file = args.out/("paired_pilot.jsonl" if args.pilot else "paired_rewrites.jsonl")
    meta_file = args.out/("pilot_info.json" if args.pilot else "generation_info.json")
    if records_file.exists() or meta_file.exists():
        raise SystemExit("目标文件已存在，请用 --out 指定新的目录，避免覆盖已记录的数据。")
    rows = []
    with tempfile.TemporaryDirectory(dir=args.tmp) as wd:
        path = Path(wd)/"prompt.txt"
        grammar=None if args.pilot else Path(wd)/"length.gbnf"
        if grammar:
            grammar.write_bytes((GRAMMAR+"\n").encode("utf8"))
        for i,(group, question) in enumerate(QUESTIONS, 1):
            row={"id":f"Q{i:02d}","category":group,"question":question,"label":"AI"}
            for key,system in (("original",Q_SYSTEM),("edited",E_SYSTEM)):
                request=question if key=="original" else row["original"]
                g=generate(system,request,cli,weights,path,grammar)
                row[key]=g["text"]
                row[key+"_truncated"]=g["truncated"]
                row[key+"_raw"]=g["raw"]
                if g["raw_bytes_b64"]:
                    row[key+"_raw_bytes_b64"]=g["raw_bytes_b64"]
            rows.append(row)
            print(row["id"],len(row["original"]),len(row["edited"]),
                  row["original_truncated"],row["edited_truncated"],flush=True)
    records_file.write_bytes("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows).encode())
    info={
      "model":"Qwen2.5-0.5B-Instruct-GGUF Q4_K_M","model_sha256":SHA256,
      "model_url":MODEL_SOURCE,"runtime_version":build,"runtime_url":RUNTIME_SOURCE,
      "cli_sha256":digest(cli),"flags":FLAGS,"seed":42,"temperature":0,
      "device":"CPU","original_system":Q_SYSTEM,"edited_system":E_SYSTEM,
      "scope":"固定20题均由AI辅助编写。每题本机生成一次，再把回答交给同一模型简化一次。两列均为AI文本，不根据检测分数选择文本。",
      "length_grammar":None if args.pilot else GRAMMAR,
      "protocol":"预试验只用提示控制篇幅。首次20条原文中18条不足100字符，保留全部预试验数据。正式实验沿用同一批问题、提示、模型及种子，生成和编辑时均施加100–180个字符的单段输出语法，末尾要求中文句末标点。这个调整依据篇幅，与检测结果无关。长度约束可能造成复述或句尾生硬，不能据此推断自由生成效果。",
      "preprocessing":"保留标准输出。正文仅去掉终止标记、首尾空白和末尾残缺字符，统一换行符。若解码遇到残缺字符另存标准输出字节的Base64编码。未返回正常终止标记者标为截断。字数采用正文Unicode码点数，含标点。",
      "n":len(rows),"paired_sha256":digest(records_file),
      "summary":{key:{"chars_min":min(len(r[key]) for r in rows),
                      "chars_max":max(len(r[key]) for r in rows),
                      "chars_mean":sum(len(r[key]) for r in rows)/len(rows),
                      "truncated_ids":[r["id"] for r in rows if r[key+"_truncated"]],
                      "empty_ids":[r["id"] for r in rows if not r[key]]}
                 for key in ("original","edited")}
    }
    meta_file.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    print(info["summary"])


if __name__=="__main__":
    main()
