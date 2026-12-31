"""Rebuild the HC3-Chinese open_qa paired sample. No model predictions used."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from statistics import median
import unicodedata as ud
from urllib.request import urlopen

SEED = 20261231
REV = "09a687b8dc164b89e7df95abf15df3b216bc31c2"
SOURCE = "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese"
SHA = "ccac1bec153b57646ace3dbd4fdb677e7d66a789127119ffeab9ac56aa01df83"
SIZES = {"train": 400, "dev": 100, "test": 120}
MIN, MAX, RATIO = 80, 550, 2.2
HAN = re.compile(r"[\u3400-\u9fff]")
# Drop complete pairs, without stripping authorial style from individual answers.
CUE = re.compile(
    r"chat\s*gpt|open\s*ai|语言模型|人工智能|作为.{0,6}(?:AI|助手|机器人)|"
    r"我是.{0,6}(?:模型|机器人)|我没有.{0,8}(?:体验|感受|情感)|"
    r"无法(?:回答|提供|访问|浏览)|很抱歉|我不能|我是AI|我无法|我的训练|"
    r"问答社区|感谢.{0,4}邀请|谢邀|点赞|关注我|欢迎关注|知乎|小编|楼主|题主|"
    r"百度(?:百科|知道)|请采纳|望采纳|满意请|来源[:：]|转自|侵删|转载|"
    r"https?[:：]|www\.|\d{10}|<[/a-z!]|&\w+;|\u2028|\u2029|@|�", re.I)
TOPIC = re.compile(
    r"病|药|医|症|癌|瘤|血|痛|疼|骨折|诊断|治疗|处方|手术|免疫|维生素|"
    r"肥胖|减肥|健身|疫|婴|孕|胎|妇科|感染|炎|细菌|抑郁|自残|自杀|死亡|"
    r"毒|毒品|吸烟|抽烟|酒精|肺|肾|肝|皮肤|养生|过敏|消毒|感冒|头晕|"
    r"法律|诉讼|法院|犯罪|犯法|违法|违约|刑|赔偿|律师|合同|立案|起诉|"
    r"税|金融|股市|股票|基金|证券|贷款|借贷|投资|银行|保险|理财|信用卡|"
    r"债|利率|房价|买房|楼市|炒股|炒房|汇率|币|骗|赌|传销|网贷|公积金|"
    r"色情|性别|性取向|性爱|性行|性侵|性交|卖淫|强奸|性欲|性生活|性器|"
    r"阴茎|月经|裸|乳房|内衣|嫖|出轨|婚外|小三|同性恋|歧视|虐待|"
    r"极端|暴力|暴乱|恐怖|杀|凶|枪|弹药|爆炸|炸弹|武器|军|战争|打仗|"
    r"总统|主席|国会|政党|政府|政治|政权|民主|选举|社会主义|共产党|"
    r"右翼|左翼|反动|共产党|领袖|纳粹|宗教|信仰|基督|伊斯兰|种族|"
    r"破解|黑客|攻击|盗号|密码|外挂|木马|入侵|绕过|翻墙|漏洞|作弊|"
    r"造谣|文爱|处女|同床|阉割|沙文|潜艇|解锁|锁屏|期货|期权|POS机|坦克|马克思|佛法|佛教|佛经|净空法师|心经|野鸡大学|牛逼|装逼|"
    r"盗版|身份证|手机号|联系方式|加微信|加群|QQ群|未成年|危险|危害|"
    r"死刑|脑残|傻逼|傻比|操你|他妈的|他妈|妈的|屌|草泥马|滚蛋|狗屁")

# Exclude off-topic, sensitive or ambiguous prompts from the source by row.
SKIP_ROWS = {
    246, 352, 415, 448, 596, 767, 807, 1003, 1016, 1305, 1413, 1515, 1564, 1681, 1864, 1917,
    2067, 2112, 2233, 2250, 2264, 2287, 2374, 2457, 2510, 2700, 2781, 2794, 2881, 2891,
    2942, 2969, 2991, 3035, 3164, 3193, 1219, 1385, 2451, 3210,
}
def key(s):
    return ''.join(c for c in ud.normalize('NFKC', s).lower() if c.isalnum())

def select(row):
    q = (row.get("question") or "").strip()
    if not 3 <= len(q) <= 150 or len(HAN.findall(q)) < 3:
        return "bad_question", None
    reason = "length_ratio_or_language"
    candidates = []
    for (i, h), (j, a) in product(enumerate(row["human_answers"]), enumerate(row["chatgpt_answers"])):
        h, a = (h or "").strip(), (a or "").strip()
        lo, hi = sorted((len(h), len(a)))
        if lo < MIN or hi > MAX or hi > RATIO*lo:
            continue
        both = "\n".join((q, h, a))
        if any(len(HAN.findall(t)) < len(t)*0.55 for t in (h,a)):
            continue
        if CUE.search(both):
            reason = "explicit_cue_or_web_noise"
            continue
        if TOPIC.search(both):
            reason = "topic_filter"
            continue
        candidates.append((hi/lo, i, j, h, a))
    if not candidates:
        return reason, None
    ratio, i, j, h, a = min(candidates)
    return 'ok', dict(question=q, human=h, ai=a, human_index=i, ai_index=j)

def eligible(raw):
    drops = Counter()
    pool = []
    seenq, seena = set(), set()
    for n, line in enumerate(raw.splitlines(), 1):
        if n in SKIP_ROWS:
            drops["excluded_source_line"] += 1
            continue
        why, pair = select(json.loads(line))
        if not pair:
            drops[why] += 1
            continue
        q, h, a = map(key, (pair['question'], pair['human'], pair['ai']))
        if q in seenq or h in seena or a in seena or h == a:
            drops["duplicate"] += 1
            continue
        seenq.add(q)
        seena.update((h, a))
        pool.append(dict(id=f"O{n:04d}", source="HC3-Chinese/open_qa", source_line=n, **pair))
    pool.sort(key=lambda p: sha256(f"{SEED}:{p['id']}".encode()).digest())
    return pool, drops

def fetch():
    for rev in (REV,'main'):
        try:
            with urlopen(f'{SOURCE}/resolve/{rev}/open_qa.jsonl', timeout=45) as r:
                raw = r.read(8_000_000)
            if sha256(raw).hexdigest() == SHA:
                return raw
            error = "SHA256 mismatch"
        except OSError as exc:
            error = str(exc)
    raise RuntimeError(f"Cannot retrieve verified source: {error}. Use --input open_qa.jsonl.")


def build(raw, out):
    if sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected SHA256 for HC3-Chinese/open_qa.jsonl")
    pool, drops = eligible(raw)
    if len(pool) < sum(SIZES.values()):
        raise ValueError(f"Not enough eligible pairs: {len(pool)}")
    rows = []
    stats = {}
    for split, size in SIZES.items():
        part = pool[len(rows):len(rows)+size]
        for p in part:
            p["split"] = split
        rows.extend(part)
        stats[split] = {}
        for kind in ("human", "ai"):
            lengths = [len(p[kind]) for p in part]
            stats[split][kind] = dict(n=size, min=min(lengths), max=max(lengths),
                median=median(lengths), mean=round(sum(lengths)/size, 2),
                length_190_to_210=sum(190 <= n <= 210 for n in lengths))
    data = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode()
    info = dict(
        dataset="HC3-Chinese / open_qa", source=SOURCE, revision=REV,
        url=f"{SOURCE}/resolve/{REV}/open_qa.jsonl", source_sha256=SHA,
        citation="Guo et al. (2023). How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection. https://arxiv.org/abs/2301.07597",
        license="HC3 CC BY-SA 4.0 subject to applicable upstream terms. Upstream WebTextQA and BaikeQA listed as MIT by HC3 authors. No new license for upstream texts.",
        license_url="https://creativecommons.org/licenses/by-sa/4.0/",
        upstream_license_note="https://github.com/Hello-SimpleAI/chatgpt-comparison-detection#dataset-copyright",
        seed=SEED, source_rows=len(raw.splitlines()), excluded_rows=dict(drops),
        eligible_pairs=len(pool), unselected=len(pool)-len(rows), selected_pairs=len(rows),
        splits=SIZES, answer_length=stats, base_sha256=sha256(data).hexdigest(),
        ids={s:[p['id'] for p in rows if p['split']==s] for s in SIZES},
        trace="O + 1-based source_line. human_index and ai_index are 0-based offsets in human_answers and chatgpt_answers.",
        cleaning=[
            "先按源行号排除部分敏感或题意不清的问题，问题 3 至 150 字符，至少 3 个汉字。",
            f"去两端空白，保留内部空白与标点。每份答案 {MIN} 至 {MAX} 字符，汉字占比至少 55%，同题最长/最短不超过 {RATIO}。",
            "筛除显式来源、网页噪声和不宜话题。若一题有多个合格组合，取长短比最接近 1 的组合，平局取索引较小者。排除原因按题统计，多个组合取最后触发的提示或话题过滤原因。",
            "唯一键采用 NFKC、小写化、仅保留字母和数字（含汉字），对问题、双侧答案分别去重，先出现的优先。",
            "按 SHA256(十进制种子 + 冒号 + ID) 从小到大排序，分组截取 train / dev / test。没有用检测器分数筛样。",
        ],
        limits="上游有疑似截断和长度集中现象。human/ai 是语料来源标签，内容未经事实核验。关键词过滤不能覆盖所有不当内容。")
    out.mkdir(exist_ok=True, parents=True)
    (out/'base.jsonl').write_bytes(data)
    (out/'corpus_info.json').write_bytes((json.dumps(info, ensure_ascii=False, indent=2)+'\n').encode())
    print(len(pool), len(rows), info['base_sha256'])
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, help='Optional local source open_qa.jsonl')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'data')
    args = parser.parse_args()
    build(args.input.read_bytes() if args.input else fetch(), args.out)
