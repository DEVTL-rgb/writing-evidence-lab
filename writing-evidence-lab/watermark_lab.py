"""只对自建的“交换日”句库进行统计标记模拟，不能识别外部文本水印。"""
import csv
import json
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SEED = 20261231
PAIRS = 200
GROUPS = (("ordinary", 0.5), ("marked", 0.8))
CONDITIONS = ("original", "layout", "excerpt")
# 一个句位只有 A、B 两个合法选项。B 是预先指定的计数对象。
SLOTS = (
    ("周六一早，我到校门口等小周", "周六早晨，我到校门口等小周"),
    ("他骑着一辆蓝色单车", "他骑着一辆蓝色自行车"),
    ("车筐里放着两卷胶带", "车筐里装着两卷胶带"),
    ("我们一起去图书馆前的空地布置场地", "我俩一起去图书馆前的空地布置场地"),
    ("今天是学校的旧书交换日", "今天是学校举办旧书交换活动的日子"),
    ("树下已经摆好了六张桌子", "树下已经摆着六张桌子"),
    ("我拿抹布擦了擦桌面", "我用抹布擦了擦桌面"),
    ("小周去借了几把椅子", "小周借来了几把椅子"),
    ("我把登记表放在最左边", "我把登记表放在了最左边"),
    ("桌角贴了一张黄色的便签", "桌角贴着一张黄色的便签"),
    ("便签上写着换书的步骤", "便签上写着换书的流程"),
    ("八点半，第一位同学到了", "八点半，第一位同学来了"),
    ("她带来一本植物图鉴", "她带来了一本植物图鉴"),
    ("书里夹着一片银杏叶", "书里夹了一片银杏叶"),
    ("我问她要不要留下这片叶子", "我问她想不想留下这片叶子"),
    ("她笑着说可以送给下一位读者", "她笑着说可以送给下一个读者"),
    ("九点以后，人渐渐多了起来", "九点以后，人慢慢多了起来"),
    ("队伍一直排到台阶旁", "队伍一直排到了台阶旁"),
    ("我们临时又开了一个登记点", "我们临时又增设了一个登记点"),
    ("有同学想找一本入门的摄影书", "有位同学想找一本入门的摄影书"),
    ("我在第二张桌上找到了一本", "我在第二张桌子上找到了一本"),
    ("封面有点旧，里面却很干净", "封面有些旧，里面却很干净"),
    ("他翻了几页就决定换走它", "他翻了几页便决定换走它"),
    ("快到中午时，天上飘起了小雨", "临近中午时，天上飘起了小雨"),
    ("大家赶紧把书装进纸箱", "大家连忙把书装进纸箱"),
    ("我们把箱子搬到了走廊里", "我们把箱子搬进了走廊"),
    ("幸好没有一本书被淋湿", "好在没有一本书被淋湿"),
    ("雨只下了十来分钟", "雨只下了十多分钟"),
    ("午饭后，我们又把书摆了出来", "吃过午饭，我们又把书摆了出来"),
    ("下午来的人少了一些", "下午来的人少了些"),
    ("我也抽空挑了一本游记", "我也抽空选了一本游记"),
    ("作为交换，我留下一本短篇小说集", "作为交换，我留下了一本短篇小说集"),
    ("三点整，活动结束了", "到了三点整，活动结束了"),
    ("我们对照登记表清点余下的书", "我们对照登记表清点剩下的书"),
    ("还有七本书没换出去", "还有七本书没有换出去"),
    ("书主们都同意把它们捐给读书角", "书主们都愿意把它们捐给读书角"),
    ("小周负责把书送过去", "小周负责把这些书送过去"),
    ("我留下来收拾桌椅", "我留下来整理桌椅"),
    ("离开前，我又检查了一遍地面", "走之前，我又检查了一遍地面"),
    ("回宿舍的路上，我和小周约好下次再来", "回宿舍途中，我和小周约好下次再来"),
)


def render(draws, probability):
    """仅生成阶段使用选择概率，两个组复用同一组随机数。"""
    return "".join(pair[int(u < probability)] + "。" for pair, u in zip(SLOTS, draws))


def versions(original):
    sentences = original.removesuffix("。").split("。")
    paragraphs = ["　　" + "。".join(sentences[i:i+5]) + "。" for i in range(0, 40, 5)]
    return {"original": original, "layout": "\n".join(paragraphs),
            "excerpt": "。".join(sentences[:12]) + "。"}


def detect(text):
    """只接收课堂句库文本。检测时逐句回读，不访问组标签或随机数。"""
    clean = "".join(text.split())
    phrases = clean.removesuffix("。").split("。")
    n = len(phrases)
    if n not in (12, 40) or not clean.endswith("。"):
        raise ValueError("只接受课堂句库生成的 12 或 40 句材料")
    hits = 0
    for i, phrase in enumerate(phrases):
        if phrase not in SLOTS[i]:
            raise ValueError(f"第 {i+1} 句不在本实验句库内")
        hits += int(phrase == SLOTS[i][1])
    # H0: X ~ Binomial(n, 0.5). 用整数比较实现 p <= 0.01。
    numerator = sum(math.comb(n, k) for k in range(hits, n + 1))
    denominator = 2 ** n
    return dict(slots=n, hits=hits, p_value=numerator / denominator,
                positive=int(100 * numerator <= denominator))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run():
    assert len(SLOTS) == 40 and all(a != b for a, b in SLOTS)
    rng = random.Random(SEED)
    data, out = ROOT / "data", ROOT / "outputs"
    data.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    samples = data / "marker_examples.jsonl"
    with samples.open("w", encoding="utf-8", newline="\n") as dst:
        for i in range(1, PAIRS + 1):
            draws = [rng.random() for _ in SLOTS]
            for group, p in GROUPS:
                for cond, text in versions(render(draws, p)).items():
                    row = dict(uid=f"M{i:03d}|{group}|{cond}", pair_id=i,
                               group=group, condition=cond, text=text)
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")

    trials = []
    with samples.open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            text = row.pop("text")
            trials.append({**row, **detect(text)})
    assert len({r["uid"] for r in trials}) == len(trials) == PAIRS * 6
    write_csv(out / "marker_trials.csv", trials)

    metrics = []
    for condition in CONDITIONS:
        rows = [r for r in trials if r["condition"] == condition]
        tp, fp = (sum(r["positive"] for r in rows if r["group"] == group)
                  for group in ("marked", "ordinary"))
        metrics.append(dict(condition=condition, slots=rows[0]["slots"], n=PAIRS,
                            tp=tp, fp=fp, tn=PAIRS-fp, fn=PAIRS-tp, tpr=tp/PAIRS, fpr=fp/PAIRS))
    write_csv(out / "marker_metrics.csv", metrics)
    for result in metrics:
        print(result)


if __name__ == "__main__":
    run()
