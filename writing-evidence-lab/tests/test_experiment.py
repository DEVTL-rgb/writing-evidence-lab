"""不依赖模型包或网络的交叉检查。从项目根目录运行 python -m unittest discover -s tests -v。"""
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import fmean, pstdev
import unicodedata
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODELS = ('length', 'style', 'bigram', 'bert', 'bert_default')
VARIANTS = ('original', 'layout', 'punctuation', 'excerpt')
KINDS = ('human', 'ai')


def lines(path):
    return [json.loads(x) for x in (ROOT / path).read_text(encoding='utf-8-sig').splitlines() if x.strip()]


def metadata(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8-sig'))


def table(name):
    with (ROOT / 'outputs' / name).open(encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))


def normalized(t):
    return ''.join(c for c in unicodedata.normalize('NFKC', t).lower() if c.isalnum())


def grams(t):
    return [a + b for a, b in zip(t, t[1:])]


def features(t):
    """以标准库复算文体统计量，不导入训练程序或 NumPy。"""
    n = len(t)
    lengths = [len(x.strip()) for x in re.split(r'[。！？!?\r\n]+', t) if x.strip()] or [0]
    rest = [
        r'[^\w\s]', r'[,，]', r'[。！？!?]', r'\s', r'[0-9]', r'[a-zA-Z]', r'[我咱]', r'[你您]',
        r'首先|其次|最后|此外|然而|因此|总之|另外|总的来说|同时|例如',
        r'可能|应该|通常|需要|可以|建议|一般而言', r'(?:^|\s)\d[、.．]|第[一二三四五六]', r'\n', r'[()（）【】]',
    ]
    return [math.log1p(n), fmean(lengths), pstdev(lengths), len(set(t)) / n,
            1 - len(set(grams(t))) / (n - 1)] + [len(re.findall(p, t)) / n for p in rest]


class InputsAndBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = lines('data/base.jsonl')
        cls.extra = lines('data/paired_rewrites.jsonl')
        cls.items = lines('data/eval_inputs.jsonl')
        cls.train = [x for x in cls.base if x['split'] == 'train']

    def test_corpus_provenance_and_disjoint_splits(self):
        info = metadata('data/corpus_info.json')
        self.assertEqual(sha256((ROOT / 'data/base.jsonl').read_bytes()).hexdigest(), info['base_sha256'])
        self.assertEqual(info['source_rows'], sum(info['excluded_rows'].values()) + info['eligible_pairs'])
        self.assertEqual(info['eligible_pairs'], info['unselected'] + len(self.base))
        sizes = {'train': 400, 'dev': 100, 'test': 120}
        self.assertEqual(Counter(x['split'] for x in self.base), sizes)
        ids = [x['id'] for x in self.base]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(ids, sorted(ids, key=lambda uid: sha256(f"20261231:{uid}".encode()).digest()))
        for split in sizes:
            self.assertEqual([x['id'] for x in self.base if x['split'] == split], info['ids'][split])
        all_rows = self.base + self.extra
        self.assertEqual(len({normalized(x['question']) for x in all_rows}), len(all_rows))
        self.assertEqual(len({normalized(x[k]) for x in self.base for k in KINDS}), 2 * len(self.base))
        for row in self.base:
            self.assertEqual(row['id'], f"O{row['source_line']:04d}")
            self.assertTrue(1 <= row['source_line'] <= info['source_rows'])
            lo, hi = sorted(len(row[k]) for k in KINDS)
            self.assertTrue(80 <= lo <= hi <= 550 and hi / lo <= 2.2)

    def test_paired_inputs_and_edits(self):
        info = metadata('data/generation_info.json')
        self.assertEqual(sha256((ROOT / 'data/paired_rewrites.jsonl').read_bytes()).hexdigest(),
                         info['paired_sha256'])
        self.assertEqual(len(self.extra), 20)
        self.assertEqual(len({x['id'] for x in self.extra + self.base}), 640)
        by_id = {x['uid']: x for x in self.items}
        self.assertEqual(len(by_id), len(self.items))
        self.assertEqual(len(by_id), 100 * 2 + 120 * 2 * 4 + 20 * 2)
        trans = str.maketrans(',;?:!', '，；？：！')
        for row in self.base + self.extra:
            split = row.get('split', 'extra')
            if split == 'train':
                continue
            for kind in (KINDS if split != 'extra' else ('qwen',)):
                if kind == 'qwen':
                    self.assertEqual(row['label'], 'AI')
                    variants = {v: row[v] for v in ('original', 'edited')}
                else:
                    t = row[kind]
                    variants = {'original': t}
                    if split == 'test':
                        variants.update(layout=' '.join(t.split()), punctuation=t.translate(trans), excerpt=t[:80])
                for var, text in variants.items():
                    uid = f"{row['id']}|{kind}|{var}"
                    expected = (row['id'], split, kind, var, text, len(text))
                    self.assertEqual(tuple(by_id[uid][k] for k in ('id','split','kind','variant','text','chars')),
                                     expected, uid)

    def test_all_baselines_from_training_only(self):
        meta = metadata('outputs/baseline_info.json')
        raw = table('baselines.csv')
        scores = {x['uid']: x for x in raw}
        self.assertEqual(len(raw), len(scores))
        self.assertEqual(set(scores), {x['uid'] for x in self.items})
        train = [(features(row[k]), y) for row in self.train for y, k in enumerate(KINDS)]
        mu, sd = meta['style_mean'], meta['style_std']
        w, b = meta['style_weights'], meta['style_intercept']
        self.assertEqual((len(mu), len(sd), len(w)), (18, 18, 18))
        for j, col in enumerate(zip(*(f for f, y in train))):
            self.assertAlmostEqual(fmean(col), mu[j], places=9)
            self.assertAlmostEqual(pstdev(col), sd[j], places=9)

        def standardized(f):
            return [(v - m) / s for v, m, s in zip(f, mu, sd)]

        def sigmoid(x):
            z = b + sum(a * v for a, v in zip(w, x))
            return 1 / (1 + math.exp(-max(-40, min(40, z))))

        # 用训练集检查逻辑回归的最优性条件。截距不正则化，其他参数的 L2 系数为 1。
        grad = [0.] + w
        for f, y in train:
            x = standardized(f)
            err = sigmoid(x) - y
            for j, v in enumerate([1.] + x):
                grad[j] += err * v
        self.assertLess(max(map(abs, grad)), 1e-5)
        direction = 1 if fmean(f[0] for f, y in train if y) >= mu[0] else -1
        self.assertEqual(direction, meta['length_direction'])
        h, a = (Counter(g for row in self.train for g in grams(row[k])) for k in KINDS)
        vocab = len(set(h) | set(a))
        self.assertEqual(vocab, meta['vocabulary'])
        denom_h = sum(h.values()) + (vocab + 1) / 2
        denom_a = sum(a.values()) + (vocab + 1) / 2
        for row in self.items:
            t, uid = row['text'], row['uid']
            out = scores[uid]
            self.assertEqual(float(out['length']), len(t) * direction, uid)
            self.assertAlmostEqual(float(out['style']), sigmoid(standardized(features(t))), places=9, msg=uid)
            bg = fmean(math.log((a[g]+.5)/denom_a) - math.log((h[g]+.5)/denom_h) for g in grams(t))
            self.assertAlmostEqual(float(out['bigram']), bg, places=9, msg=uid)


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = {r['uid']: r for r in lines('data/eval_inputs.jsonl')}
        cls.pred = table('predictions.csv')
        cls.by_key = {(r['model'], r['uid']): r for r in cls.pred}

    def test_decision_thresholds_and_source_scores(self):
        base, external = (table(f) for f in ('baselines.csv', 'external_scores.csv'))
        sources = {r['uid']: r for r in base}
        detail = metadata('outputs/external_info.json')
        self.assertEqual(sha256((ROOT/'outputs/external_scores.csv').read_bytes()).hexdigest(),
                         detail['output_sha256'])
        self.assertEqual(sha256((ROOT/'data/eval_inputs.jsonl').read_bytes()).hexdigest(),
                         detail['input_sha256'])
        self.assertEqual(len(external), len(self.items))
        self.assertEqual({e['uid'] for e in external}, set(self.items))
        for e in external:
            score = float(e['score'])
            self.assertTrue(0 <= score <= 1)
            self.assertEqual(int(score > .5), int(e['pred_default']))
            sources[e['uid']].update(bert=score, bert_default=score)
        self.assertEqual(len(self.by_key), len(self.pred))
        self.assertEqual(set(self.by_key), set(product(MODELS, self.items)))
        d = [uid for uid, r in self.items.items() if r['split'] == 'dev' and r['kind'] == 'human']
        self.assertEqual(len(d), 100)
        thresholds = table('thresholds.csv')
        self.assertCountEqual([v['model'] for v in thresholds], MODELS)
        for v in thresholds:
            m = v['model']
            human = sorted(float(sources[uid][m]) for uid in d)
            cutoff = .5 if m == 'bert_default' else human[-6]
            self.assertEqual(float(v['threshold']), cutoff)
            self.assertEqual(int(v['dev_human']), len(d))
            self.assertEqual(int(v['dev_fp']), sum(s > cutoff for s in human))
            for uid, row in self.items.items():
                pred = self.by_key[m, uid]
                for field in ('id', 'split', 'kind', 'variant', 'chars'):
                    self.assertEqual(pred[field], str(row[field]), (uid, m, field))
                score = float(sources[uid][m])
                self.assertTrue(math.isfinite(score))
                self.assertEqual(float(pred['score']), score)
                self.assertEqual(float(pred['threshold']), cutoff)
                self.assertEqual(pred['positive'], '1' if score > cutoff else '0', (uid, m))

    def test_metrics_and_auc_for_each_condition(self):
        metrics = table('metrics.csv')
        self.assertCountEqual([(r['model'], r['variant']) for r in metrics], list(product(MODELS, VARIANTS)))
        for metric in metrics:
            m, v = metric['model'], metric['variant']
            rows = [r for r in self.pred if (r['split'], r['model'], r['variant']) == ('test', m, v)]
            human, ai = ([r for r in rows if r['kind'] == k] for k in KINDS)
            self.assertEqual((len(human), len(ai)), (120, 120))
            fp, tp = (sum(int(r['positive']) for r in group) for group in (human, ai))
            tn, fn = 120 - fp, 120 - tp
            # 正样本分数大于负样本计 1 分，平分计 0.5 分。
            a = [float(r['score']) for r in ai]
            h = [float(r['score']) for r in human]
            auc = fmean((x > y) + .5 * (x == y) for x, y in product(a, h))
            check = dict(tp=tp, fp=fp, tn=tn, fn=fn, accuracy=(tp+tn)/240, recall=tp/120,
                         f1=2*tp/(2*tp+fp+fn), fpr=fp/120, fnr=fn/120, auc=auc)
            if tp+fp:
                check['precision'] = tp/(tp+fp)
            else:
                self.assertEqual(metric['precision'], '')
            for key, value in check.items():
                self.assertAlmostEqual(float(metric[key]), value, places=10, msg=(m, v, key))
            for key in ('recall', 'fpr'):
                lo, hi = float(metric[key+'_low']), float(metric[key+'_high'])
                self.assertTrue(0 <= lo <= check[key]+1e-12 and check[key]-1e-12 <= hi <= 1)
            if (m, v) == ('length', 'excerpt'):
                self.assertEqual(len(set(a+h)), 1)
                self.assertEqual(auc, .5)

    def test_paired_links_and_flip_counts(self):
        with (ROOT/'data/rewrite_audit.csv').open(encoding='utf-8-sig', newline='') as f:
            ratings = list(csv.DictReader(f))
        qids = [r['id'] for r in lines('data/paired_rewrites.jsonl')]
        self.assertCountEqual([r['id'] for r in ratings], qids)
        keep = {r['id'] for r in ratings if r['judgment'] == '保留'}
        effects, qwen = table('paired_changes.csv'), table('qwen_changes.csv')
        self.assertCountEqual([(r['model'], r['variant'], r['kind']) for r in effects],
                              list(product(MODELS, VARIANTS[1:], KINDS)))
        self.assertCountEqual([(r['model'], r['subset']) for r in qwen],
                              list(product(MODELS, ('all','保留') if keep else ('all',))))
        for row in effects + qwen:
            m, k, v = row['model'], row.get('kind', 'qwen'), row.get('variant', 'edited')
            ids = [x['id'] for x in self.items.values() if x['kind'] == k and x['variant'] == v
                   and (row.get('subset') != '保留' or x['id'] in keep)]
            uids = [(f"{pid}|{k}|original", f"{pid}|{k}|{v}") for pid in ids]
            diffs, increments, changed = [], [], []
            before = after = 0
            for left, right in uids:
                x, y = self.by_key[m, left], self.by_key[m, right]
                before += int(x['positive'])
                after += int(y['positive'])
                diffs.append(int(y['positive']) - int(x['positive']))
                increments.append(float(y['score']) - float(x['score']))
                if self.items[left]['text'] != self.items[right]['text']:
                    changed.append(diffs[-1])
                else:
                    self.assertEqual(x['score'], y['score'])
            for field, expected in dict(n=len(ids), before=before, after=after, pos_to_neg=diffs.count(-1),
                                        neg_to_pos=diffs.count(1), text_changed=len(changed)).items():
                self.assertEqual(int(row[field]), expected, (m, k, v, field))
            self.assertAlmostEqual(float(row['delta_pp']), 100 * fmean(diffs))
            self.assertAlmostEqual(float(row['mean_score_change']), fmean(increments))
            if changed:
                self.assertAlmostEqual(float(row['changed_delta_pp']), 100 * fmean(changed))
            else:
                self.assertEqual(row['changed_delta_pp'], '')


class StatisticalMarker(unittest.TestCase):
    def test_binomial_trials_and_summaries(self):
        cases = lines('data/marker_examples.jsonl')
        trials = table('marker_trials.csv')
        metrics = table('marker_metrics.csv')
        slots = {'original': 40, 'layout': 40, 'excerpt': 12}
        self.assertCountEqual([r['condition'] for r in metrics], list(slots))
        ids = [f'M{i:03d}|{g}|{v}' for i, g, v in product(range(1, 201), ('ordinary', 'marked'), slots)]
        self.assertCountEqual([r['uid'] for r in trials], ids)
        self.assertCountEqual([r['uid'] for r in cases], ids)
        texts = {r['uid']: ''.join(r['text'].split()) for r in cases}
        positives = Counter()
        for row in trials:
            uid, g, v = row['uid'], row['group'], row['condition']
            self.assertEqual(uid, f"M{int(row['pair_id']):03d}|{g}|{v}")
            full = texts[uid.rsplit('|', 1)[0] + '|original']
            n, hits = int(row['slots']), int(row['hits'])
            self.assertEqual(n, slots[v])
            self.assertEqual(texts[uid], '。'.join(full.split('。')[:n]) + '。')
            self.assertTrue(0 <= hits <= n)
            # 对 p = 0.5 的二项分布利用对称性复核右尾概率。
            tail = sum(math.comb(n, j) for j in range(n-hits+1)) / 2**n
            self.assertAlmostEqual(float(row['p_value']), tail, places=12)
            self.assertEqual(int(row['positive']), int(tail <= .01))
            positives[v, g] += int(tail <= .01)
        for row in metrics:
            v = row['condition']
            tp, fp = positives[v,'marked'], positives[v,'ordinary']
            expected = dict(slots=slots[v], n=200, tp=tp, fp=fp, tn=200-fp, fn=200-tp, tpr=tp/200, fpr=fp/200)
            for key, value in expected.items():
                self.assertAlmostEqual(float(row[key]), value, msg=(v, key))


if __name__ == '__main__':
    unittest.main()
