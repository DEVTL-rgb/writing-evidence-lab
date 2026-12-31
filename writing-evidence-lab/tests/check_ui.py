"""稿间离线页面回归检查。安装 playwright 后执行 python tests/check_ui.py。
使用本机 Microsoft Edge 无头模式，所有稿件、截图及静音 WAV 均为测试用临时材料。
不访问外部站点，不在下载目录留下测试文件。实测结果写入 tests/ui_cases.csv。
"""
import csv
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import wave

from playwright.sync_api import expect, sync_playwright


HERE = Path(__file__).resolve().parent
HTML = HERE.parent / 'review.html'
OUTPUT = HERE / 'ui_cases.csv'
PENDING, CHECKED, QUESTION, CONFLICT = '待补充', '已核对', '存在疑点', '有明确矛盾'
NEED, FEEDBACK, VERIFY = '补充材料或说明', '回到内容反馈', '安排独立复核'


def silent_wav():
    buf = BytesIO()
    with wave.open(buf, 'wb') as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(8000)
        target.writeframes(bytes(8000))
    return buf.getvalue()


def exercise(browser, rows):
    digest = sha256(HTML.read_bytes()).hexdigest()
    engine, api = browser.version, version('playwright')
    context = browser.new_context(offline=True, accept_downloads=True, service_workers='block',
                                  viewport={'width': 1280, 'height': 900})
    page = context.new_page()
    page.set_default_timeout(4500)
    remote, errors = [], []
    context.on('request', lambda req: remote.append(req.url) if req.url.startswith(('http:', 'https:')) else None)
    page.on('websocket', lambda ws: remote.append(ws.url))
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' else None)
    confirmations = []

    def on_prompt(dialog):
        confirmations.append(dialog.message)
        dialog.accept()

    page.on('dialog', on_prompt)
    page.goto(HTML.as_uri())

    def check(title, expected, observed):
        status = 'PASS' if expected == observed else 'FAIL'
        rows.append(dict(id=f'U{len(rows)+1:02d}', case=title, expected=expected, observed=observed,
                         result=status, edge=engine, playwright=api, html_sha256=digest))
        print(status, title, observed)

    def loc(name):
        return page.locator('#' + name)

    def text(name):
        return loc(name).inner_text().strip()

    def export():
        with page.expect_download() as click:
            loc('export').click()
        download = click.value
        payload = download.path().read_bytes()
        download.delete()
        return json.loads(payload), payload

    def load(payload):
        loc('load').set_input_files({'name': 'sample.json', 'mimeType': 'application/json', 'buffer': payload})

    def choose(i, value):
        loc(f'ev{i}').select_option(value)

    check('默认示例显示 5 与 6 的数字差异', True,
          loc('demo').is_visible() and '原稿独有 5' in text('checks') and '修订稿独有 6' in text('checks'))
    first, _ = export()
    check('学生页首次导出的复核建议', NEED, first['next'])
    loc('clear').click()
    check('清空原稿、来源及写作说明', ['', '', ''], [loc(k).input_value() for k in ('draft','source','disclosure')])
    loc('edited').click()
    check('清空修订稿及统计', ('', '0 字符', '0 项提示'),
          (loc('draft').input_value(), text('count'), text('issues')))
    loc('copy').click()
    check('空稿禁止复制', '请先填写原稿。', text('status'))
    loc('example').click()
    check('重新载入示例', True, loc('draft').input_value() == first['original'] and loc('demo').is_visible())
    loc('draft').fill('未导出的测试内容')
    loc('clear').click()
    check('替换未导出稿件需确认', 1, len(confirmations))

    original = '测量值为 12.5%、12.5% 和 -3。记录见表 4。\n第二轮结束。'
    edited = '测量值为 12.5%、14% 和 -3。记录见表 4。\n第二轮结束。'
    source, disclosure = '虚构测试表 4', '数字差异仅供自动化测试。'
    notes = '学生已提交补充记录。'
    loc('draft').fill(original)
    loc('source').fill(source)
    loc('disclosure').fill(disclosure)
    loc('copy').click()
    check('复制原稿，无数字增减提示', True,
          loc('draft').input_value() == original and '两版数字有变化' not in text('checks'))
    loc('draft').fill(edited)
    check('重复百分数按出现次数比较，保留负号', True,
          '原稿独有 12.5%，修订稿独有 14%。' in text('checks') and '-3' not in text('checks'))
    loc('teacher').click()
    check('教师可见两稿及说明', True, all(v in text('compare') for v in (original, edited, source, disclosure)))
    check('教师追问引用两稿差异', True, text('numdiff') == '数字有变化' and '14%' in text('questions'))
    check('四项待补充', NEED, text('next'))
    for i in range(4):
        choose(i, CHECKED)
    check('四项已核对', FEEDBACK, text('next'))
    choose(1, QUESTION)
    check('单项存在疑点', NEED, text('next'))
    choose(1, CONFLICT)
    check('一项明确矛盾', NEED, text('next'))
    choose(2, CONFLICT)
    check('两项明确矛盾', VERIFY, text('next'))
    loc('notes').fill(notes)

    # 对当前页面截取小片段，无需外部图片或话筒。
    png = page.screenshot(type='png', clip={'x': 0, 'y': 0, 'width': 256, 'height': 128})
    loc('picture').set_input_files({'name':'mock_screen.png', 'mimeType':'image/png', 'buffer':png})
    loc('sound').set_input_files({'name':'silent_mock.wav', 'mimeType':'audio/wav', 'buffer':silent_wav()})
    expect(loc('preview')).to_have_js_property('complete', True)
    expect(loc('playback')).to_be_visible()
    check('本地 PNG 预览', [True, 256, 128], loc('preview').evaluate(
        'el=>[!el.hidden, el.naturalWidth, el.naturalHeight]'))
    loc('playback').evaluate('el=>el.play()')
    expect(loc('playback')).to_have_js_property('ended', True)
    check('静音 WAV 播放到尾，单位秒', .5, loc('playback').evaluate('el=>el.duration'))
    saved, data = export()
    allowed = {'format','demo','original','edited','source','disclosure','notes','review','next','mediaIncluded'}
    check('导出不含媒体、链接或附件名', True, set(saved) == allowed and saved['mediaIncluded'] is False
          and not any(x in data for x in (b'mock_screen.png', b'silent_mock.wav', b'blob:', b'base64,')))
    check('导出保留两稿、说明与复核结论', [original, edited, source, disclosure, notes, VERIFY],
          [saved[k] for k in ('original','edited','source','disclosure','notes','next')])
    narrow = []
    for width in (390, 360, 320):
        page.set_viewport_size({'width': width, 'height': 740})
        for button in ('writer', 'teacher'):
            loc(button).click()
            narrow.append(page.evaluate('document.documentElement.scrollWidth - document.documentElement.clientWidth'))
    check('390、360、320 像素宽的学生及教师页额外横向宽度', [0]*6, narrow)
    page.set_viewport_size({'width': 1280, 'height': 900})
    loc('release').click()
    check('移除附件后预览源和输入框清空', True,
          all(loc(k).evaluate('el=>el.hidden && !el.hasAttribute("src")') for k in ('preview','playback'))
          and all(loc(k).input_value() == '' for k in ('picture','sound')))
    loc('writer').click()
    loc('clear').click()
    cleared, _ = export()
    check('学生页清空后不携带旧复核建议', ([PENDING]*4, NEED), (list(cleared['review'].values()), cleared['next']))
    load(data)
    expect(loc('status')).to_contain_text('已导入')
    check('重新导入实际下载的 JSON', original, loc('draft').input_value())
    loc('edited').click()
    check('重导入修订稿', edited, loc('draft').input_value())
    loc('teacher').click()
    check('恢复四项复核选择与说明', ([CHECKED, CONFLICT, CONFLICT, CHECKED], notes, VERIFY),
          ([loc(f'ev{i}').input_value() for i in range(4)], loc('notes').input_value(), text('next')))
    check('重导入后无媒体预览', True, all(loc(k).is_hidden() for k in ('preview','playback')))
    again, _ = export()
    check('导入与再导出的全部 JSON 字段一致', True, saved == again)
    load(b'{"format":"invalid"}')
    expect(loc('status')).to_contain_text('无法读取')
    check('错误格式不覆盖当前稿件', True, original in text('compare') and loc('notes').input_value() == notes)
    for title, field in (('原稿','original'), ('修订稿','edited'), ('来源','source'), ('披露','disclosure')):
        for i in range(4):
            choose(i, CHECKED)
        loc('writer').click()
        if field in ('original','edited'):
            loc(field).click()
            field = 'draft'
        loc(field).fill(loc(field).input_value() + '新内容')
        latest, _ = export()
        check('修改' + title + '重置复核并保留备注', ([PENDING]*4, NEED, notes),
              (list(latest['review'].values()), latest['next'], latest['notes']))
        loc('teacher').click()
    page.reload()
    check('刷新恢复示例，不保留个人稿件', True, loc('draft').input_value() == first['original'] and
          loc('notes').input_value() == '')
    check('断网环境的 HTTP、HTTPS、WebSocket 请求数', 0, len(remote))
    check('页面脚本和控制台错误数', 0, len(errors))
    if errors:
        print(errors)
    check('运行期间 HTML 内容没有变化', True, digest == sha256(HTML.read_bytes()).hexdigest())
    context.close()


def main():
    rows = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='msedge', headless=True)
        try:
            exercise(browser, rows)
        finally:
            browser.close()
    with OUTPUT.open('w', encoding='utf-8-sig', newline='') as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    passed = sum(r['result'] == 'PASS' for r in rows)
    print(f'{passed}/{len(rows)} checks passed')
    if passed != len(rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
