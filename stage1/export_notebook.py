"""Export the executed project notebook as one offline HTML file (markdown-it-py)."""
import base64
from html import escape
import json
from pathlib import Path
import re

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "LeWorldModel_lab.ipynb"
DESTINATION = SOURCE.with_suffix(".html")

STYLE = """
*{box-sizing:border-box}
body{max-width:870px;margin:0 auto;padding:42px 26px 65px;color:#253440;background:#fff;
font:16px/1.85 system-ui,"Microsoft YaHei",sans-serif;overflow-wrap:anywhere}
h1,h2{line-height:1.4;color:#18384c}h1{margin-top:0;font-size:2.05rem}
h2{margin-top:2.35rem;font-size:1.42rem}a{color:#175a77;text-underline-offset:3px}
p{margin:.8rem 0}li{margin:.3rem 0}details{margin:1.1rem 0 .3rem;border:1px solid #cfdae0;
border-radius:4px}summary{padding:.45rem .85rem;font-size:.88rem;color:#1a526b;cursor:pointer}
pre,code{font-family:Consolas,monospace}pre{margin:0;overflow-x:auto;line-height:1.55;
font-size:.83rem;padding:.7rem .8rem}details pre{border-top:1px solid #e1e7ea;background:#f6f8f9}
p code,li code{background:#eef3f5;padding:.05rem .22rem}.result{margin:.3rem 0 1.1rem;
background:#f1f6f7;border-left:3px solid #538388}figure{margin:1rem 0}img{max-width:100%;height:auto}
table{border-collapse:collapse;margin:1rem 0}th,td{border-bottom:1px solid #d2dfe1;padding:.4rem .65rem;text-align:left}
.contents{padding:.65rem 1rem;border-left:3px solid #b3c6c8;background:#f5f8f8}
.contents a{display:inline-block;margin-right:1rem}h2{scroll-margin-top:1rem}
@media(max-width:600px){body{padding:20px 14px}h1{font-size:1.6rem}}
@media print{body{padding:0;font-size:10pt}figure,.result{break-inside:avoid}details{display:none}}
"""


def joined(value):
    return "".join(value) if isinstance(value, list) else value


def main():
    nb = json.loads(SOURCE.read_text(encoding="utf-8"))
    markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
    blocks = []
    sections = []
    number = 0
    for cell in nb["cells"]:
        source = joined(cell["source"])
        if cell["cell_type"] == "markdown":
            tokens = markdown.parse(source)
            for index, token in enumerate(tokens):
                if token.type == "heading_open" and token.tag == "h2":
                    title = tokens[index + 1].content
                    match = re.match(r"^(\d+)\s+(.+)", title)
                    if match:
                        anchor = f"section-{match[1]}"
                        token.attrSet("id", anchor)
                        sections.append(f'<a href="#{anchor}">{escape(title)}</a>')
            blocks.append(markdown.renderer.render(tokens, markdown.options, {}))
            continue
        number += 1
        if cell["cell_type"] != "code" or cell.get("execution_count") != number:
            raise ValueError(f"请先按顺序执行并保存第 {number} 个代码格。")
        show = " open" if cell["metadata"].get("code_open", False) else ""
        blocks.append(f"<details{show}><summary>实验代码 {number}</summary><pre><code>{escape(source)}</code></pre></details>")
        for output in cell["outputs"]:
            data = output.get("data", {})
            if "image/png" in data:
                encoded = joined(data["image/png"]).strip()
                base64.b64decode(encoded, validate=True)
                alt = escape(cell["metadata"]["figure_alt"], quote=True)
                blocks.append(f'<figure><img alt="{alt}" src="data:image/png;base64,{encoded}"></figure>')
            elif output.get("output_type") == "stream" or "text/plain" in data:
                text = joined(output.get("text", data.get("text/plain", ""))).rstrip()
                blocks.append(f'<pre class="result">{escape(text)}</pre>')
            else:
                raise ValueError(f"无法导出代码格 {number} 的输出：{output.get('output_type')}")
    if sections:
        blocks.insert(1, '<nav class="contents" aria-label="实验目录">' + " ".join(sections) + "</nav>")
    page = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>JEPA 的表征容量与历史记忆 · LeWorldModel 实验笔记</title>'
            f'<style>{STYLE}</style></head><body><main>{"".join(blocks)}</main></body></html>')
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(page, encoding="utf-8")
    print(DESTINATION)


if __name__ == "__main__":
    main()
