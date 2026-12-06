"""Export executed portfolio notebooks to standalone HTML; pass one or more notebook filenames."""
import argparse
import base64
from html import escape
import json
from pathlib import Path
import re

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = ROOT / "LeWorldModel_lab.ipynb"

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
.contents ul{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.1rem 1.1rem;
list-style:none;padding:0;margin:.25rem 0}.contents li{line-height:1.55;margin:.25rem 0}
.contents strong{font-size:.92rem}.contents a{text-decoration:none}.contents a:hover{text-decoration:underline}
h2{scroll-margin-top:1rem}
@media(max-width:600px){body{padding:20px 14px}h1{font-size:1.6rem}.contents ul{grid-template-columns:1fr}}
@media print{body{padding:0;font-size:10pt}figure,.result{break-inside:avoid}details{display:none}}
"""


def joined(value):
    return "".join(value) if isinstance(value, list) else value


def export_notebook(source_path):
    nb = json.loads(source_path.read_text(encoding="utf-8"))
    english = source_path.stem == "LeWorldModel_showcase"
    lang = "en" if english else "zh-CN"
    code_label = "Code" if english else "代码"
    nav_label = "Research questions" if english else "目录"
    page_title = next((line[2:].strip() for cell in nb["cells"] if cell["cell_type"] == "markdown"
                  for line in joined(cell["source"]).splitlines() if line.startswith("# ")), source_path.stem)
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
                    match = re.match(r"^(\d+)[.、]?\s+(.+)", title)
                    if match:
                        anchor = f"section-{match[1]}"
                        token.attrSet("id", anchor)
                        sections.append(f'<li><a href="#{anchor}">{escape(title)}</a></li>')
            blocks.append(markdown.renderer.render(tokens, markdown.options, {}))
            continue
        number += 1
        if cell["cell_type"] != "code" or cell.get("execution_count") != number:
            raise ValueError(f"请先按顺序执行并保存第 {number} 个代码格。")
        show = " open" if cell["metadata"].get("code_open", False) else ""
        caption = escape(cell["metadata"].get("code_title", str(number)))
        blocks.append(f"<details{show}><summary>{code_label} · {caption}</summary><pre><code>{escape(source)}</code></pre></details>")
        for output in cell["outputs"]:
            data = output.get("data", {})
            if "image/png" in data:
                encoded = joined(data["image/png"]).strip()
                png = base64.b64decode(encoded, validate=True)
                image_name = cell["metadata"].get("readme_figure")
                if image_name:
                    if not re.fullmatch(r"[a-z0-9_-]+\.png", image_name):
                        raise ValueError(f"Invalid README figure name: {image_name}")
                    figures = source_path.parent / "figures"
                    figures.mkdir(exist_ok=True)
                    (figures / image_name).write_bytes(png)
                alt = escape(cell["metadata"]["figure_alt"], quote=True)
                blocks.append(f'<figure><img alt="{alt}" src="data:image/png;base64,{encoded}"></figure>')
            elif output.get("output_type") == "stream" or "text/plain" in data:
                text = joined(output.get("text", data.get("text/plain", ""))).rstrip()
                blocks.append(f'<pre class="result">{escape(text)}</pre>')
            else:
                raise ValueError(f"无法导出代码格 {number} 的输出：{output.get('output_type')}")
    if sections:
        blocks.insert(1, f'<nav class="contents" aria-label="{nav_label}"><strong>{nav_label}</strong><ul>'
                      + "".join(sections) + "</ul></nav>")
    page = (f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(page_title)}</title>'
            f'<style>{STYLE}</style></head><body><main>{"".join(blocks)}</main></body></html>')
    destination = source_path.with_suffix(".html")
    destination.write_text(page, encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("notebooks", type=Path, nargs="*", default=[DEFAULT_NOTEBOOK])
    for path in cli.parse_args().notebooks:
        export_notebook(path)
