"""Create an offline, browser-readable copy of the executed notebook using Pandoc 3."""
from pathlib import Path
import re
import subprocess

root = Path(__file__).resolve().parents[1]
notebook = "Tracing_Rare_Cell_Information.ipynb"
html = subprocess.check_output(["pandoc","-f","ipynb","-t","html5","--mathml","--embed-resources",
                                "--standalone","--wrap=none","--metadata","pagetitle=Rare-cell study",
                                notebook],cwd=root,text=True)
body = html.split("<body>",1)[1].split("</body>",1)[0]
body, count = re.subn(r'(<div class="sourceCode".*?</div>)',
                      r'<details><summary>Show Python</summary>\1</details>',body,flags=re.S)
headings = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>',body,re.S)
assert len(headings)==5 and count==14 and 'data:image/png' in body
nav = "".join(f'<a href="#{link}">{label}</a>' for link,label in headings)
style = """
*{box-sizing:border-box}
body{margin:0;color:#173149;background:#f8fafb;font:17px/1.62 system-ui,sans-serif}
main{max-width:940px;margin:auto;background:white;padding:2rem clamp(16px,5vw,64px) 5rem}
header{display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:10px}
header,summary{font:600 13px/1.6 system-ui;color:#08756c}
header span{letter-spacing:.12em}
nav{display:flex;flex-wrap:wrap;gap:4px 18px;margin:22px 0 40px;padding:12px 0;border-block:1px solid #c4d7df;font-size:14px}
a{color:#08665e;text-decoration-thickness:1px;text-underline-offset:3px}
h1,h2,h3{line-height:1.18;text-wrap:balance;letter-spacing:-.025em;color:#163653}
h1{font-size:clamp(2rem,5vw,3rem);margin:0 0 1.2rem}
h2{font-size:1.8rem;margin:2.8rem 0 1.2rem;border-top:2px solid #d7e3e8;padding-top:1.4rem}
h3{font-size:1.33rem;margin:2.1rem 0 1rem}
.cell,.output{overflow-x:auto}
table{border-collapse:collapse;font-size:15px;line-height:1.42;width:100%;margin:12px 0}
td,th{padding:9px 11px;text-align:right;vertical-align:top;font-variant-numeric:tabular-nums}
td:first-child,th:first-child,.markdown td,.markdown th{text-align:left}
th{background:#173958;color:#fff;font-weight:550}
td{border-bottom:1px solid #dce7eb}
tr:nth-child(even){background:#f3f8fa}
details{margin:.6rem 0}summary{cursor:pointer}
pre{overflow:auto;background:#f2f6f9;margin:.6rem 0;padding:14px 16px;font:13px/1.6 ui-monospace,monospace}
.output pre{white-space:pre-wrap;background:#ebf6f4;border-left:3px solid #158272}
.kw,.cf,.fu{color:#304677;font-weight:bold}.st{color:#08756c}
img{max-width:100%;height:auto;display:block;margin:auto}
math[display=block]{overflow:auto;padding:1rem 0}
@media print{nav,details,header{display:none}main{padding:0}table,pre,img{break-inside:avoid}}
"""
out = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tracing Rare-Cell Information Under Compression</title><style>{style}</style></head>
<body><main><header><span>CS 6362 · RESEARCH NOTEBOOK</span>
<a href="{notebook}">Open notebook file</a></header><nav>{nav}</nav>{body}</main></body></html>"""
(root/"START_HERE.html").write_text(out, encoding="utf-8")
