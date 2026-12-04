"""Readability metrics of the main text (Introduction to Conclusion, floats removed): sentences, mean words per
sentence, sentences over 40 words, decimal numbers, semicolons, parentheses.  python text_metrics.py paper.tex"""
import re, sys

s = open(sys.argv[1], encoding="utf-8").read()
body = s[s.index(r"\section{Introduction}"):s.index(r"\section*{CRediT")]
body = re.sub(r"\\begin\{(figure|table|algorithm|tikzpicture)\*?\}.*?\\end\{\1\*?\}", "", body, flags=re.S)
body = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", body, flags=re.S)
txt = re.sub(r"\\(cite|citep|ref|eqref|label|input)\{[^}]*\}", "X", body)
txt = re.sub(r"\\[a-zA-Z]+", "", txt).replace("{", "").replace("}", "").replace("$", "")
sents = [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", txt) if len(x.split()) > 3]
L = [len(x.split()) for x in sents]
print(f"sentences {len(L)}, mean words {sum(L) / len(L):.1f}, >40 words {sum(l > 40 for l in L)}, decimals {len(re.findall(r'\d+\.\d+', txt))}, "
      f"semicolons {txt.count(';')}, parentheses {txt.count('(')}")
for x in sorted(sents, key=lambda x: -len(x.split()))[:5]: print(len(x.split()), "|", " ".join(x.split())[:200])
