# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""コード類似度チェック（MATLAB / Python 混在）

コメントと文字列を除き、識別子と数値だけの列を作って、連続 k 語の組の一致を調べる。
構文の違う言語どうし（MATLAB と Python）でも、書き写しがあれば一致として現れる。

  python3 docs/simcheck.py <自分のコードのフォルダ> <比較対象のフォルダ> [...]
"""
import glob, io, keyword, os, re, sys, tokenize

K = 4
PY_KW = set(keyword.kwlist) | {"self", "np", "numpy", "range", "len", "int", "float", "abs", "print"}
M_KW = {"function", "end", "if", "else", "elseif", "for", "while", "return", "switch", "case",
        "otherwise", "break", "continue", "global", "persistent", "try", "catch", "disp", "fprintf"}


def words_py(src):
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type == tokenize.NAME and t.string not in PY_KW:
                out.append(t.string.lower())
            elif t.type == tokenize.NUMBER:
                out.append(t.string.lower())
    except (tokenize.TokenError, IndentationError):
        pass
    return out


def words_m(src):
    out = []
    for line in src.splitlines():
        line = re.sub(r"'[^'\n]*'(?=\s*[,;)\]]|\s*$)", " ", line).split("%")[0]
        for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+", line):
            s = m.group(0)
            if s not in M_KW:
                out.append(s.lower())
    return out


def load(path):
    src = open(path, errors="ignore").read()
    return words_py(src) if path.endswith(".py") else words_m(src)


def grams(w):
    return {tuple(w[i:i + K]) for i in range(len(w) - K + 1)}


if __name__ == "__main__":
    mine = sorted(p for p in glob.glob(os.path.join(sys.argv[1], "rtlSDRigps", "*.py")))
    refs = [p for d in sys.argv[2:] for p in glob.glob(os.path.join(d, "**", "*"), recursive=True)
            if p.endswith((".py", ".m"))]
    ref_grams = {r: grams(load(r)) for r in refs}
    for f in mine:
        g = grams(load(f))
        if not g:
            continue
        hit = {}
        for r, gr in ref_grams.items():
            for x in g & gr:
                hit.setdefault(x, set()).add(os.path.basename(r))
        print(f"{os.path.basename(f):18s} {len(hit):4d}/{len(g):4d}  ({100 * len(hit) / len(g):4.1f}%)")
        for x, fs in list(hit.items())[:10]:
            print("      ", " ".join(x), " <-", ", ".join(sorted(fs))[:70])
