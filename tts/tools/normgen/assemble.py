"""Write src/normalize.cpp from normalize.cpp.in and the tables of the xn-ptts source
(third_party/xn-ptts) and of gen.rs / upper.rs (their output in this folder)."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "..", "third_party", "xn-ptts", "ptts", "src") + "/"
tpl = open(os.path.join(HERE, "normalize.cpp.in")).read()
src = open(R + "preprocess/rewrite/tlds.rs").read()
body = src[src.index("const TLDS: &[&str] = &[") + len("const TLDS: &[&str] = &[") :]
body = body[: body.index("];")].strip("\n")
tld_lines = body.split("\n")
p = open(R + "preprocess.rs").read()
folds = re.search(r'const FOLDS: &str = "([^"]*)"', p).group(1)
tables = open(os.path.join(HERE, "tables.txt")).read().split("\n")
uni = []
up = []
keep = False
for line in tables:
    if line.startswith("UP "):
        _, cp, u, *rest = line.split(" ")
        assert "lower=true" in line and "upper=false" in line
        up.append('    {%s, "%s"},  // %s' % (cp, u, chr(int(cp, 16))))
    elif line.startswith("LO "):
        pass
    elif line:
        uni.append(line)
uni = "\n".join(uni)
# wrap folds literal into several lines (split at char boundaries, pairs kept together)
chunks = [folds[i : i + 60] for i in range(0, len(folds), 60)]
folds_lit = '"\n    "'.join(chunks)
out = (
    tpl.replace("@@UNICODE@@", uni)
    .replace("@@FOLDS@@", folds_lit)
    .replace("@@TLDS@@", "\n".join(tld_lines))
    .replace("@@UPPER@@", "\n".join(up))
)
open(os.path.join(HERE, "..", "..", "src", "normalize.cpp"), "w").write(out)
