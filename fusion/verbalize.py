"""Rule-based LaTeX -> spoken-English verbalizer for anchor detection.

Turns a gold slide formula into an approximation of how an Oxford lecturer
would say it ("\\frac{d y}{d x}" -> "d y over d x"), so it can be fuzzy-matched
against the spoken transcript. It feeds a *fuzzy* matcher, so it must be
roughly right, not perfect; word choices follow corpus statistics (see
config.yaml [anchors] comments).

Unknown commands are dropped but collected in DROPPED_COMMANDS so step_03 can
report what the rules did not cover.
"""

import re

DROPPED_COMMANDS: set = set()

# commands spoken as fixed words (identity entries keep the command name)
WORDS = {
    "int": "integral", "oint": "integral", "sum": "sum", "prod": "product",
    "lim": "limit", "infty": "infinity", "partial": "partial", "nabla": "nabla",
    "pm": "plus or minus", "mp": "minus or plus",
    "cdot": "times", "times": "times", "ast": "times",
    "leq": "less than or equal to", "leqslant": "less than or equal to",
    "geq": "greater than or equal to", "geqslant": "greater than or equal to",
    "neq": "not equal to", "ne": "not equal to",
    "approx": "approximately", "equiv": "equivalent to", "sim": "similar to",
    "propto": "proportional to",
    "in": "in", "notin": "not in", "subseteq": "subset of", "subset": "subset of",
    "supseteq": "contains", "supset": "contains",
    "cup": "union", "cap": "intersect", "setminus": "minus",
    "emptyset": "empty set", "varnothing": "empty set",
    "to": "tends to", "rightarrow": "tends to", "longrightarrow": "tends to",
    "mapsto": "maps to", "Rightarrow": "implies", "implies": "implies",
    "Leftrightarrow": "if and only if", "iff": "if and only if",
    "forall": "for all", "exists": "there exists",
    "prime": "prime", "circ": "composed with", "ell": "l",
    "min": "min", "max": "max", "sup": "sup", "inf": "inf",
    "sin": "sine", "cos": "cos", "tan": "tan", "log": "log", "ln": "log",
    "exp": "exponential", "det": "determinant", "dim": "dimension",
    "ker": "kernel", "deg": "degree", "gcd": "g c d", "mod": "mod",
    "sqrt": "square root of",  # argument handled structurally too
    "varepsilon": "epsilon", "vartheta": "theta", "varphi": "phi",
    "varrho": "rho", "varsigma": "sigma",
    "cdots": "dot dot dot", "ldots": "dot dot dot", "dots": "dot dot dot",
    "sinh": "sinh", "cosh": "cosh", "tanh": "tanh",
    "bigcup": "union", "bigcap": "intersection",
    "mid": "such that", "cong": "congruent to",
}
GREEK = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
         "nu xi omicron pi rho sigma tau upsilon phi chi psi omega "
         "Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega").split()
WORDS.update({g: g.lower() for g in GREEK})

# decorations spoken after their argument: \bar{f} -> "f bar"
POSTFIX = {"bar": "bar", "hat": "hat", "widehat": "hat", "tilde": "tilde",
           "dot": "dot", "ddot": "double dot", "overline": "bar", "vec": "vector"}
# wrappers whose argument is kept verbatim
UNWRAP = ("text mathrm mathbf mathit mathsf mathtt boldsymbol operatorname "
          "mathbb mathcal mathfrak mathscr textrm textbf textit underline "
          "left right big Big bigg Bigg").split()

ONES = "zero one two three four five six seven eight nine".split()
TEENS = ("ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
         "eighteen nineteen").split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()

SYMBOLS = {"=": " equals ", "+": " plus ", "-": " minus ", "/": " over ",
           "<": " less than ", ">": " greater than ", "!": " factorial ",
           "*": " times ", "'": " prime "}
DROP_CHARS = set("()[]{}|,.;:&~$\"`?\\")  # incl. stray \ left by \{ \} escapes


def number_words(n: int) -> str:
    if n < 10:
        return ONES[n]
    if n < 20:
        return TEENS[n - 10]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    return " ".join(ONES[int(d)] for d in str(n))  # "104" -> "one zero four"


def _find_brace_arg(s: str, start: int) -> tuple[str, int]:
    """Return (content, index_after) for the {...} group starting at s[start]."""
    assert s[start] == "{", f"expected brace at {start} in {s!r}"
    depth, i = 0, start
    while i < len(s):
        depth += {"{": 1, "}": -1}.get(s[i], 0)
        i += 1
        if depth == 0:
            return s[start + 1:i - 1], i
    return s[start + 1:], len(s)  # unbalanced OCR brace: take the rest


def _replace_structural(s: str) -> str:
    """One pass of structural rewrites; called to fixpoint by verbalize()."""
    # \frac{A}{B} -> A over B (also dfrac/tfrac)
    m = re.search(r"\\[dt]?frac\s*(?={)", s)
    if m:
        a, i = _find_brace_arg(s, m.end())
        if i < len(s) and s[i] == "{":
            b, j = _find_brace_arg(s, i)
            return s[:m.start()] + f" {a} over {b} " + s[j:]
        return s[:m.start()] + f" {a} over " + s[i:]
    # \sqrt{A} -> square root of A
    m = re.search(r"\\sqrt\s*(?={)", s)
    if m:
        a, i = _find_brace_arg(s, m.end())
        return s[:m.start()] + f" square root of {a} " + s[i:]
    # postfix decorations: \bar{f} -> f bar
    m = re.search(r"\\(%s)\s*(?={)" % "|".join(POSTFIX), s)
    if m:
        a, i = _find_brace_arg(s, m.end())
        return s[:m.start()] + f" {a} {POSTFIX[m.group(1)]} " + s[i:]
    # wrappers: \text{...} etc -> content
    m = re.search(r"\\(%s)\s*(?={)" % "|".join(UNWRAP), s)
    if m:
        a, i = _find_brace_arg(s, m.end())
        return s[:m.start()] + f" {a} " + s[i:]
    # superscripts: ^{2} -> squared, ^{x+1} -> to the x+1, ^\prime -> prime
    m = re.search(r"\^\s*(?:(\{)|(\\[a-zA-Z]+)|(\S))", s)
    if m:
        if m.group(1):
            a, i = _find_brace_arg(s, m.end() - 1)
        else:
            a, i = m.group(2) or m.group(3), m.end()
        a_stripped = a.strip()
        if a_stripped == "2":
            spoken = " squared "
        elif a_stripped == "3":
            spoken = " cubed "
        elif a_stripped.startswith("\\"):
            spoken = f" {a} "        # ^\prime and friends: no "to the"
        else:
            spoken = f" to the {a} "
        return s[:m.start()] + spoken + s[i:]
    # subscripts: _{n} -> n (spoken as bare sequence, per corpus stats)
    m = re.search(r"_\s*(?:(\{)|(\\[a-zA-Z]+)|(\S))", s)
    if m:
        if m.group(1):
            a, i = _find_brace_arg(s, m.end() - 1)
        else:
            a, i = m.group(2) or m.group(3), m.end()
        return s[:m.start()] + f" {a} " + s[i:]
    return s


def verbalize(latex: str) -> list[str]:
    """LaTeX -> list of spoken words (lowercase)."""
    s = latex
    s = re.sub(r"\\(begin|end)\s*\{[^}]*\}", " ", s)  # env names are not spoken
    s = re.sub(r"\\[,;!:]|\\quad|\\qquad|\\ ", " ", s)  # spacing commands
    s = s.replace(r"\\", " ")  # row separators handled by verbalize_rows()

    prev = None
    while prev != s:  # structural rewrites to fixpoint
        prev, s = s, _replace_structural(s)

    def command_to_word(m: re.Match) -> str:
        name = m.group(1)
        if name in WORDS:
            return f" {WORDS[name]} "
        DROPPED_COMMANDS.add(name)
        return " "
    s = re.sub(r"\\([a-zA-Z]+)", command_to_word, s)

    for sym, word in SYMBOLS.items():
        s = s.replace(sym, word)
    s = "".join(c for c in s if c not in DROP_CHARS)
    s = re.sub(r"\d+", lambda m: " " + number_words(int(m.group())) + " ", s)
    return s.lower().split()


def verbalize_rows(latex: str) -> list[list[str]]:
    """Per-display-row verbalizations (rows split on \\\\), for long formulas."""
    return [verbalize(row) for row in re.split(r"\\\\", latex) if row.strip()]
