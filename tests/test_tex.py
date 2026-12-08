"""글 속 $...$ 수식이 LaTeX 모양(SVG)으로 그려지는지 확인합니다."""
import suanviz as sv


def test_inline_math_becomes_svg():
    html = sv._md("시간은 $O(n \\log n)$입니다")
    assert 'class="sv-tex"' in html and "$" not in html.split("<svg")[0]


def test_fraction_and_matrix_render():
    for src in [r"\frac{a}{b}", r"\left[\genfrac{}{}{0}{0}{a}{c}\;\genfrac{}{}{0}{0}{b}{d}\right]", r"\int_a^b f(x)\,dx"]:
        assert 'class="sv-tex"' in sv._tex(src)


def test_log_gets_space():
    assert sv._tex_prep(r"O(n \log n)") == r"O(n\,\log n)"


def test_bad_math_falls_back_to_text():
    out = sv._tex(r"\begin{bmatrix}a\end{bmatrix}")
    assert "sv-tex-raw" in out


def test_dollar_amounts_are_left_alone():
    assert "sv-tex" not in sv._md("가격은 $ 5 정도")


def test_katexify_turns_svg_into_text():
    import sys, pytest
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "scripts"))
    import katexify
    if not katexify.available():
        pytest.skip("node · KaTeX 없음 (npm install)")
    page = "<html><head></head><body>" + sv._md("$\\frac{a}{b}$ 와 $O(n \\log n)$") + "</body></html>"
    out = katexify.katexify(page)
    assert '<svg class="sv-tex"' not in out and out.count("sv-katex") >= 2 and "font/woff2" in out
    assert katexify.prep(r"\left[\genfrac{}{}{0}{0}{a}{c}\;\genfrac{}{}{0}{0}{b}{d}\right]") == r"\begin{bmatrix}a & b \\ c & d\end{bmatrix}"
