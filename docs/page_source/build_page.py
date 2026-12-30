"""Builds docs/index.html of this repository, the project page at https://darkeyes.github.io/psfollow/.

Run:  python3 docs/page_source/build_page.py            (from any folder; no argument is needed)
It reads demo_data.json next to this file (written by make_demo_data.py) and three figures from results/.
The three small drawings at the top are schematic. They are computed here from one fixed smooth curve."""
import os, sys, shutil, json
import numpy as np
REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOCS = os.path.join(REPO, "docs")
BLUE, ORANGE = "#1b5cab", "#b0470f"

# ---- three small drawings: one leader, three kinds of follower (a schematic, from a fixed smooth curve)
n, d = 150, 13
tt = np.arange(n + d) / (n + d)
x = 0.95 * np.sin(2 * np.pi * (1.35 * tt + 0.18)) + 0.5 * np.sin(2 * np.pi * (3.2 * tt + 0.55)) + 0.22 * np.sin(2 * np.pi * (6.4 * tt + 0.1))
x = (x - x.mean()) / x.std()
U = x[d:d + n]
Wpos = x[:n]                              # W(t) = U(t - d)
W_, H_, PAD = 320, 168, 8

def path(y, lo, hi, top, bottom):
    xs = PAD + np.arange(len(y)) * (W_ - 2 * PAD) / (len(y) - 1)
    ys = bottom - (y - lo) / (hi - lo) * (bottom - top)
    return "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys)), xs, ys

def panel(kind):
    lo, hi = min(U.min(), Wpos.min()), max(U.max(), Wpos.max())
    if kind == "position":
        pu, xs, yu = path(U, lo, hi, 34, 160); pw, _, yw = path(Wpos, lo, hi, 34, 160)
    elif kind == "shape":
        pu, xs, yu = path(U, lo, hi, 34, 104); pw, _, yw = path(0.6 * Wpos, lo, hi, 106, 166)
    else:
        pu, xs, yu = path(U, lo, hi, 34, 104); pw, _, yw = path(-0.6 * Wpos, lo, hi, 106, 166)
    p = int(np.argmax(U[30:120])) + 30                      # one clear peak of the leader
    q = p + d                                               # the same event in the follower
    bar = yu[p] - 12
    lag = (f'<line x1="{xs[p]:.1f}" y1="{yu[p]-2:.1f}" x2="{xs[p]:.1f}" y2="{bar:.1f}" class="tick"/>'
           f'<line x1="{xs[q]:.1f}" y1="{yw[q]-2:.1f}" x2="{xs[q]:.1f}" y2="{bar:.1f}" class="tick"/>'
           f'<line x1="{xs[p]:.1f}" y1="{bar:.1f}" x2="{xs[q]:.1f}" y2="{bar:.1f}" class="lagbar"/>'
           f'<text x="{(xs[p]+xs[q])/2:.1f}" y="{bar-6:.1f}" text-anchor="middle" class="lagtxt">lag d</text>')
    lab = (f'<text x="{PAD}" y="{H_+20}" fill="{BLUE}" class="lbl">leader U</text>'
           f'<text x="{PAD+74}" y="{H_+20}" fill="{ORANGE}" class="lbl">follower W</text>')
    return (f'<svg viewBox="0 0 {W_} {H_+28}" role="img" aria-label="{kind}: a leader and its follower over time">'
            f'<path d="{pu}" fill="none" stroke="{BLUE}" stroke-width="2.4" stroke-linejoin="round"/>'
            f'<path d="{pw}" fill="none" stroke="{ORANGE}" stroke-width="2.4" stroke-linejoin="round"/>'
            f'{lag}{lab}</svg>')

svg = {k: panel(k) for k in ("position", "shape", "mirror")}

# ---- figures of the paper, copied beside the page
os.makedirs(os.path.join(DOCS, "figures"), exist_ok=True)
for src, dst in [("figure_following_examples.png", "following_examples.png"), ("figure_overview.png", "overview.png"), ("figure_offset_sweep.png", "offset_sweep.png")]:
    shutil.copyfile(os.path.join(REPO, "results", src), os.path.join(DOCS, "figures", dst))

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PS-Follow: who follows whom in time series</title>
<meta name="description" content="PS-Follow (Position and Shape Following) infers who follows whom in a pair of time series, with what lag, and in which sense. A package for Python and for R, with one parameter.">
<style>
:root{--ink:#16202b;--soft:#4a5665;--rule:#d5dbe2;--wash:#f2f5f8;--lead:#1b5cab;--follow:#b0470f;--page:#ffffff;
  --text:Charter,"Bitstream Charter","Iowan Old Style","Palatino Linotype",Georgia,serif;
  --ui:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:ui-monospace,"SF Mono",Menlo,Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:4.2rem}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--page);color:var(--ink);font-family:var(--text);font-size:1.125rem;line-height:1.62}
a{color:var(--lead);text-underline-offset:.18em}
a:focus-visible,button:focus-visible{outline:3px solid var(--follow);outline-offset:2px}
.bar{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--rule);font-family:var(--ui);font-size:.94rem}
.bar nav{max-width:66rem;margin:0 auto;padding:.7rem 1.4rem;display:flex;flex-wrap:wrap;gap:.25rem 1.3rem;align-items:baseline}
.bar a{color:var(--ink);text-decoration:none}
.bar a:hover{text-decoration:underline}
.bar .name{font-weight:700;margin-right:auto}
main{max-width:66rem;margin:0 auto;padding:0 1.4rem}
.col{max-width:41rem}
header.top{padding:3.6rem 0 1.4rem}
.hero{display:grid;grid-template-columns:minmax(0,1fr) 18.5rem;gap:2.6rem;align-items:center}
.film{margin:0}
.film video{display:block;width:100%;height:auto;aspect-ratio:4/5;border-radius:12px;background:#0f2038}
.film figcaption{font-family:var(--ui);font-size:.86rem;margin-top:.5rem}
h1{font-size:clamp(2.6rem,7vw,4.4rem);line-height:1.02;margin:0 0 1.1rem;letter-spacing:-.015em;font-weight:700}
.lead{font-size:clamp(1.3rem,2.6vw,1.7rem);line-height:1.32;margin:0 0 1rem;max-width:34rem}
.sub{color:var(--soft);margin:0 0 1.6rem;max-width:36rem}
.get{display:flex;flex-wrap:wrap;gap:.8rem 1rem;align-items:center;font-family:var(--ui);font-size:.98rem}
.pip{display:flex;align-items:center;background:var(--ink);color:#fff;border-radius:4px;font-family:var(--mono);font-size:.98rem}
.pip code{padding:.62rem .9rem}
.pip button{font:inherit;font-family:var(--ui);font-size:.86rem;color:#fff;background:transparent;border:0;border-left:1px solid #46525f;padding:.62rem .8rem;cursor:pointer}
.pip button:hover{background:#2b3846}
.btn{display:inline-block;padding:.56rem .95rem;border:1.5px solid var(--ink);border-radius:4px;color:var(--ink);text-decoration:none}
.btn:hover{background:var(--wash)}
.kinds{display:grid;grid-template-columns:repeat(3,1fr);gap:1.6rem 2rem;margin:2.6rem 0 0;padding:0;list-style:none}
.kinds svg{display:block;width:100%;height:auto}
.kinds h3{font-size:1.06rem;margin:.5rem 0 .1rem}
.kinds p{margin:0;color:var(--soft);font-size:1rem;line-height:1.45}
.kinds .formula{font-family:var(--mono);font-size:.86rem;color:var(--ink);white-space:nowrap}
.tick{stroke:#8a95a3;stroke-width:1;stroke-dasharray:2 3}
.lagbar{stroke:var(--ink);stroke-width:1.4}
.lagtxt{font-family:var(--ui);font-size:12px;fill:var(--ink)}
.lbl{font-family:var(--ui);font-size:12.5px;font-weight:600}
section{padding:3.2rem 0 0}
section>h2{font-size:1.9rem;line-height:1.15;margin:0 0 1rem;letter-spacing:-.01em;padding-top:1.4rem;border-top:1px solid var(--rule)}
h3{font-size:1.15rem;margin:1.6rem 0 .4rem}
p{margin:0 0 1rem}
ul,ol{margin:0 0 1rem;padding-left:1.3rem}
li{margin:.35rem 0}
figure{margin:1.8rem 0 1.4rem}
figure img{display:block;width:100%;height:auto;border:1px solid var(--rule);border-radius:3px;background:#fff}
figure.narrow img{max-width:30rem}
figcaption{font-size:.98rem;color:var(--soft);margin-top:.6rem;max-width:41rem}
pre{background:var(--wash);border:1px solid var(--rule);border-radius:4px;padding:.9rem 1rem;overflow-x:auto;font-family:var(--mono);font-size:.9rem;line-height:1.5;margin:0 0 1rem}
code{font-family:var(--mono);font-size:.9em}
pre .out{color:var(--follow)}
.tablewrap{overflow-x:auto;margin:1.2rem 0 1rem}
table{border-collapse:collapse;font-family:var(--ui);font-size:.97rem;min-width:34rem}
caption{caption-side:top;text-align:left;font-family:var(--text);font-size:1rem;color:var(--soft);padding-bottom:.5rem}
th,td{text-align:left;padding:.5rem 1.1rem .5rem 0;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:600;border-bottom:1.5px solid var(--ink)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
td.best{font-weight:700}
footer{margin:4rem 0 0;padding:1.6rem 0 3rem;border-top:1px solid var(--rule);font-size:1rem;color:var(--soft)}
footer p{max-width:41rem}
.demo{--k-pos:#1e7d48;--k-shape:#6a3fc4;--k-mir:#c22a6e;--k-zero:#946200;--k-none:#5f6b78;font-family:var(--ui);margin:1.6rem 0 0}
.demo-row{display:flex;flex-wrap:wrap;gap:.55rem .6rem;align-items:center;margin:0 0 .8rem}
.demo-row .cap{font-size:.92rem;color:var(--soft);margin-right:.2rem}
.demo-row .grp{display:inline-flex;flex-wrap:wrap;gap:.5rem;align-items:center}
.demo-row .gap{width:1.2rem}
.demo button{font:inherit;font-size:.95rem;color:var(--ink);background:#fff;border:1.5px solid var(--rule);border-radius:9px;padding:.5rem .8rem;cursor:pointer;line-height:1.2}
.demo button:hover{border-color:#8a95a3}
.demo button[aria-pressed="true"]{border-color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink);background:var(--wash);font-weight:600}
.demo button:disabled{opacity:.45;cursor:default}
.demo .kind{display:flex;align-items:center;gap:.55rem;padding:.42rem .8rem .42rem .5rem}
.demo .kind svg{width:46px;height:26px;flex:none}
.demo .dot{display:inline-block;width:.7em;height:.7em;border-radius:50%;margin-right:.4em;vertical-align:baseline}
.demo-main{display:grid;grid-template-columns:minmax(0,1.75fr) minmax(15.5rem,1fr);gap:1.4rem;align-items:start;margin-top:1.2rem}
.demo-plot{border:1px solid var(--rule);border-radius:10px;padding:.8rem .8rem .7rem;background:#fff}
.demo-legend{display:flex;flex-wrap:wrap;gap:.2rem 1.2rem;font-size:.92rem;margin:0 0 .3rem .2rem}
.demo-legend b{font-weight:600}
.demo-plot svg{display:block;width:100%}
.demo-plot text{font-family:var(--ui);font-size:12px;fill:var(--soft)}
.demo-key{display:flex;flex-wrap:wrap;gap:.2rem 1rem;font-size:.86rem;color:var(--soft);margin:.2rem 0 0 .2rem}
.demo-key i{display:inline-block;width:.85em;height:.85em;border-radius:2px;margin-right:.35em;vertical-align:-.08em}
.demo-align{display:flex;flex-wrap:wrap;gap:.5rem .9rem;align-items:center;margin:.8rem 0 0 .2rem}
.demo-align p{margin:0;font-size:.92rem;color:var(--soft);flex:1 1 14rem}
.demo-card{border-radius:10px;border:1px solid var(--rule);border-left:8px solid var(--k);background:var(--wash);background:color-mix(in srgb,var(--k) 9%,#fff);padding:1.1rem 1.2rem 1.2rem}
.demo-card .who{font-size:.92rem;color:var(--soft);margin:0 0 .35rem}
.demo-card .say{font-family:var(--text);font-size:1.75rem;line-height:1.15;font-weight:700;margin:0 0 .7rem;letter-spacing:-.01em}
.demo-card .say .b{color:var(--lead)}
.demo-card .say .o{color:var(--follow)}
.demo-card .chips{display:flex;flex-wrap:wrap;gap:.45rem;margin:0 0 .9rem}
.demo-card .chip{display:inline-block;background:var(--k);color:#fff;font-weight:600;font-size:.98rem;border-radius:999px;padding:.3rem .85rem;border:1.5px solid var(--k)}
.demo-card .chip.lag{background:#fff;color:var(--ink)}
.demo-card .more{font-size:.9rem;color:var(--soft);margin:0;line-height:1.5;font-variant-numeric:tabular-nums}
.demo-notes{font-family:var(--text);font-size:.98rem;color:var(--soft);margin-top:1rem}
.demo-test{margin-top:2.2rem}
.demo-test h3{font-family:var(--text);font-size:1.35rem;margin:0 0 .5rem}
.demo-test .say2{font-family:var(--text);font-size:1.125rem;line-height:1.62;margin:0 0 1rem}
.demo-test-main{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:1.4rem;align-items:start}
.demo-skey{font-size:.88rem;color:var(--soft);display:flex;flex-wrap:wrap;gap:.25rem 1rem;margin:0 0 .6rem;align-items:center}
.demo-skey svg{width:14px;height:14px;vertical-align:-2px;margin-right:.3em}
.strip{border:1px solid var(--rule);border-left:8px solid var(--k);border-radius:10px;padding:.75rem 1rem .85rem;margin:0 0 1rem;background:#fff}
.strip .t{font-weight:600;margin:0 0 .1rem;font-size:1rem}
.strip svg{display:block;width:100%}
.strip text{font-family:var(--ui);font-size:12px;fill:var(--soft)}
.strip .v{margin:.35rem 0 0;font-size:.93rem;line-height:1.5;font-variant-numeric:tabular-nums}
.strip .tag{display:inline-block;border-radius:999px;padding:.1rem .65rem;font-weight:600;font-size:.86rem;color:#fff;background:var(--k);white-space:nowrap}
.strip .tag.off{background:var(--k-none)}
@media (max-width:900px){.hero{grid-template-columns:1fr;gap:1.8rem}.film{max-width:21rem}.demo-test-main{grid-template-columns:1fr}.demo-main{grid-template-columns:1fr}.demo-card{order:-1}.demo-row .gap{display:none}}
@media (max-width:760px){body{font-size:1.05rem}.kinds{grid-template-columns:1fr;max-width:26rem}header.top{padding-top:2.4rem}}
</style>
</head>
<body>
<div class="bar"><nav aria-label="Sections">
<a class="name" href="#top">PS-Follow</a>
<a href="#try">Try it</a><a href="#why">Why</a><a href="#report">What it reports</a><a href="#how">How it works</a><a href="#install">Install</a><a href="#results">Results</a><a href="#limits">Limits</a><a href="#data">Data</a>
<a href="https://www.alphaxiv.org/abs/2612.ps-follow-time-series-position-shape">Paper</a><a href="https://github.com/DarkEyes/psfollow">GitHub</a><a href="https://pypi.org/project/psfollow/">PyPI</a><a href="r.html">R package</a>
</nav></div>
<main id="top">
<header class="top">
<div class="hero">
<div class="intro">
<h1>PS-Follow</h1>
<p class="lead">Who follows whom in a pair of time series, with what lag, and in which sense.</p>
<p class="sub">PS-Follow, short for Position and Shape Following, is a package for Python and for <a href="r.html">R</a>. You set one value, the maximum lag.</p>
<div class="get">
<div class="pip"><code id="pipcmd">pip install psfollow</code><button type="button" id="copy" aria-label="Copy the install command">Copy</button></div>
<a class="btn" href="https://www.alphaxiv.org/abs/2612.ps-follow-time-series-position-shape">Paper on alphaXiv</a>
<a class="btn" href="https://github.com/DarkEyes/psfollow">Code on GitHub</a>
<a class="btn" href="https://pypi.org/project/psfollow/">Package on PyPI</a>
<a class="btn" href="r.html">R package</a>
</div>
</div>
<figure class="film">
<video controls playsinline preload="metadata" poster="media/ps-follow-cover.jpg" width="1080" height="1350" aria-label="Video: the three kinds of following on real data">
<source src="media/ps-follow.mp4" type="video/mp4">
<a href="media/ps-follow.mp4">Watch the video (MP4, 34 seconds)</a>
</video>
<figcaption>The three kinds of following on real data. 34 seconds, with sound.</figcaption>
</figure>
</div>
<ul class="kinds">
<li>__SVG_POSITION__<h3>Following in position</h3><p>The follower takes the same values, later.<br><span class="formula">W(t) = U(t − d)</span></p></li>
<li>__SVG_SHAPE__<h3>Following in shape</h3><p>The follower repeats the pattern, with another scale and another level.<br><span class="formula">W(t) = a U(t − d) + c</span></p></li>
<li>__SVG_MIRROR__<h3>Mirrored shape</h3><p>The follower does the opposite, later. The scale a is negative.<br><span class="formula">W(t) = a U(t − d) + c, a &lt; 0</span></p></li>
</ul>
</header>

<section id="try">
<h2>Try it</h2>
<p class="col">Choose how the two series are related. PS-Follow gets only the two series. It reports who follows whom, in which sense, and with what lag.</p>
<div class="demo" id="demo">
<div class="demo-row" role="group" aria-label="Relation between the two series" id="d-kind">
<button type="button" class="kind" data-v="copy"><span>Same values, later</span></button>
<button type="button" class="kind" data-v="units"><span>Other scale and level, later</span></button>
<button type="button" class="kind" data-v="mirror"><span>Mirrored, later</span></button>
<button type="button" class="kind" data-v="same"><span>Same time</span></button>
<button type="button" class="kind" data-v="none"><span>No relation</span></button>
</div>
<div class="demo-row">
<span role="group" aria-label="Later series" id="d-later" class="grp">
<span class="cap">Later series</span>
<button type="button" data-v="orange"><span class="dot" style="background:var(--follow)"></span>Orange</button>
<button type="button" data-v="blue"><span class="dot" style="background:var(--lead)"></span>Blue</button>
</span>
<span class="gap"></span>
<span role="group" aria-label="Noise" id="d-noise" class="grp">
<span class="cap">Noise</span>
<button type="button" data-v="low">Low</button>
<button type="button" data-v="high">High</button>
</span>
</div>
<div class="demo-main">
<div class="demo-plot">
<div class="demo-legend"><span><span class="dot" style="background:var(--lead)"></span><b>Blue</b> series U</span><span><span class="dot" style="background:var(--follow)"></span><b>Orange</b> series W</span></div>
<div id="d-svg"></div>
<div class="demo-key" id="d-key"></div>
<div class="demo-align"><button type="button" id="d-align">Line them up</button><p id="d-aligntext" aria-live="polite"></p></div>
</div>
<div class="demo-card" id="d-card" aria-live="polite"></div>
</div>
<div class="demo-test">
<h3>Could the match be chance?</h3>
<p class="say2 col">A search finds some lag path for every pair, also for two unrelated series. Hence, PS-Follow runs a check, the shift screen. It moves the orange series far in time, by at least 300 time steps here. The values stay the same, but the timing with the blue series is broken. The same search then runs on 19 such shifted copies. A search is used only if the pair scores higher than every copy.</p>
<div class="demo-test-main">
<div class="demo-plot">
<div class="demo-legend"><span><span class="dot" style="background:var(--lead)"></span><b>Blue</b> series U</span><span><span class="dot" style="background:var(--follow)"></span><b>Orange</b>, a shifted copy</span></div>
<div id="d-svg2"></div>
<div class="demo-align"><button type="button" id="d-prev">Previous copy</button><button type="button" id="d-next">Next copy</button><p id="d-copytext" aria-live="polite"></p></div>
</div>
<div>
<p class="demo-skey"><span><svg viewBox="0 0 14 14" aria-hidden="true"><circle cx="7" cy="7" r="4.5" fill="#aab2bc"/></svg>a shifted copy</span><span><svg viewBox="0 0 14 14" aria-hidden="true"><circle cx="7" cy="7" r="4.5" fill="#b0470f" stroke="#16202b" stroke-width="2"/></svg>the copy in the plot</span><span>Farther right is a better match.</span></p>
<div id="d-strips"></div>
</div>
</div>
</div>
<div class="demo-notes col">
<p>Each report is the output of <code>psfollow</code> __DEMO_VERSION__ on one simulated pair of 1,200 time steps, with the maximum lag 20. The plot shows 160 of these time steps. A search is used if its p-value is at most 0.05, and 0.05 is the smallest possible p-value with 19 shifted copies. A dot is the mean score along the best lag path. For each copy, the time steps next to its wrap-around point are left out for the copy and for the pair. The script <a href="https://github.com/DarkEyes/psfollow/blob/main/docs/page_source/make_demo_data.py"><code>docs/page_source/make_demo_data.py</code></a> computes all of these numbers.</p>
</div>
</div>
<script type="application/json" id="demo-data">__DEMO_DATA__</script>
</section>

<section id="why">
<h2>A follower can follow in two ways</h2>
<div class="col">
<p>Given two time series U and W, we say that W follows U if W repeats what U did some time steps earlier. PS-Follow separates two senses of following.</p>
<ul>
<li><strong>Following in position.</strong> W takes the same values as U after a lag. For example, a baboon walks along the path of another baboon and reaches each place some seconds later.</li>
<li><strong>Following in shape.</strong> W repeats the pattern of U after a lag, with another scale or another level. For example, the streamflow of a catchment rises after the rainfall, in other units. If the scale is negative, then W is a mirrored follower.</li>
</ul>
<p>Position implies shape. Shape never implies position.</p>
<p>Each kind needs its own measure. A measure on raw values misses a follower with another scale, another level, or a mirror. A measure on the pattern alone misses a follower on a path, where the lag sits in the level of the series. Hence, PS-Follow runs two searches and says which one gave the report.</p>
</div>
<figure><img src="figures/following_examples.png" alt="Three plots of a leader and a follower over time: two baboons, rainfall and streamflow, and gas input and carbon dioxide." width="2100" height="585" loading="lazy">
<figcaption>Three kinds of following in real data. (a) Baboon 6 reaches the positions of baboon 1 later. (b) In one catchment, the streamflow repeats the pulses of the rainfall two days later, in other units. (c) Carbon dioxide falls after the gas input rises.</figcaption></figure>
</section>

<section id="report">
<h2>What PS-Follow reports</h2>
<div class="col">
<p>For every time step, PS-Follow gives one report.</p>
<ul>
<li><strong>The direction.</strong> W follows U, U follows W, or no direction.</li>
<li><strong>The relation.</strong> Position, shape, or none. For a shape relation, the report says whether the follower is mirrored, and it gives the fitted scale and level.</li>
<li><strong>The lag.</strong> One lag per time step, so the lag can change over time.</li>
<li><strong>Zero lag.</strong> A pair that matches at zero lag is reported as equivalent, and not as following.</li>
<li><strong>A p-value for each search.</strong> It answers one question: does the pair match better than a pair with a broken time alignment?</li>
</ul>
<p>The time series can have several dimensions, such as positions in the plane.</p>
</div>
</section>

<section id="how">
<h2>How it works</h2>
<div class="col">
<p>Given a maximum lag, PS-Follow has four steps.</p>
<ol>
<li><strong>Two searches.</strong> Each search builds a score table, with one score for every candidate lag at every time step, and finds a lag path through the table. A lag path is one lag per time step that changes slowly over time. The position search asks whether the values of the two series are close. The shape search asks whether the two series rise and fall together, or in opposite directions for a mirrored dimension.</li>
<li><strong>Shift screen.</strong> A search is used only if its lag path scores higher than the lag paths of 19 copies of W that are shifted in time. A shifted copy keeps the values of W and loses the timing.</li>
<li><strong>Window vote.</strong> Overlapping windows vote on the direction.</li>
<li><strong>Report.</strong> PS-Follow reports the direction from the position search first, since position implies shape. Otherwise, the report comes from the shape search.</li>
</ol>
</div>
<figure><img src="figures/overview.png" alt="The steps of PS-Follow on one pair, in two rows for the position search and the shape search: input, score table with lag path, shift screen, window vote, and report." width="2100" height="624" loading="lazy">
<figcaption>One real run on a mirrored follower, W(t) = −2 U(t − 10) + 5 + noise, with a maximum lag of 20. The position search fails its shift screen (p = 0.75). The shape search passes (p = 0.05). The report is shape, mirrored, with lag 10.</figcaption></figure>
</section>

<section id="install">
<h2>Install and use</h2>
<div class="col">
<pre>pip install psfollow</pre>
<p>The package needs numpy only. A part of the package is written in C and is built at install time, so pip needs a C compiler. Linux and macOS are supported. Windows is not supported yet.</p>
<p>If you prefer R, then we have an R package here: <a href="r.html">PS-Follow in R</a>. The example below is in Python.</p>
<h3>Example: a mirrored follower</h3>
<p>Here, W does the opposite of U after 10 time steps, with another scale and another level.</p>
<pre>import numpy as np
import psfollow

rng = np.random.default_rng(1)
T, d = 2000, 10
X = np.convolve(rng.standard_normal(T + d + 14), np.ones(15) / 15, mode="valid")
U = X[d:]                                              # the leader
W = -2 * X[:T] + 5 + 0.05 * rng.standard_normal(T)     # W(t) = -2 U(t - 10) + 5 + noise

res = psfollow.analyze(U, W, delta=20, rng=rng, distance_test=True)

res["outcome"], res["relation"], res["detail"]
<span class="out">('W_follows_U', 'shape', 'mirrored')</span>

float(np.nanmedian(res["delay"]))
<span class="out">10.0</span>

res["shape"]["p_value"], res["position"]["p_value"]
<span class="out">(0.05, 0.75)</span></pre>
<p>PS-Follow finds the mirror and the lag of 10 time steps. The argument <code>delta</code> is the maximum lag, and the package calls the lag <code>delay</code>.</p>
<h3>How to choose <code>delta</code></h3>
<p><code>delta</code> = the longest plausible lag, divided by the time between two readings. Example. Two gauges lie on one river. Each gauge gives one reading every 15 minutes. A flood wave needs about 6 to 18 hours from the upper gauge to the lower gauge. Hence, the longest plausible lag is 24 hours. 24 hours has 1,440 minutes, or 96 time steps in this setting (one time step is 15 minutes). Hence, <code>delta = 96</code>.</p>
<p>The <a href="https://github.com/DarkEyes/psfollow#readme">README</a> says more on how to choose <code>delta</code>, and it lists the other settings with their defaults. It also has more examples: a pair of baboons, many pairs of one dataset, long series at a rough resolution, and a table of every output.</p>
</div>
</section>

<section id="results">
<h2>Results</h2>
<div class="col">
<p>We score one decision per pair. A right decision names the expected direction. In simulation, PS-Follow recovers all 600 expected directions, and it reports a direction for one of 240 pairs that have no direction to find.</p>
</div>
<div class="tablewrap"><table>
<caption>F1 score over whole pairs. The best baseline is the one with the highest F1 score on that data.</caption>
<thead><tr><th>Data</th><th class="num">Pairs</th><th class="num">PS-Follow</th><th class="num">Best baseline</th><th>Its name</th></tr></thead>
<tbody>
<tr><td>Fish, golden shiners, 24 trials</td><td class="num">9,330</td><td class="num best">0.70</td><td class="num">0.67</td><td>FOL-2</td></tr>
<tr><td>Baboons, the others follow ID 3</td><td class="num">15</td><td class="num best">1.00</td><td class="num">0.97</td><td>FOL-2</td></tr>
<tr><td>Baboons, the others follow ID 1</td><td class="num">15</td><td class="num best">1.00</td><td class="num best">1.00</td><td>FOL-2</td></tr>
<tr><td>Rainfall and streamflow, 90 catchments</td><td class="num">270</td><td class="num best">0.61</td><td class="num">0.46</td><td>PCMCI+</td></tr>
<tr><td>Simulation, 14 cases</td><td class="num">840</td><td class="num best">1.00</td><td class="num">0.89</td><td>PCMCI+</td></tr>
</tbody></table></div>
<div class="col">
<p>On three single pairs, two river pairs and a gas furnace, PS-Follow gives the correct direction for all three. No baseline gives the correct direction on all three.</p>
<p>Each baseline is strong on one kind of data. FOL-2 follows positions and fails for another scale or a mirror. PCMCI+ finds lagged links between patterns and makes few calls on trajectories. PS-Follow does not win every case. In simulation, it is the only method that is right in every kind of case.</p>
<p>The repository holds the baselines, the experiments, the data, and the result files. <a href="https://github.com/DarkEyes/psfollow/blob/main/REPRODUCE.md">REPRODUCE.md</a> gives the command for every result.</p>
</div>
</section>

<section id="limits">
<h2>Limits</h2>
<div class="col">
<ul>
<li><strong>An offset can look like a lag.</strong> Two series move on the same straight path at a constant velocity, and the follower has an offset along the path. Then, the direction can be found only if the largest offset plus the largest noise is below the distance that the leader moves during the shortest lag. Beyond this boundary, the data of a follower look the same as the data of a leader. PS-Follow then reports the reversed direction, and so does a method based on dynamic time warping.</li>
<li><strong>One river pair is partly wrong.</strong> On the Yellowstone River, the decision for the whole pair is correct, but the reported direction is reversed for a part of April and May.</li>
<li><strong>Units.</strong> Following in position compares raw values. Hence, the two series and their dimensions need the same units.</li>
<li><strong>The p-value of the shape search.</strong> In our tests on unrelated pairs at the level 0.05, the shape search passed on about 8% to 10% of the pairs. Read this p-value with some caution.</li>
<li><strong>Meaning.</strong> PS-Follow reports a time-lagged match of two series. It does not prove causation.</li>
</ul>
</div>
<figure class="narrow"><img src="figures/offset_sweep.png" alt="Two plots against the offset: the median lag of the position search, and the share of time steps by reported direction, which switches from right to reversed at the boundary." width="1005" height="975" loading="lazy">
<figcaption>Offset sweep on a straight path, 60 simulated pairs per offset, with a true lag of 10 at speed 1. Top: the median lag of the position search against the predicted lag. Bottom: the share of time steps by reported direction. The direction switches at the boundary, where the offset equals 10.</figcaption></figure>
</section>

<section id="data">
<h2>Data and credits</h2>
<div class="col">
<ul>
<li><strong>Fish.</strong> 24 trials of golden shiners. Strandburg-Peshkin et al. (2013), Current Biology 23(17).</li>
<li><strong>Baboons.</strong> One event of group movement of 16 wild baboons. Strandburg-Peshkin, Farine, Couzin, and Crofoot (2015), Science 348(6241), 1358-1361.</li>
<li><strong>Rivers.</strong> Discharge of the Yellowstone River and the Potomac River, from the United States Geological Survey.</li>
<li><strong>Gas furnace.</strong> The gas furnace series of Box and Jenkins.</li>
<li><strong>Rainfall and streamflow.</strong> The CAMELS dataset. Newman et al. (2015) and Addor et al. (2017), Hydrology and Earth System Sciences.</li>
</ul>
<p>The file <a href="https://github.com/DarkEyes/psfollow/blob/main/data/README.md">data/README.md</a> has the full sources and how each file is made.</p>
<h3>Earlier work behind PS-Follow</h3>
<ul>
<li>Amornbunchornvej and Berger-Wolf (2018). Framework for Inferring Leadership Dynamics of Complex Movement from Time Series. SIAM International Conference on Data Mining.</li>
<li>Amornbunchornvej, Brugere, Strandburg-Peshkin, Farine, Crofoot, and Berger-Wolf (2018). Coordination Event Detection and Initiator Identification in Time Series Data. ACM Transactions on Knowledge Discovery from Data. <a href="https://doi.org/10.1145/3201406">doi:10.1145/3201406</a></li>
</ul>
</div>
</section>

<footer>
<p>PS-Follow is developed by Chainarong Amornbunchornvej (<a href="https://orcid.org/0000-0003-3131-0370">ORCID</a>), NECTEC, Thailand. If you use PS-Follow, then please cite the <a href="https://www.alphaxiv.org/abs/2612.ps-follow-time-series-position-shape">paper</a>.</p>
<pre>@misc{2612.ps-follow-time-series-position-shape,
      title={PS-Follow: Inferring Who Follows Whom in Time Series from Position and Shape},
      author={Chainarong Amornbunchornvej},
      year={2026},
      publisher={alphaXiv},
      doi={10.83249/bxen-ba81},
      url={https://www.alphaxiv.org/abs/2612.ps-follow-time-series-position-shape},
}</pre>
<p>The code has the MIT license.</p>
</footer>
</main>
<script>
document.getElementById("copy").addEventListener("click", function () {
  var b = this, t = document.getElementById("pipcmd").textContent;
  function done(ok) { b.textContent = ok ? "Copied" : "Press Ctrl+C"; setTimeout(function () { b.textContent = "Copy"; }, 1600); }
  if (navigator.clipboard && navigator.clipboard.writeText) { navigator.clipboard.writeText(t).then(function () { done(true); }, function () { done(false); }); }
  else { done(false); }
});

(function () {
  var box = document.getElementById("demo");
  if (!box) { return; }
  var D = JSON.parse(document.getElementById("demo-data").textContent);
  var NS = "http://www.w3.org/2000/svg";
  var KIND = { 0: ["none", "no report"], 1: ["pos", "position"], 2: ["shape", "shape"], 3: ["mir", "mirrored shape"], 4: ["zero", "zero lag"] };
  var css = getComputedStyle(box);
  function kcol(code) { return css.getPropertyValue("--k-" + KIND[code][0]).trim(); }
  var BLUE = "#1b5cab", ORANGE = "#b0470f";
  var st = { kind: "copy", later: "orange", noise: "low" }, s = 0, raf = 0;
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function el(name, attrs, parent) { var e = document.createElementNS(NS, name); for (var k in attrs) { e.setAttribute(k, attrs[k]); } if (parent) { parent.appendChild(e); } return e; }
  function cur() { var two = st.kind !== "same" && st.kind !== "none"; return D.sets[st.kind + "|" + (two ? st.later : "orange") + "|" + st.noise]; }

  // small pictures on the five buttons
  function f(x) { return Math.sin(1.3 * x) + 0.45 * Math.sin(2.9 * x + 0.8); }
  function g(x) { return Math.sin(2.1 * x + 2) + 0.5 * Math.sin(0.9 * x); }
  var ICON = { copy: function (x) { return [f(x), f(x - 0.9)]; }, units: function (x) { return [0.55 * f(x) - 0.75, 0.95 * f(x - 0.9) + 0.6]; },
               mirror: function (x) { return [0.6 * f(x) - 0.7, -0.6 * f(x - 0.9) + 0.7]; }, same: function (x) { return [f(x) - 0.12, f(x) + 0.12]; }, none: function (x) { return [0.6 * f(x) - 0.7, 0.6 * g(x) + 0.7]; } };
  Array.prototype.forEach.call(document.querySelectorAll("#d-kind button"), function (b) {
    var sv = el("svg", { viewBox: "0 0 46 26", "aria-hidden": "true" }), pa = ["", ""], i, x, y;
    for (i = 0; i <= 40; i++) { x = 6 * i / 40; y = ICON[b.getAttribute("data-v")](x); pa[0] += (i ? "L" : "M") + (3 + i).toFixed(1) + " " + (13 - 6.4 * y[0]).toFixed(1); pa[1] += (i ? "L" : "M") + (3 + i).toFixed(1) + " " + (13 - 6.4 * y[1]).toFixed(1); }
    el("path", { d: pa[0], fill: "none", stroke: BLUE, "stroke-width": 2, "stroke-linecap": "round" }, sv);
    el("path", { d: pa[1], fill: "none", stroke: ORANGE, "stroke-width": 2, "stroke-linecap": "round" }, sv);
    b.insertBefore(sv, b.firstChild);
  });

  function ticks(lo, hi) {
    var span = hi - lo, steps = [0.5, 1, 2, 5, 10, 20], k, out = [], v;
    for (k = 0; k < steps.length; k++) { if (span / steps[k] <= 5) { break; } }
    var step = steps[Math.min(k, steps.length - 1)];
    for (v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) { out.push(Math.round(v * 10) / 10); }
    return out;
  }

  function draw() {
    var r = cur(), host = document.getElementById("d-svg"), W = Math.max(300, host.clientWidth), H = W < 520 ? 270 : 310;
    var ml = 34, mr = 10, mt = 10, pb = H - 76, n = r.u.length, pw = W - ml - mr, i;
    var lo = Math.min.apply(null, r.u.concat(r.w)), hi = Math.max.apply(null, r.u.concat(r.w)), pad = 0.07 * (hi - lo); lo -= pad; hi += pad;
    function X(i) { return ml + pw * i / (n - 1); }
    function Y(v) { return mt + (pb - mt) * (hi - v) / (hi - lo); }
    host.textContent = "";
    var sv = el("svg", { viewBox: "0 0 " + W + " " + H, height: H, role: "img", "aria-label": "The two series over 160 time steps, and the report of PS-Follow for each time step" }, host);
    var cp = el("clipPath", { id: "d-clip" }, el("defs", {}, sv)); el("rect", { x: ml, y: mt - 4, width: pw, height: pb - mt + 8 }, cp);
    ticks(lo, hi).forEach(function (v) {
      el("line", { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), stroke: "#e6eaef", "stroke-width": 1 }, sv);
      el("text", { x: ml - 7, y: Y(v) + 4, "text-anchor": "end" }, sv).textContent = v;
    });
    for (i = 0; i < n; i += (W < 520 ? 100 : 50)) {
      el("line", { x1: X(i), x2: X(i), y1: pb + 44, y2: pb + 49, stroke: "#8a95a3" }, sv);
      el("text", { x: X(i), y: pb + 63, "text-anchor": i ? "middle" : "start" }, sv).textContent = (i ? "" : "time step ") + (D.t0 + i);
    }
    function line(arr, shift, a, c, t) {
      var d = "", k, y;
      for (k = 0; k < arr.length; k++) { y = arr[k] + t * ((arr[k] - c) / a - arr[k]); d += (k ? "L" : "M") + X(k - t * shift).toFixed(1) + " " + Y(y).toFixed(1); }
      return d;
    }
    el("path", { d: line(r.u, 0, 1, 0, 0), fill: "none", stroke: BLUE, "stroke-width": 2.2, "stroke-linejoin": "round", "clip-path": "url(#d-clip)" }, sv);
    var op = el("path", { d: line(r.w, r.lag || 0, r.a, r.c, s), fill: "none", stroke: ORANGE, "stroke-width": 2.2, "stroke-linejoin": "round", "clip-path": "url(#d-clip)" }, sv);
    draw.orange = function () { op.setAttribute("d", line(r.w, r.lag || 0, r.a, r.c, s)); };
    // the report for each time step, as a band under the plot
    el("text", { x: ml, y: pb + 22, "text-anchor": "start" }, sv).textContent = "Report for each time step";
    var i0 = 0, seen = {};
    r.seg.forEach(function (q) {
      var x0 = Math.max(ml, X(i0 - 0.5)), x1 = Math.min(W - mr, X(i0 + q[1] - 0.5));
      el("rect", { x: x0 + 1, y: pb + 28, width: Math.max(0, x1 - x0 - 2), height: 12, rx: 3, fill: kcol(q[0]) }, sv);
      seen[q[0]] = 1; i0 += q[1];
    });
    var key = document.getElementById("d-key"); key.textContent = "";
    Object.keys(seen).forEach(function (code) { var sp = document.createElement("span"), sw = document.createElement("i"); sw.style.background = kcol(code); sp.appendChild(sw); sp.appendChild(document.createTextNode(KIND[code][1])); key.appendChild(sp); });
  }

  function card() {
    var r = cur(), c = document.getElementById("d-card"), code = r.call === "zero" ? 4 : r.call === "none" ? 0 : r.rel === "position" ? 1 : r.mir ? 3 : 2;
    c.style.setProperty("--k", kcol(code)); c.textContent = "";
    function add(tag, cls, text) { var e = document.createElement(tag); if (cls) { e.className = cls; } if (text !== undefined) { e.textContent = text; } c.appendChild(e); return e; }
    add("p", "who", "PS-Follow reports");
    var say = add("p", "say");
    function word(cls, t) { var sp = document.createElement("span"); sp.className = cls; sp.textContent = t; say.appendChild(sp); }
    if (r.call === "wfu") { word("o", "Orange"); say.appendChild(document.createTextNode(" follows ")); word("b", "Blue"); }
    else if (r.call === "ufw") { word("b", "Blue"); say.appendChild(document.createTextNode(" follows ")); word("o", "Orange"); }
    else if (r.call === "zero") { say.textContent = "Same time. No one follows."; }
    else { say.textContent = "No direction"; }
    var chips = add("p", "chips");
    function chip(cls, t) { var sp = document.createElement("span"); sp.className = cls; sp.textContent = t; chips.appendChild(sp); }
    chip("chip", code === 1 ? "in position" : code === 2 ? "in shape" : code === 3 ? "in shape, mirrored" : code === 4 ? "zero lag" : "no relation found");
    if (r.call === "wfu" || r.call === "ufw") { chip("chip lag", "lag " + Math.abs(r.lag) + " time steps"); }
    var more = [];
    if (code === 2 || code === 3) { more.push("Fitted scale " + r.a.toFixed(2) + ", fitted level " + r.c.toFixed(2) + "."); }
    more.push("p-value: position search " + r.pp.toFixed(2) + ", shape search " + r.ps.toFixed(2) + ".");
    more.forEach(function (t, k) { if (k) { c.lastChild.appendChild(document.createElement("br")); c.lastChild.appendChild(document.createTextNode(t)); } else { add("p", "more", t); } });
  }

  function alignText() {
    var r = cur(), b = document.getElementById("d-align"), t = document.getElementById("d-aligntext"), can = r.call === "wfu" || r.call === "ufw";
    b.disabled = !can; b.textContent = s > 0.5 ? "Show as recorded" : "Line them up"; b.setAttribute("aria-pressed", s > 0.5 ? "true" : "false");
    if (r.call === "zero") { t.textContent = "The two series already match at the same time steps."; return; }
    if (!can) { t.textContent = "PS-Follow reports no direction, so there is nothing to line up."; return; }
    if (s < 0.5) { t.textContent = "This button moves the orange series by the reported lag" + (r.rel === "shape" ? ", and it removes the fitted scale and level." : "."); return; }
    var n = Math.abs(r.lag), txt = "Orange is moved " + n + " time steps " + (r.lag > 0 ? "earlier" : "later");
    if (r.rel === "shape") { txt += ", and its fitted scale " + r.a.toFixed(2) + " and level " + r.c.toFixed(2) + " are removed" + (r.mir ? ". The negative scale flips the line" : ""); }
    t.textContent = txt + ".";
  }


  var copy = 0;
  function nice(lo, hi, m) {
    var raw = (hi - lo) / m, mag = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10)), q = raw / mag, step = (q < 1.5 ? 1 : q < 3 ? 2 : q < 7 ? 5 : 10) * mag, out = [], v;
    for (v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) { out.push(v); }
    return { t: out, dec: Math.max(0, -Math.floor(Math.log(step) / Math.LN10 + 1e-9)) };
  }
  function drawCopy() {
    var r = cur(), T = r.wf.length, sh = r.test.shifts[copy], host = document.getElementById("d-svg2"), W = Math.max(280, host.clientWidth), H = 236;
    var ml = 34, mr = 10, mt = 10, pb = H - 32, n = r.u.length, pw = W - ml - mr, i, w = [];
    for (i = 0; i < n; i++) { w.push(r.wf[((D.t0 + i - sh) % T + T) % T]); }
    var lo = Math.min(Math.min.apply(null, r.u), Math.min.apply(null, r.wf)), hi = Math.max(Math.max.apply(null, r.u), Math.max.apply(null, r.wf)), pad = 0.07 * (hi - lo); lo -= pad; hi += pad;
    function X(i) { return ml + pw * i / (n - 1); }
    function Y(v) { return mt + (pb - mt) * (hi - v) / (hi - lo); }
    function line(arr) { var d = "", k; for (k = 0; k < arr.length; k++) { d += (k ? "L" : "M") + X(k).toFixed(1) + " " + Y(arr[k]).toFixed(1); } return d; }
    host.textContent = "";
    var sv = el("svg", { viewBox: "0 0 " + W + " " + H, height: H, role: "img", "aria-label": "The blue series and one shifted copy of the orange series" }, host);
    ticks(lo, hi).forEach(function (v) {
      el("line", { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v), stroke: "#e6eaef", "stroke-width": 1 }, sv);
      el("text", { x: ml - 7, y: Y(v) + 4, "text-anchor": "end" }, sv).textContent = v;
    });
    for (i = 0; i < n; i += (W < 520 ? 100 : 50)) {
      el("line", { x1: X(i), x2: X(i), y1: pb + 6, y2: pb + 11, stroke: "#8a95a3" }, sv);
      el("text", { x: X(i), y: pb + 25, "text-anchor": i ? "middle" : "start" }, sv).textContent = (i ? "" : "time step ") + (D.t0 + i);
    }
    el("path", { d: line(r.u), fill: "none", stroke: BLUE, "stroke-width": 2.2, "stroke-linejoin": "round" }, sv);
    el("path", { d: line(w), fill: "none", stroke: ORANGE, "stroke-width": 2.2, "stroke-linejoin": "round" }, sv);
    document.getElementById("d-copytext").textContent = "Copy " + (copy + 1) + " of 19. Orange is moved by " + sh + " time steps.";
  }
  function strips() {
    var r = cur(), host = document.getElementById("d-strips"); host.textContent = "";
    [["position", "Position search", 1], ["shape", "Shape search", (st.kind === "mirror") ? 3 : 2]].forEach(function (q) {
      var t = r.test[q[0]], box = document.createElement("div"); box.className = "strip"; box.style.setProperty("--k", kcol(q[2])); host.appendChild(box);
      var ti = document.createElement("p"); ti.className = "t"; ti.textContent = q[1]; box.appendChild(ti);
      var W = Math.max(220, box.clientWidth - 34), H = 84, ml = 10, mr = 10, base = 50, all = t["null"].concat([t.obs]);
      var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all), pad = 0.1 * (hi - lo) || 1; lo -= pad; hi += pad;
      function X(v) { return ml + (W - ml - mr) * (v - lo) / (hi - lo); }
      var sv = el("svg", { viewBox: "0 0 " + W + " " + H, height: H, role: "img", "aria-label": q[1] + ": score of the pair and of its 19 shifted copies" }, box), nt = nice(lo, hi, 4);
      el("line", { x1: ml, x2: W - mr, y1: base + 10, y2: base + 10, stroke: "#8a95a3", "stroke-width": 1 }, sv);
      nt.t.forEach(function (v) { el("line", { x1: X(v), x2: X(v), y1: base + 10, y2: base + 15, stroke: "#8a95a3" }, sv); el("text", { x: X(v), y: base + 29, "text-anchor": "middle" }, sv).textContent = v.toFixed(nt.dec); });
      // the copies, stacked where they would overlap
      var order = t["null"].map(function (v, k) { return [X(v), k]; }).sort(function (a, b) { return a[0] - b[0]; }), last = [-99, -99, -99, -99];
      var mark = null;
      order.forEach(function (o) {
        var lv = 0; while (lv < 3 && o[0] - last[lv] < 9.5) { lv++; }
        last[lv] = o[0];
        if (o[1] === copy) { mark = [o[0], base - 9 * lv]; return; }
        el("circle", { cx: o[0].toFixed(1), cy: base - 9 * lv, r: 4.5, fill: "#aab2bc", "fill-opacity": 0.85, stroke: "#fff", "stroke-width": 1 }, sv);
      });
      if (mark) { el("circle", { cx: mark[0].toFixed(1), cy: mark[1], r: 5, fill: ORANGE, stroke: "#16202b", "stroke-width": 2 }, sv); }
      var px = X(t.obs);
      el("line", { x1: px, x2: px, y1: 16, y2: base - 8, stroke: kcol(q[2]), "stroke-width": 1.5 }, sv);
      el("circle", { cx: px.toFixed(1), cy: base, r: 7.5, fill: kcol(q[2]), stroke: "#fff", "stroke-width": 2 }, sv);
      var lab = el("text", { x: px, y: 12, "text-anchor": px > W - 40 ? "end" : px < 40 ? "start" : "middle" }, sv); lab.textContent = "the pair"; lab.setAttribute("style", "fill:#16202b;font-weight:600");
      var v = document.createElement("p"); v.className = "v";
      v.appendChild(document.createTextNode(t.count + " of 19 copies score at least as high as the pair. p-value = (1 + " + t.count + ") / 20 = " + ((1 + t.count) / 20).toFixed(2) + ". "));
      var tag = document.createElement("span"); tag.className = "tag" + (t.count ? " off" : ""); tag.textContent = t.count ? "not used" : "used"; v.appendChild(tag);
      box.appendChild(v);
    });
  }
  function step(dk) { copy = (copy + dk + 19) % 19; drawCopy(); strips(); }
  document.getElementById("d-prev").addEventListener("click", function () { step(-1); });
  document.getElementById("d-next").addEventListener("click", function () { step(1); });
  function all(reset) { if (reset) { cancelAnimationFrame(raf); s = 0; copy = 0; } draw(); card(); alignText(); drawCopy(); strips(); }
  function press(groupId, key) {
    Array.prototype.forEach.call(document.querySelectorAll("#" + groupId + " button"), function (b) {
      b.setAttribute("aria-pressed", b.getAttribute("data-v") === st[key] ? "true" : "false");
      b.addEventListener("click", function () {
        st[key] = b.getAttribute("data-v");
        Array.prototype.forEach.call(document.querySelectorAll("#" + groupId + " button"), function (o) { o.setAttribute("aria-pressed", o === b ? "true" : "false"); });
        later(); all(true);
      });
    });
  }
  function later() { var off = st.kind === "same" || st.kind === "none"; Array.prototype.forEach.call(document.querySelectorAll("#d-later button"), function (b) { b.disabled = off; }); }
  press("d-kind", "kind"); press("d-later", "later"); press("d-noise", "noise"); later();

  document.getElementById("d-align").addEventListener("click", function () {
    var from = s, to = s > 0.5 ? 0 : 1, t0 = null;
    cancelAnimationFrame(raf);
    if (reduce) { s = to; draw.orange(); alignText(); return; }
    function step(now) {
      if (t0 === null) { t0 = now; }
      var p = Math.min(1, (now - t0) / 700), e = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
      s = from + (to - from) * e; draw.orange();
      if (p < 1) { raf = requestAnimationFrame(step); } else { s = to; alignText(); }
    }
    s = to > 0.5 ? 0.51 : 0.49; alignText(); s = from; raf = requestAnimationFrame(step);
  });
  var rt = 0; window.addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(function () { draw(); drawCopy(); strips(); }, 120); });
  all(true);
})();
</script>
</body>
</html>
"""
DEMO = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_data.json")))
for _r in DEMO["sets"].values():
    _r.pop("outcome", None)
DEMO.pop("seed", None)
HTML = HTML.replace("__DEMO_DATA__", json.dumps(DEMO, separators=(",", ":"))).replace("__DEMO_VERSION__", DEMO["version"])
html = HTML.replace("__SVG_POSITION__", svg["position"]).replace("__SVG_SHAPE__", svg["shape"]).replace("__SVG_MIRROR__", svg["mirror"])
open(os.path.join(DOCS, "index.html"), "w").write(html)
print("written", os.path.join(DOCS, "index.html"), len(html), "bytes")
