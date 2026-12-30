"""Writes docs/r.html, the page of the R package on the project site.

The page uses the styles of the main page, which this script reads from build_page.py. Every printed output on
the page comes from a run of the R package psfollow 0.2.3 (see the commands in each block). The figure
figures/r_baboons.png is drawn by make_r_figures.R.

Run from any folder:
    python3 docs/page_source/build_r_page.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(HERE))
DOCS = os.path.join(REPO, "docs")

source = open(os.path.join(HERE, "build_page.py")).read()
CSS = source[source.index("<style>") + len("<style>"):source.index("</style>")]

EXTRA_CSS = """
.hero-r{max-width:46rem}
.pip.long{max-width:100%}
.pip.long code{white-space:nowrap;overflow-x:auto;max-width:calc(100vw - 8.6rem)}
.console{background:var(--ink);color:#e8edf2;border:0;border-radius:6px;padding:1.1rem 1.2rem;margin:2.2rem 0 0;max-width:46rem;font-size:.86rem;line-height:1.6}
.console .in{color:#9fc4f0}
.console .cm{color:#9aa6b4}
pre .cm{color:var(--soft)}
td code,th code{white-space:nowrap}
table.args{min-width:38rem}
table.args td:nth-child(3){min-width:19rem}
"""

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PS-Follow in R: the R package psfollow</title>
<meta name="description" content="The R package psfollow: who follows whom in a pair of time series, with what lag, and in which sense. It has the same functions as the Python package and gives the same output.">
<style>__CSS__</style>
</head>
<body>
<div class="bar"><nav aria-label="Sections">
<a class="name" href="index.html">PS-Follow</a>
<a href="#install">Install</a><a href="#baboons">Baboons</a><a href="#mirror">Mirrored follower</a><a href="#test">Test</a><a href="#gate">Many pairs</a><a href="#arguments">Arguments</a><a href="#python">R and Python</a><a href="#manual">Manual</a>
<a href="index.html">Main page</a><a href="https://github.com/DarkEyes/psfollow/tree/main/r-package">GitHub</a>
</nav></div>
<main id="top">
<header class="top">
<div class="hero-r">
<h1>PS-Follow in R</h1>
<p class="lead">The R package <code>psfollow</code>: who follows whom in a pair of time series, with what lag, and in which sense.</p>
<p class="sub">The R package has the same functions as the Python package, and it gives the same output. You set one value, the maximum lag <code>delta</code>.</p>
<div class="get">
<div class="pip long"><code id="pipcmd">remotes::install_github("DarkEyes/psfollow", subdir = "r-package")</code><button type="button" id="copy" aria-label="Copy the install command">Copy</button></div>
<a class="btn" href="index.html">Main page, with the demo</a>
<a class="btn" href="https://github.com/DarkEyes/psfollow/tree/main/r-package">R package on GitHub</a>
<a class="btn" href="https://www.alphaxiv.org/abs/2612.ps-follow-time-series-position-shape">Paper on alphaXiv</a>
</div>
</div>
<pre class="console" aria-label="An R session with psfollow"><span class="in">&gt; library(psfollow)</span>
<span class="in">&gt; U &lt;- baboons$positions[which(baboons$ids == 1), , ]</span>   <span class="cm"># the baboon ID 1</span>
<span class="in">&gt; W &lt;- baboons$positions[which(baboons$ids == 6), , ]</span>   <span class="cm"># the baboon ID 6</span>
<span class="in">&gt; analyze(U, W, delta = 45, distance_test = TRUE)</span>
PS-Follow result for a pair of time series with 600 time steps
  outcome   : W_follows_U
  relation  : position (shape does not identify the delay)
  delay     : median 31 time steps, 78% of the time steps have a delay
  p-values  : position 0.05 | shape 0.05 | level 0.05</pre>
</header>

<section id="install">
<h2>Install</h2>
<div class="col">
<p>The R package is in the folder <a href="https://github.com/DarkEyes/psfollow/tree/main/r-package"><code>r-package</code></a> of the repository. Install it from GitHub with the following commands.</p>
<pre>install.packages("remotes")
remotes::install_github("DarkEyes/psfollow", subdir = "r-package")</pre>
<ul>
<li><strong>Compiler.</strong> A part of the package is written in C, so the installation from GitHub needs a C compiler: the Xcode command line tools on macOS, Rtools on Windows, and <code>r-base-dev</code> or the like on Linux.</li>
<li><strong>Dependencies.</strong> The package needs no other R package.</li>
<li><strong>CRAN.</strong> The package is not on CRAN yet.</li>
<li><strong>Words.</strong> This site says "lag", as the paper does. The package calls the lag <code>delay</code>.</li>
</ul>
</div>
</section>

<section id="baboons">
<h2>Example: a pair of baboons</h2>
<div class="col">
<p>The package comes with the dataset <code>baboons</code>: one event of group movement of 16 wild baboons, with one position per second for 600 seconds (Strandburg-Peshkin et al., 2015). In the seconds 200 to 300, the group follows the baboon ID 1 (Amornbunchornvej et al., 2018).</p>
<p>We take the baboons ID 1 and ID 6. Each series is a matrix with one row per second and one column per dimension.</p>
<pre>library(psfollow)

U &lt;- baboons$positions[which(baboons$ids == 1), , ]   <span class="cm"># the baboon ID 1</span>
W &lt;- baboons$positions[which(baboons$ids == 6), , ]   <span class="cm"># the baboon ID 6</span>
dim(U)
<span class="out">[1] 600   2</span></pre>
<p>We run PS-Follow with a maximum lag of 45 time steps, which are seconds here. The test of PS-Follow uses random numbers, so we set a seed.</p>
<pre>set.seed(1)
res &lt;- analyze(U, W, delta = 45, distance_test = TRUE)

res$outcome
<span class="out">[1] "W_follows_U"</span>

res$relation
<span class="out">[1] "position"</span></pre>
<p>W (ID 6) follows U (ID 1) in position. PS-Follow also reports the result for every time step. Below, we read the seconds 200 to 300.</p>
<pre>steps &lt;- 200:300
mean(res$windows$direction[steps] &gt; 0)     <span class="cm"># the share of time steps where W follows U</span>
<span class="out">[1] 1</span>

median(res$delay[steps], na.rm = TRUE)     <span class="cm"># the lag in time steps</span>
<span class="out">[1] 31</span></pre>
</div>
<figure>
<img src="figures/r_baboons.png" alt="Top: the first dimension of the positions of the baboons ID 1 and ID 6 from second 150 to second 400. The baboon ID 6 reaches each position after the baboon ID 1. Bottom: the lag that analyze reports for each second. It is 31 seconds until about second 385 and then rises to 42 seconds, below the maximum lag of 45." width="1500" height="980">
<figcaption>Top: the first dimension of the two positions. Bottom: the lag in <code>res$delay</code> for each second. The baboon ID 6 follows the baboon ID 1 with a lag of 31 seconds. The figure is drawn in R by <a href="https://github.com/DarkEyes/psfollow/blob/main/docs/page_source/make_r_figures.R">make_r_figures.R</a>.</figcaption>
</figure>
</section>

<section id="mirror">
<h2>Example: a mirrored follower</h2>
<div class="col">
<p>Here, W does the opposite of U after 10 time steps, with another scale and another level.</p>
<pre>set.seed(1)
n &lt;- 2000
d &lt;- 10
X &lt;- as.numeric(stats::filter(rnorm(n + d + 14), rep(1 / 15, 15)))
X &lt;- X[!is.na(X)]                              <span class="cm"># a smooth random series</span>
U &lt;- X[(d + 1):(d + n)]                        <span class="cm"># the leader</span>
W &lt;- -2 * X[1:n] + 5 + 0.05 * rnorm(n)         <span class="cm"># W(t) = -2 U(t - 10) + 5 + noise</span>

res &lt;- analyze(U, W, delta = 20, distance_test = TRUE)
res
<span class="out">PS-Follow result for a pair of time series with 2000 time steps
  outcome   : W_follows_U
  relation  : shape (mirrored)
  delay     : median 10 time steps, 97% of the time steps have a delay
  p-values  : position 0.95 | shape 0.05 | level 0.05</span>

res$shape$scale
<span class="out">[1] -1.98714</span>

res$shape$level
<span class="out">[1] 5.001159</span></pre>
<p>The values of W are far from the values of U, so W does not follow U in position. W follows U in shape. PS-Follow finds the mirror, the lag of 10 time steps, the scale near -2, and the level near 5.</p>
</div>
</section>

<section id="test">
<h2>The test and its level</h2>
<div class="col">
<p>Each search returns a p-value. The p-value answers one question: does the pair match better than a pair with a broken time alignment? PS-Follow shifts W in time, with wrap-around, and runs the same search on <code>K</code> shifted copies. The p-value is (1 + the number of shifted copies that match at least as well as the pair) / (K + 1).</p>
<ul>
<li><strong>The level.</strong> A search is used if its p-value is at most the level <code>alpha</code>. The default is <code>alpha = 0.05</code>, with <code>K = 19</code> shifted copies.</li>
<li><strong>A stricter level.</strong> If you give <code>alpha</code>, then <code>K</code> follows from it. For example, <code>alpha = 0.01</code> runs 99 shifted copies.</li>
<li><strong>A finer p-value.</strong> Give <code>K</code> in place of <code>alpha</code>. For example, <code>K = 999</code> gives a p-value in steps of 0.001 at the level 0.05.</li>
<li><strong>Not both.</strong> <code>alpha</code> and <code>K</code> cannot be given together.</li>
</ul>
<p>We continue the mirrored example.</p>
<pre>strict &lt;- analyze(U, W, delta = 20, distance_test = TRUE, alpha = 0.01)
strict$shape$p_value
<span class="out">[1] 0.01</span>

strict$position$p_value
<span class="out">[1] 0.97</span>

strict$outcome
<span class="out">[1] "W_follows_U"</span></pre>
<p>The shape search also passes at the level 0.01, and the position search does not pass. Our checks of the p-value on unrelated pairs were made at the level 0.05 only.</p>
</div>
</section>

<section id="gate">
<h2>Many pairs of one dataset</h2>
<div class="col">
<p>If many pairs come from one dataset, then we run the test on a sample of pairs only and decide once for the whole dataset. We call this decision the gate. Below, the gate uses 6 random pairs of baboons, and a larger sample gives a steadier gate. Then, we ask which baboons follow ID 1.</p>
<pre>S &lt;- baboons$positions
set.seed(2)
sampled &lt;- lapply(1:6, function(i) sample(dim(S)[1], 2))      <span class="cm"># 6 random pairs, with no label</span>
pairs &lt;- lapply(sampled, function(ij) list(S[ij[1], , ], S[ij[2], , ]))
gate &lt;- population_gate(pairs, delta = 45)

gate$position$on
<span class="out">[1] TRUE</span>

gate$shape$on
<span class="out">[1] TRUE</span>

leader &lt;- which(baboons$ids == 1)
follows &lt;- sapply(setdiff(seq_along(baboons$ids), leader), function(j) {
  res &lt;- analyze(S[leader, , ], S[j, , ], delta = 45, gate = gate)
  mean(res$windows$direction[200:300] &gt; 0) &gt;= 0.5
})
sum(follows)
<span class="out">[1] 15</span></pre>
<p>All 15 other baboons follow ID 1 in the seconds 200 to 300. With a gate, <code>analyze()</code> runs no test for the pair, so it is faster.</p>
</div>
</section>

<section id="arguments">
<h2>Arguments of <code>analyze()</code></h2>
<div class="col">
<p>Only <code>delta</code> has no default. The help page <code>?analyze</code> explains each argument in full, with the allowed values and the effect of a larger or a smaller value.</p>
</div>
<div class="tablewrap">
<table class="args">
<caption>The arguments of <code>analyze(U, W, delta, ...)</code>.</caption>
<thead><tr><th>Argument</th><th>Default</th><th>What it is</th></tr></thead>
<tbody>
<tr><td><code>U</code>, <code>W</code></td><td>none</td><td>The two series: a numeric vector, or a matrix with one row per time step and one column per dimension</td></tr>
<tr><td><code>delta</code></td><td>none</td><td>The maximum lag in time steps: the longest plausible lag, divided by the time between two readings</td></tr>
<tr><td><code>alpha</code></td><td>0.05</td><td>The level of the test. A search is used if its p-value is at most <code>alpha</code></td></tr>
<tr><td><code>K</code></td><td>19</td><td>The number of shifted copies of W in the test. It follows from <code>alpha</code> if you give <code>alpha</code></td></tr>
<tr><td><code>distance_test</code></td><td><code>FALSE</code></td><td>If <code>TRUE</code>, then the position search must pass its test. We recommend <code>TRUE</code> for a single pair</td></tr>
<tr><td><code>gate</code></td><td>none</td><td>The result of <code>population_gate()</code> for a dataset with many pairs</td></tr>
<tr><td><code>resolution</code></td><td>1</td><td>The setting for speed: every <code>resolution</code> time steps are averaged into one</td></tr>
<tr><td><code>h</code></td><td><code>delta</code></td><td>The block length in time steps, from 4 to a quarter of the length</td></tr>
<tr><td><code>lam</code></td><td>1</td><td>The penalty for each change of the lag by one time step</td></tr>
<tr><td><code>sigma</code></td><td>0.5</td><td>The threshold of the vote of a window</td></tr>
<tr><td><code>win</code>, <code>shift</code></td><td><code>10 * delta</code>, <code>delta</code></td><td>The length of a window, and the step from one window to the next</td></tr>
<tr><td><code>params</code></td><td>none</td><td>Different <code>h</code> and <code>lam</code> for the two searches, in the form of <code>default_params()</code></td></tr>
<tr><td><code>signs</code></td><td>inferred</td><td>One value per dimension, 1 or -1. The value -1 marks a mirrored dimension</td></tr>
</tbody>
</table>
</div>
<div class="col">
<h3>How to choose <code>delta</code></h3>
<p><code>delta</code> = the longest plausible lag, divided by the time between two readings. Example. Two gauges lie on one river. Each gauge gives one reading every 15 minutes. A flood wave needs about 6 to 18 hours from the upper gauge to the lower gauge. Hence, the longest plausible lag is 24 hours. 24 hours has 1,440 minutes, or 96 time steps in this setting (one time step is 15 minutes). Hence, <code>delta = 96</code>.</p>
<p>If <code>delta</code> is too large for the series, then <code>analyze()</code> stops with an error that names the largest allowed value.</p>
<pre>analyze(U[1:600], W[1:600], delta = 240)
<span class="out">Error: delta = 240 is too large for a series of 600 time steps: fewer than half of
the time steps of a window would get a delay, so no window could vote. With these
settings, delta can be at most 100. See the argument delta in the help page of analyze()</span></pre>
</div>
</section>

<section id="python">
<h2>R and Python</h2>
<div class="col">
<p>Both packages use the same C code for the score tables and for the search. For the same pair and the same shifts of the test, both packages give the same output. The tests of the R package check this on 20 cases: every lag per time step, every report, and every p-value is equal.</p>
<p>The R package differs from the Python package in four points.</p>
<ul>
<li><strong>Random numbers.</strong> The Python function takes a random number generator <code>rng</code>. The R function uses the random numbers of R, so call <code>set.seed()</code> before <code>analyze()</code>.</li>
<li><strong>Data.</strong> Python has the function <code>load_baboons()</code>. R has the dataset <code>baboons</code>.</li>
<li><strong>Printing.</strong> In R, the result prints a short summary. The full result is a list, as the dictionary in Python.</li>
<li><strong>Missing lag.</strong> A time step with no lag holds <code>NA</code> in R and <code>nan</code> in Python.</li>
</ul>
<p>The <a href="index.html">main page</a> has the demo, the method, and the results of the paper. They hold for both packages.</p>
</div>
</section>

<section id="manual">
<h2>Manual</h2>
<div class="col">
<ul>
<li><strong><code>?analyze</code></strong> explains every argument and every element of the result.</li>
<li><strong><code>?population_gate</code></strong> is for many pairs of one dataset.</li>
<li><strong><code>?baboons</code></strong> describes the dataset and gives the source to cite.</li>
<li><strong><code>?default_params</code> and <code>?coarsen</code></strong> describe the two helper functions.</li>
<li><strong>The vignette.</strong> It has the examples with plots. An installation from GitHub leaves the vignette out by default. To get it, install with <code>build_vignettes = TRUE</code>, which needs the packages <code>knitr</code> and <code>rmarkdown</code>. Then, call <code>vignette("psfollow")</code>.</li>
<li><strong>The source.</strong> The folder <a href="https://github.com/DarkEyes/psfollow/tree/main/r-package"><code>r-package</code></a> has the code, the tests, and its own <a href="https://github.com/DarkEyes/psfollow/blob/main/r-package/README.md">README</a>.</li>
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
<p>If you use the baboon data, then please cite Strandburg-Peshkin, A., Farine, D. R., Couzin, I. D., and Crofoot, M. C. (2015). Shared decision-making drives collective movement in wild baboons. Science 348(6241), 1358-1361.</p>
<p>The code has the MIT license. Back to the <a href="index.html">main page</a>.</p>
</footer>
</main>
<script>
document.getElementById("copy").addEventListener("click", function () {
  var b = this, t = document.getElementById("pipcmd").textContent;
  function done(ok) { b.textContent = ok ? "Copied" : "Press Ctrl+C"; setTimeout(function () { b.textContent = "Copy"; }, 1600); }
  if (navigator.clipboard && navigator.clipboard.writeText) { navigator.clipboard.writeText(t).then(function () { done(true); }, function () { done(false); }); }
  else { done(false); }
});
</script>
</body>
</html>
"""

html = HTML.replace("__CSS__", CSS + EXTRA_CSS)
out = os.path.join(DOCS, "r.html")
open(out, "w").write(html)
print("written", out, len(html), "bytes")
