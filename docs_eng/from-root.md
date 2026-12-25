# Coming from ROOT

[Index](README.md)

## Equivalents

| ROOT | PhysLabTools |
|---|---|
| `TH1D h("h", "", 50, 0, 10)` | `h = Histogram1D(bins=50, range=(0, 10))` |
| `h.Fill(x)`, `h.Fill(x, w)` | `h.fill(x)`, `h.fill(x, weights=w)`, also with arrays |
| `h.Draw("E")`, `h.Draw("same")` | the same |
| `h.Fit("gaus")` | `h.Fit(gaus, method="chi2")` |
| `h.Fit("gaus", "L")` | `h.Fit(gaus)` |
| `h.Fit(f, "", "", 4, 6)` | `h.Fit(f, 4, 6)` |
| `h.Integral(bin1, bin2)` | `h.Integral(x1, x2)` |
| `h.Integral("width")` | `h.Integral(width=True)` |
| `h.GetBinContent(i)`, `h.GetBinError(i)` | `h.counts[i - 1]`, `h.errors[i - 1]` |
| `h.GetMean()`, `h.GetStdDev()` | `h.mean`, `h.std` |
| `h.Scale(k)`, `h.Rebin(n)` | `h.scale(k, inplace=True)`, `h.rebin(n, inplace=True)` |
| `h.Interpolate(x)`, `h.GetCumulative()`, `h.GetRandom()` | the same |
| `h.FillRandom("f", n)`, `h.FillRandom(h2, n)` | `h.FillRandom(f, n)`, `h.FillRandom(h2, n)` |
| `TF1 f("f", "gaus", 0, 10)` | `f = gaus(0, 10)` |
| `TF1` with a formula | `Function1D(python_function, 0, 10)` |
| `f.Eval(x)`, `f.Integral(a, b)`, `f.IntegralError(a, b)` | the same |
| `f.SetParameters`, `FixParameter`, `SetParLimits`, `ReleaseParameter` | the same, also by name |
| `"gaus(0)+pol1(3)"` | `gaus + pol1` |
| `TH2D`, `ProjectionX()` | `Histogram2D`, `project_x()` |
| `TEfficiency` | `Efficiency` |
| `TEfficiency::Fit` | `eff.Fit(sigmoid)`, with automatic starting values |
| `TGraph`, `TGraphErrors`, `TGraphAsymmErrors` | `Graph1D`, with `yerr_low=`, `yerr_high=` for asymmetric errors, from a file `Graph1D.from_file`; only for drawing, `Graph` and `GraphErrors` in `physcanvas` |
| `g.Fit("pol1")`, `g.Eval(x)`, `g.Draw("AP")` | `g.Fit(pol1)`, the others are the same |
| `TCanvas c("c", "title")`, `c.cd()`, `c.Divide(2, 1)`, `c.cd(2)` | `c = Canvas("title")`, the others are the same |
| `c.SetLogy()`, `c.SaveAs("a.pdf")`, `c.Clear()`, `c.Draw()` | `c.logy()`, `c.save("a.pdf")`, `c.clear()`, `c.show()` |
| `gPad` | `active_canvas()` |
| `c.Update(); gSystem->ProcessEvents();` | `c.update()`: see [Plots](plots.md#plots-that-update) |
| `gROOT->SetStyle("...")`, `~/.rootlogon.C` | `set_style("root")`: see [Plots](plots.md) |
| `THStack`, `TLegend` | `HistStack`, `Legend` |
| `TLorentzVector` | `LorentzVector`, or arrays `(E, px, py, pz)` |
| `TGenPhaseSpace` | `GenPhaseSpace` |
| `TFeldmanCousins` | `feldman_cousins` |
| `TLimit::ComputeLimit(s, b, d)` | `cls_test(d, b, s)`; `cls_limit(d, b, s)` finds the limit directly |
| `TSpectrum::Background`, `TSpectrum::Search` | `h.background()`, `h.find_peaks(sigma)`, with a statistical threshold: see [Peaks](peaks.md) |
| `TSpectrumFit` | `peaks.Fit()`, `PeakFit` |
| `TTree` | `Events` |

## Important differences

1. **Fit method.** ROOT uses the chi-square without the empty bins; `h.Fit` uses Poisson for unweighted histograms. With few events the results are different.
2. **Average over bins.** The function is averaged over each bin, as with ROOT's `"I"` option.
3. **Limits of `Integral`.** They are values of x, not bin numbers.
4. **Bin numbering.** It starts from 0, as in Python, not from 1. Underflow and overflow are separate.
5. **No formulas as text.** Python functions are used.
6. **`breit_wigner`.** `Constant` is the height of the peak; in ROOT it is the area.
7. **Order of four-vectors.** The energy is the first component; in `TLorentzVector` it is the last.
8. **Operations.** `scale`, `rebin` and `normalize` create a new histogram, unless `inplace=True`.
9. **`Integral` of points.** `Graph1D.Integral` is the area between the line and the x axis; `TGraph::Integral` is that of the polygon obtained by closing the line.
10. **Points with errors on x.** `Graph1D.Fit` uses ODR, ROOT the effective variance: with nonlinear functions the results can differ slightly. The [seventh notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/07_brewster_reflection.ipynb) compares them.
11. **`GetRandom` of points.** `Graph1D` has it, `TGraph` does not.
12. **Active canvas.** `Draw()` uses the active canvas as in ROOT, but without a canvas it opens a new figure each time. In Jupyter the canvas stays active only until the end of the cell: in the next one call `c.cd()`.

There are no equivalents of `TProfile`, `Chi2Test` and `KolmogorovTest`. For unfolding, RooFit and TMVA, dedicated packages are a better choice.
