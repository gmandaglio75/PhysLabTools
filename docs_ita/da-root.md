# Per chi viene da ROOT

[Indice](README.md)

## Corrispondenze

| ROOT | PhysLabTools |
|---|---|
| `TH1D h("h", "", 50, 0, 10)` | `h = Histogram1D(bins=50, range=(0, 10))` |
| `h.Fill(x)`, `h.Fill(x, w)` | `h.fill(x)`, `h.fill(x, weights=w)`, anche con array |
| `h.Draw("E")`, `h.Draw("same")` | uguale |
| `h.Fit("gaus")` | `h.Fit(gaus, method="chi2")` |
| `h.Fit("gaus", "L")` | `h.Fit(gaus)` |
| `h.Fit(f, "", "", 4, 6)` | `h.Fit(f, 4, 6)` |
| `h.Integral(bin1, bin2)` | `h.Integral(x1, x2)` |
| `h.Integral("width")` | `h.Integral(width=True)` |
| `h.GetBinContent(i)`, `h.GetBinError(i)` | `h.counts[i - 1]`, `h.errors[i - 1]` |
| `h.GetMean()`, `h.GetStdDev()` | `h.mean`, `h.std` |
| `h.Scale(k)`, `h.Rebin(n)` | `h.scale(k, inplace=True)`, `h.rebin(n, inplace=True)` |
| `h.Interpolate(x)`, `h.GetCumulative()`, `h.GetRandom()` | uguale |
| `h.FillRandom("f", n)`, `h.FillRandom(h2, n)` | `h.FillRandom(f, n)`, `h.FillRandom(h2, n)` |
| `TF1 f("f", "gaus", 0, 10)` | `f = gaus(0, 10)` |
| `TF1` con una formula | `Function1D(funzione_python, 0, 10)` |
| `f.Eval(x)`, `f.Integral(a, b)`, `f.IntegralError(a, b)` | uguale |
| `f.SetParameters`, `FixParameter`, `SetParLimits`, `ReleaseParameter` | uguale, anche per nome |
| `"gaus(0)+pol1(3)"` | `gaus + pol1` |
| `TH2D`, `ProjectionX()` | `Histogram2D`, `project_x()` |
| `TEfficiency` | `Efficiency` |
| `TEfficiency::Fit` | `eff.Fit(sigmoid)`, con valori iniziali automatici |
| `TGraph`, `TGraphErrors`, `TGraphAsymmErrors` | `Graph1D`, con `yerr_low=`, `yerr_high=` per gli errori asimmetrici, da un file `Graph1D.from_file`; solo per disegnare, `Graph` e `GraphErrors` di `physcanvas` |
| `g.Fit("pol1")`, `g.Eval(x)`, `g.Draw("AP")` | `g.Fit(pol1)`, gli altri identici |
| `TCanvas c("c", "titolo")`, `c.cd()`, `c.Divide(2, 1)`, `c.cd(2)` | `c = Canvas("titolo")`, gli altri identici |
| `c.SetLogy()`, `c.SaveAs("a.pdf")`, `c.Clear()`, `c.Draw()` | `c.logy()`, `c.save("a.pdf")`, `c.clear()`, `c.show()` |
| `gPad` | `active_canvas()` |
| `c.Update(); gSystem->ProcessEvents();` | `c.update()`: vedi [Grafici](grafici.md#grafici-che-si-aggiornano) |
| `gROOT->SetStyle("...")`, `~/.rootlogon.C` | `set_style("root")`: vedi [Grafici](grafici.md) |
| `THStack`, `TLegend` | `HistStack`, `Legend` |
| `TLorentzVector` | `LorentzVector`, o array `(E, px, py, pz)` |
| `TGenPhaseSpace` | `GenPhaseSpace` |
| `TFeldmanCousins` | `feldman_cousins` |
| `TLimit::ComputeLimit(s, b, d)` | `cls_test(d, b, s)`; `cls_limit(d, b, s)` trova direttamente il limite |
| `TSpectrum::Background`, `TSpectrum::Search` | `h.background()`, `h.find_peaks(sigma)`, con una soglia statistica: vedi [Picchi](picchi.md) |
| `TSpectrumFit` | `picchi.Fit()`, `PeakFit` |
| `TTree` | `Events` |

## Differenze importanti

1. **Metodo del fit.** ROOT usa il chi quadro senza i bin vuoti; `h.Fit` usa Poisson per gli istogrammi non pesati. Con pochi eventi i risultati sono diversi.
2. **Media sui bin.** La funzione è mediata su ogni bin, come con l'opzione `"I"` di ROOT.
3. **Limiti di `Integral`.** Sono valori di x, non numeri di bin.
4. **Numerazione dei bin.** Parte da 0, come in Python, e non da 1. Underflow e overflow sono a parte.
5. **Niente formule come testo.** Si passano funzioni Python.
6. **`breit_wigner`.** `Constant` è l'altezza del picco; in ROOT è l'area.
7. **Ordine dei quadrivettori.** L'energia è la prima componente; in `TLorentzVector` è l'ultima.
8. **Operazioni.** `scale`, `rebin` e `normalize` creano un nuovo istogramma, salvo `inplace=True`.
9. **`Integral` dei punti.** `Graph1D.Integral` è l'area tra la spezzata e l'asse x; `TGraph::Integral` è quella del poligono che si ottiene chiudendo la spezzata.
10. **Punti con errori su x.** `Graph1D.Fit` usa l'ODR, ROOT la varianza efficace: con funzioni non lineari i risultati possono differire leggermente. Il [settimo notebook](../notebooks_ita/07_riflessione_brewster.ipynb) li confronta.
11. **`GetRandom` dei punti.** `Graph1D` ce l'ha, `TGraph` no.
12. **Canvas attiva.** `Draw()` usa la canvas attiva come in ROOT, ma senza una canvas apre ogni volta una figura nuova. In Jupyter la canvas resta attiva solo fino alla fine della cella: nella successiva chiama `c.cd()`.

Non ci sono equivalenti di `TProfile`, `Chi2Test` e `KolmogorovTest`. Per unfolding, RooFit e TMVA conviene usare pacchetti dedicati.
