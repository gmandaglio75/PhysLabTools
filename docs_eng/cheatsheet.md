# Cheat sheet

[Index](README.md)

Classes, methods and arguments of both packages, generated from the code.

## physanalysis

### Histograms

```text
Histogram1D(data=None, bins=10, range=None, *, weights=None, counts=None, edges=None, errors=None, sumw2=None, entries=None)
    .fill(values, weights=None)
    .integral(width=False, *, include_flow=False)
    .scale(factor, *, inplace=False)
    .normalize(inplace=False)
    .density(inplace=False)
    .rebin(factor, *, inplace=False)
    .copy()
    .poisson_interval(confidence_level=0.682689492)
    .ratio(other, error='poisson')
    .Fit(function, xmin=None, xmax=None, *, p0=None, method='auto')
    .Draw(option='', *, ax=None, color=None, label=None, fit=True)
    .Interpolate(x)
    .Integral(xmin=None, xmax=None, *, width=False)
    .GetCumulative(forward=True, *, normalize=False)
    .GetRandom(size=None, *, rng=None)
    .FillRandom(source, n, *, rng=None)
    .slice(xlo, xhi)
    .save(path, *, compressed=True)
    Histogram1D.load(path)
    .efficiency(total, *, confidence_level=0.682689492, method='wilson')
    .background(iterations=20, *, smoothing=None)
    .find_peaks(sigma, *, threshold=4.0, iterations=None, xmin=None, xmax=None)
    properties: centers, widths, n_bins, errors, entries, total_entries, sumw, sumw2_total,
        underflow, overflow, underflow_sumw2, overflow_sumw2, underflow_entries,
        overflow_entries, underflow_error, overflow_error, mean, std
    attributes: counts, sumw2, edges

Histogram2D(x=None, y=None, bins=(10, 10), range=None, *, weights=None, counts=None, xedges=None, yedges=None, errors=None, sumw2=None, entries=None)
    .fill(x, y, weights=None)
    .integral(area=False)
    .scale(factor, *, inplace=False)
    .normalize(inplace=False)
    .density(inplace=False)
    .copy()
    .project_x()
    .project_y()
    .slice_x(xlo, xhi)
    .slice_y(ylo, yhi)
    .save(path, *, compressed=True)
    Histogram2D.load(path)
    .rebin(x_factor=1, y_factor=1)
    properties: errors, entries, sumw, sumw2_total, shape, xcenters, ycenters, xwidths, ywidths,
        bin_areas
    attributes: xedges, yedges, counts, sumw2

HistogramOperations(hist1, hist2)
    .sum()
    .difference()
    .ratio(error='poisson')
    attributes: hist1, hist2

Efficiency(passed, total, *, confidence_level=0.682689492, method='wilson')
    .Fit(function, xmin=None, xmax=None, *, p0=None)
    properties: centers, widths, n_bins, passed, total
    attributes: edges, confidence_level, method, lower, upper, errors_lo, errors_hi, values

EfficiencyFit(efficiency, function, *, xmin=None, xmax=None, p0=None)
    .run(**kwargs)
    .confidence_band(*args, **kwargs)
    .report()
    properties: errors, correlation, chi2, ndf, reduced_chi2, p_value, residuals, pulls
    attributes: model, x, y, yerr, xerr, p0, bounds, method, absolute_sigma, parameter_names,
        parameters, covariance, statistics, result, nll, function, efficiency, range,
        at_limit

poisson_interval(n, confidence_level=0.682689492)
binomial_interval(passed, total, confidence_level=0.682689492, method='wilson')
```

### Measured points

```text
Graph1D(x, y, *, yerr=None, xerr=None, yerr_low=None, yerr_high=None, xerr_low=None, xerr_high=None)
    .copy()
    Graph1D.from_file(path, columns=None, *, delimiter=None, decimal='.', skiprows=0, comments='#')
    .Fit(function, xmin=None, xmax=None, *, p0=None, method='auto')
    .Draw(option='P', *, ax=None, color=None, label=None, fit=True)
    .Eval(x)
    .Interpolate(x)
    .Integral(xmin=None, xmax=None)
    .GetRandom(size=None, *, rng=None)
    properties: n_points, yerr_low, yerr_high, xerr_low, xerr_high
    attributes: yerr, xerr

GraphFit(graph, function, *, xmin=None, xmax=None, p0=None, method='auto')
    .run(**kwargs)
    .confidence_band(*args, **kwargs)
    .report()
    properties: errors, correlation, chi2, ndf, reduced_chi2, p_value, residuals, pulls
    attributes: model, x, y, yerr, xerr, p0, bounds, method, absolute_sigma, parameter_names,
        parameters, covariance, statistics, result, nll, graph, function, range
```

### Functions and random numbers

```text
Function1D(model, xmin, xmax, parameters=None, *, parameter_names=None, name=None)
    .SetParameters(*values)
    .SetParameter(parameter, value)
    .GetParameter(parameter)
    .GetParError(parameter)
    .FixParameter(parameter, value)
    .ReleaseParameter(parameter)
    .SetParLimits(parameter, lower, upper)
    .Eval(x)
    .Integral(xmin=None, xmax=None)
    .IntegralError(xmin=None, xmax=None)
    .GetCumulative(normalize=False)
    .GetRandom(size=None, *, xmin=None, xmax=None, rng=None)
    .Draw(option='', *, ax=None, color=None, label=None, n_points=500)
    .copy()
    .component(index)
    properties: n_parameters, errors, fixed, bounds
    attributes: model, parameter_names, name, covariance, parameters

FunctionType(name, model, parameter_names, *, guess=None, limits=None, doc=None)
    attributes: parameter_names

gaus(xmin, xmax, parameters=None)
expo(xmin, xmax, parameters=None)
pol(degree)
pol0(xmin, xmax, parameters=None)
pol1(xmin, xmax, parameters=None)
pol2(xmin, xmax, parameters=None)
pol3(xmin, xmax, parameters=None)
expo_pol(degree)
breit_wigner(xmin, xmax, parameters=None)
relativistic_breit_wigner(xmin, xmax, parameters=None)
crystal_ball(xmin, xmax, parameters=None)
sigmoid(xmin, xmax, parameters=None)

GetRandom(pdf, xmin, xmax, n_grid=10001, rng=None)
    .sample(size=1)
    .cdf(x)
    .inverse_cdf(u)
    attributes: pdf, xmin, xmax, n_grid, rng, x, y, normalization

GetRandom2D(pdf, xmin, xmax, ymin, ymax, *, nx=501, ny=501, rng=None)
    .sample(size=1)
    attributes: nx, ny, rng, normalization
```

### Fits

```text
HistogramFit(histogram, function, *, xmin=None, xmax=None, p0=None, method='auto')
    .run(**kwargs)
    .confidence_band(*args, **kwargs)
    .report()
    properties: errors, correlation, chi2, ndf, reduced_chi2, p_value, residuals, pulls
    attributes: model, x, y, yerr, xerr, p0, bounds, method, absolute_sigma, parameter_names,
        parameters, covariance, statistics, result, nll, function, n_excluded, histogram,
        range

Fit(model, x, y, *, yerr=None, xerr=None, p0=None, bounds=(-inf, inf), method='curve_fit', absolute_sigma=True, parameter_names=None, fixed=())
    .run(**kwargs)
    .confidence_band(*args, **kwargs)
    .report()
    properties: errors, correlation, chi2, ndf, reduced_chi2, p_value, residuals, pulls
    attributes: model, x, y, yerr, xerr, p0, bounds, method, absolute_sigma, parameter_names,
        parameters, covariance, statistics, result, nll

UnbinnedFit(pdf, data, p0, *, bounds=None, extended=False, xmin=None, xmax=None, n_norm=1000, parameter_names=None, method=None)
    .run(**minimize_kwargs)
    .report(precision=6)
    properties: correlation
    attributes: pdf, data, p0, bounds, extended, xmin, xmax, n_norm, parameter_names, method,
        parameters, covariance, errors, nll, result

FitStatistics(x, observed, model, parameters, *, n_parameters=None, data_errors=None, data_covariance=None, parameter_covariance=None, jacobian=None, relative_step=None, absolute_step=0.0)
    .numerical_jacobian(*, relative_step=None, absolute_step=0.0)
    .prediction_at(x, *, jacobian=None, relative_step=None, absolute_step=0.0)
    .confidence_band(x=None, *, level=0.682689492, jacobian=None, relative_step=None, absolute_step=0.0)
    .chi2_contributions(mode='fit', *, decorrelated=None)
    .covariance(mode='fit')
    .chi2(mode='fit')
    .reduced_chi2(mode='fit')
    .p_value(mode='fit')
    .pulls(mode='fit', *, decorrelated=False)
    .summary(mode='fit')
    .report(mode='fit', parameter_names=None, precision=6)
    properties: n_points, ndf, residuals, data_errors, prediction_errors, combined_covariance,
        combined_errors, parameter_errors, parameter_correlation
    attributes: x, observed, model, parameters, expected, n_parameters, parameter_covariance,
        jacobian, prediction_covariance, data_covariance

CompositeModel(left, right, *, operator='+')
    .evaluate(x, *parameters)
    properties: n_params, parameter_names

ScaledModel(model, *, name='component', n_params=None)
    .evaluate(x, *parameters)
    properties: n_params, parameter_names
```

### Peaks

```text
PeakSearch(histogram, sigma, *, threshold=4.0, iterations=None, xmin=None, xmax=None)
    .Fit(background='pol1', *, widths=None, xmin=None, xmax=None, method='auto', shape='gaus', start=None, fixed=None)
    .report()
    properties: n_peaks
    attributes: histogram, sigma, threshold, background, positions, heights, significances

PeakFit(histogram, positions, sigma, *, background='pol1', widths=None, heights=None, xmin=None, xmax=None, method='auto', shape='gaus', start=None, fixed=None)
    .run(**kwargs)
    .confidence_band(*args, **kwargs)
    .report()
    .peak(index)
    .background_function()
    properties: errors, correlation, chi2, ndf, reduced_chi2, p_value, residuals, pulls, areas,
        area_errors, positions, position_errors, sigmas, sigma_errors, gammas, gamma_errors
    attributes: model, x, y, yerr, xerr, p0, bounds, method, absolute_sigma, parameter_names,
        parameters, covariance, statistics, result, nll, function, n_excluded, histogram,
        range

snip(counts, iterations=20, *, smoothing=0.0)
```

### Statistics

```text
SidebandFit(histogram, center, *, inner=3, outer=15, resolution=None, degree=(1, 2, 3, 4, 5), selection='likelihood-ratio', method='auto', min_bins=9, shape=None, xmin=None, xmax=None, one_sided=False)
    .confidence_band(*, level=0.682689492)
    .Draw(option='', *, ax=None, color=None, label=None)
    .report()
    properties: error, relative_error, reduced_chi2, significance
    attributes: one_sided, range, window, candidates, p_value, parameters, model_error, covariance,
        data, background, n_observed

sideband_scan(histogram, resolution=None, centers=None, *, one_sided=True, **options)

SidebandScan(fits)
    .Draw(option='', *, ax=None, color=None, label=None)
    .report()
    .save(path)
    properties: background
    attributes: fits

sideband_limits(histogram, resolution=None, centers=None, *, signal=None, variations=None, confidence_level=0.9, calculation='auto', one_sided=False, **options)

SidebandLimits()
    .histogram(name='observed', *, per_bin=False)
    .global_p_value(n_toys=200, *, background=None, rng=None)
    .Draw(option='', *, ax=None, color=None, label=None)
    .report()
    .save(path)

GlobalPValue(p_value, error, center, width, n_toys)
    .report()
    attributes: p_value, error, center, width, n_toys

feldman_cousins(n_observed, mu_background, *, confidence_level=0.9, mu_max=None, n_mu=1000, monotonic=True)
cls_limit(data, background, signal, *, confidence_level=0.9, background_error=0.0, signal_error=0.0)
cls_test(data, background, signal, *, background_error=0.0, signal_error=0.0)

CLsLimit(observed, expected, band_1sigma, band_2sigma, confidence_level)
    .report()
    attributes: observed, expected, band_1sigma, band_2sigma, confidence_level

CLsResult(CLs, CLb, CLsb)
    attributes: CLs, CLb, CLsb

delta_nll_scan(nll_func, p0, parameter=0, *, bounds=None, n_points=50, scan_range=None, n_sigma=3.0, method='Nelder-Mead')
profile_likelihood_interval(nll_func, p0, parameter=0, *, confidence_level=0.682689492, bounds=None, scan_range=None, n_points=100, n_sigma=4.0, method='Nelder-Mead')
profile_interval_from_fit(fit, parameter=0, *, confidence_level=0.682689492, **kwargs)
likelihood_ratio_test(nll_full, nll_reduced, n_extra_params)

ToyStudy(fit_factory, data_generator, n_toys, *, true_values=None, parameter_names=None, rng=None, warn_on_failure=True)
    .run(*, verbose=False)
    .fitted_values(parameter=0)
    .fitted_errors(parameter=0)
    .bias(parameter=0)
    .bias_significance(parameter=0)
    .pulls(parameter=0)
    .pull_mean(parameter=0)
    .pull_std(parameter=0)
    .fitted_histogram(parameter=0, bins=50)
    .pull_histogram(parameter=0, bins=50, pull_range=(-5.0, 5.0))
    .chi2_histogram(bins=50)
    .p_value_histogram(bins=50)
    .coverage(confidence_level=0.682689492, parameter=0)
    .report(precision=4)
    properties: n_converged, n_failed, convergence_rate
    attributes: fit_factory, data_generator, n_toys, true_values, parameter_names, rng,
        warn_on_failure

ToyResult(converged, parameters=None, errors=None, chi2=None, ndf=None, p_value=None, nll=None)

SystematicBand(nominal, *, symmetrise=False)
    .add(name, up, down=None, *, relative=False)
    .remove(name)
    .envelope()
    .total_errors(*, include_stat=True)
    .relative_errors(**kwargs)
    .breakdown()
    .report(precision=4)
    properties: names

SystematicVariation(name, up, down)
    properties: delta_up, delta_down

MorphedTemplate(nominal, up, down, *, name='theta')
    .evaluate(theta)
    .as_histogram(theta)
    attributes: name
```

### Kinematics

```text
LorentzVector(E, px, py, pz)
    LorentzVector.from_array(p)
    .boost(b)
    properties: E, px, py, pz, p, pt, mass, theta, phi, eta, rapidity, beta, gamma
    attributes: array

four_vector(E, px, py, pz)
spatial(p)
momentum(p)
momentum2(p)
minkowski_dot(p, q)
mass(p, *, atol=1e-12)
mass2(p)
beta(p)
gamma(beta_vector)
boost(p, beta_vector)
boost_to_rest(p, reference)
invariant_mass(*vectors, atol=1e-12)
invariant_mass2(*vectors)
pt(p)
phi(p)
theta(p)
eta(p)
rapidity(p)
delta_phi(p, q)
delta_r(p, q)
transverse_mass(p, q)

GenPhaseSpace(parent=None, masses=None, rng=None)
    .set_decay(parent, masses)
    .generate_one()
    .generate(size=1)
    .generate_events(n_events)
    .generate_weighted(size=1, *, matrix_element=None)
    .generate_unweighted(size=1, *, return_trials=False, max_trials=None, matrix_element=None, matrix_element_max=None)
    .GenerateUnweighted(size=1, *, return_trials=False, max_trials=None, matrix_element=None, matrix_element_max=None)
    .save(filename, events, weights=None, *, tree_name='Events', compressed=False, format='ttree')
    GenPhaseSpace.load(filename, *, tree_name='Events')
    .generate_to_file(size, filename, *, batch_size=100000, tree_name='Events', unweighted=False, matrix_element=None, matrix_element_max=None, max_trials_per_batch=None, compression='zlib', compression_level=4, progress=False, overwrite=True, format='ttree')
    .get_decay(index)
    .get_nt()
    .get_weight_max()
    .check_conservation(momenta=None, atol=1e-10, rtol=1e-10)
    .SetDecay(parent, masses)
    .Generate()
    .GetDecay(index)
    .GetNt()
    .GetWtMax()
    attributes: rng, parent, masses, parent_mass, available_energy, weight_max_factor

Events(data=None, *, metadata=None)
    .add(name, values, *, copy=False)
    .remove(name)
    .select(names, *, copy=False)
    .filter(mask, *, copy=True)
    .copy(*, deep=True)
    .as_dict(*, copy=False)
    .save_npz(filename, *, compressed=True)
    Events.load_npz(filename)
    .save_root(filename, *, tree_name='events', format='ttree')
    Events.load_root(filename, *, tree_name='events')
    .keys()
    .values()
    .items()
    properties: n_events, branches
    attributes: metadata
```

### Files

```text
save_histogram(histogram, path, *, compressed=True)
load_histogram(path)
save_histogram2d(histogram, path, *, compressed=True)
load_histogram2d(path)
```

## physcanvas

### Canvas

```text
Canvas(name=None, *, width=800, height=600, style=None, ax=None, palette=None)
    .cd(pad=None)
    .Divide(columns, rows=1, *, share=None, labels=False)
    .clear()
    .drawing(*, replace=False)
    .graph(x, y, **kwargs)
    .graph_errors(x, y, *, xerr=None, yerr=None, **kwargs)
    .title(text)
    .x_title(text)
    .y_title(text)
    .x_range(lower, upper)
    .y_range(lower, upper)
    .logx(enabled=True)
    .logy(enabled=True)
    .grid(enabled=True, **kwargs)
    .minor_ticks(enabled=True)
    .annotate(text, *, x=0.05, y=0.97, ha='left', va='top', fontsize=None, bold=False, **kwargs)
    .legend(legend=None, **kwargs)
    .twin_y(y_title='', *, palette=None)
    .tight_layout()
    .save(filename, **kwargs)
    .show(**kwargs)
    .update(pause=0.01)
    .animate(frame, frames, *, interval=50, repeat=False)
    .close()
    attributes: name, axes

CanvasSplit(name='', *, ratio=0.3, width=800, height=700, style=None, hspace=0.0, top_title='')
    .x_title(text)
    .save(*args, **kwargs)
    .show()
    .tight_layout()
    .close()
    properties: axes
    attributes: figure, top, bottom

fit_figure(fit, *, lower='pull', components=True, x_title='', y_title='', labels=None, legend=True, logy=False, **canvas)
active_canvas()
set_interactive(on=True)
```

### Drawable objects

```text
# methods shared by all the objects below and the primitives
Drawable(*, label=None, style=None)
    .color(value)
    .line_color(value)
    .line_style(value)
    .line_width(value)
    .marker_color(value)
    .marker_style(value)
    .marker_size(value)
    .fill_color(value)
    .fill_alpha(value)
    .error_color(value)
    .error_width(value)
    .error_capsize(value)
    .alpha(value)
    .set_label(value)
    attributes: label, style

HistPlot(histogram, *, label=None, style=None)
    attributes: histogram

Hist2DPlot(histogram, *, label=None, style=None, cmap=None)
    .colormap(name)
    .colorbar_title(text)
    attributes: histogram, cmap, colorbar_label

HistStack(*, label=None, style=None)
    .add(histogram, *, label=None, color=None)
    properties: edges, total, total_errors

Graph(x, y, *, label=None, style=None)
    attributes: x, y

GraphErrors(x, y, *, xerr=None, yerr=None, label=None, style=None)
    attributes: x, y, xerr, yerr

Function(model, xmin, xmax, *, parameters=None, npoints=500, label=None, style=None)
    Function.from_fit(fit, xmin=None, xmax=None, *, npoints=500, label=None, style=None)
    .set_parameters(parameters)
    .set_parameter(index, value)
    .npoints(value)
    .x_range(xmin, xmax)
    .evaluate(x)
    .sample()
    properties: parameters, n_points
    attributes: model, xmin, xmax

Function2D(model, xmin, xmax, ymin, ymax, *, parameters=None, nx=300, ny=300, cmap=None, label=None, style=None)
    .colormap(name)
    .colorbar_title(text)
    .clim(vmin, vmax)
    .log_scale(enabled=True)
    .set_parameters(parameters)
    .resolution(nx, ny)
    .evaluate()
    attributes: model, xmin, xmax, ymin, ymax

ConfidenceBand(x, lower, upper, *, expected=None, label=None, style=None, draw_edges=False)
    ConfidenceBand.from_fit(fit, xmin=None, xmax=None, *, confidence_level=0.682689492, npoints=500, label=None, style=None, draw_edges=False, **confidence_kwargs)
    .edges(enabled=True)
    attributes: x, lower, upper, draw_edges, expected

EffPlot(efficiency, *, x=None, label=None, style=None)
    properties: values, errors_lo, errors_hi
    attributes: efficiency

SystematicBandPlot(band, *, include_stat=True, hatch='////', label='Syst. unc.', style=None)
    attributes: band, include_stat, hatch

ScanPlot(x, delta_nll, *, show_levels=True, label=None, style=None)
    attributes: x, delta_nll, show_levels

ParameterScan(x, delta_nll, *, best_val=None, lower_1s=None, upper_1s=None, lower_2s=None, upper_2s=None, parameter_name=None, show_levels=True, label=None, style=None)
    ParameterScan.from_fit(fit, parameter=0, *, n_points=80, n_sigma=3.5, scan_range=None, compute_intervals=True, parameter_name=None, label=None, style=None)
    ParameterScan.from_arrays(x, delta_nll, **kwargs)
    properties: interval_1sigma, interval_2sigma
    attributes: x, delta_nll_2, best_val, lower_1s, upper_1s, lower_2s, upper_2s, parameter_name,
        show_levels

PullPlot(names, pulls, *, errors=None, label=None, style=None)
    PullPlot.from_toy_study(study, *, label=None, style=None)
    PullPlot.from_fit(fit, *, true_values, label=None, style=None)
    attributes: names, pulls, errors

StatsBox(source=None, *, kind='auto', position='upper right', precision=4, parameter_names=None, label=None, style=None)
    StatsBox.from_dict(data, *, position='upper right', precision=4, label=None, style=None)
    .add_line(text)
    .clear()
```

### Primitives

```text
Line(x1, y1, x2, y2, *, label=None, style=None)
    attributes: x1, y1, x2, y2

HLine(y, *, xmin=0.0, xmax=1.0, label=None, style=None)
    attributes: y, xmin, xmax

VLine(x, *, ymin=0.0, ymax=1.0, label=None, style=None)
    attributes: x, ymin, ymax

Arrow(x1, y1, x2, y2, *, arrow_style='->', mutation_scale=12, label=None, style=None)
    attributes: x1, y1, x2, y2, arrow_style, mutation_scale

Box(x1, y1, x2, y2, *, label=None, style=None)
    attributes: x1, y1, x2, y2

Band(lower, upper, *, orientation='vertical', label=None, style=None)
    attributes: lower, upper, orientation

Text(x, y, text, *, coordinates='data', label=None, style=None)
    attributes: x, y, text, coordinates
```

### Style and legend

```text
Style(color=None, alpha=1.0, line_color=None, line_style='-', line_width=1.8, marker_color=None, marker=None, marker_size=6.0, fill_color=None, fill_alpha=None, error_color=None, error_line_width=1.0, capsize=2.0)
    .updated(**changes)

set_style(name='default', changes=None)
style_preset(name)
available_styles()

Palette(name='okabe_ito', *, shuffle=False)
    .next()
    .reset()
    Palette.available()
    Palette.colors(name)
    attributes: name

Legend()
    .position(value)
    .columns(value)
    .font_size(value)
    .frame(enabled=True)
    .title(value)
    .alpha(value)
    .add(obj, label=None, option=None)
    properties: entries
```

### Export and animations

```text
export_html(canvas_or_fig, path, *, title='physcanvas figure', interactive=True, dpi=150)
export_svg(canvas_or_fig, path, **kwargs)
export_multi(canvas_or_fig, stem, *, formats=None, dpi=300, **kwargs)

ScanAnimation(scans, *, title='', x_label='Parameter', y_label='−2 Δ ln L', fps=5, figsize=(7, 5), style=None)
    .to_gif(path, *, max_frames=None)
    attributes: scans, title, x_label, y_label, fps, figsize, style

HistWidget(histogram, *, max_rebin=16, style=None, width=700, height=500, title='', x_label='', y_label='Counts')
    .to_canvas(rebin=1, x_min=None, x_max=None, log_y=False, option='EHF')
    .show()
```
