%% Paper figures from PR1_paper_figures.mat and PR5_paper_figures.mat
% Put this script in the same folder as the two .mat files and run it.
% Output (folder "figures"): each figure as vector PDF and as 600 dpi PNG.
%   Fig3_training_examples      training models (PR1)
%   Fig4_test_models            synthetic test models, all methods (PR1)
%   Fig5_fieldlike_models       field-like test models, all methods (PR1)
%   Fig6_calibration            reliability of the source occupancy probability (PR1 and PR5)
%   Fig7_field_PR1, Fig8_field_PR5   field results (data, five methods, occupancy probability)
% Width 18 cm (full page width, Elsevier double column 19 cm), text 11 pt (Elsevier minimum: 7 pt). Requires MATLAB R2021a or newer.

clear; close all;
F1 = 'PR1_paper_figures.mat';  F5 = 'PR5_paper_figures.mat';
outdir = 'figures';  if ~exist(outdir, 'dir'), mkdir(outdir); end

set(groot, 'defaultAxesFontName', 'Arial', 'defaultTextFontName', 'Arial', ...
    'defaultAxesFontSize', 11, 'defaultTextFontSize', 11, 'defaultAxesLineWidth', 0.8, ...
    'defaultAxesTickDir', 'out', 'defaultAxesBox', 'on', 'defaultLegendFontSize', 10, ...
    'defaultAxesTitleFontWeight', 'normal', 'defaultAxesTitleFontSizeMultiplier', 1.0, ...
    'defaultAxesToolbarVisible', 'off');

W    = 18.0;          % figure width (cm), full page width
ZMAX = 2.5;           % depth shown (km)
M    = methods_info();
CHI  = chi_cmap(256);

P1 = load(F1);  P5 = [];
if exist(F5, 'file'), P5 = load(F5); end

%% Fig. 3  Training models
T = P1.training_examples;
% Two rows of four models: top row regular sources, bottom row irregular sources.
% Each model: anomaly above (larger panel), section below. From each family the four models with the
% strongest sources are shown (export_for_figures.py saves 16 of each).
fam = {T.parametric, T.fieldlike}; sel = cell(1, 2);
for r = 1:2
    nm = size(fam{r}.models, 1);
    mx = arrayfun(@(k) sum(fam{r}.models(k, :)), 1:nm);          % total susceptibility (chi x area) of each model: no faint models
    [~, o] = sort(mx, 'descend'); sel{r} = sort(o(1:min(4, nm)));
end
nc3 = max(numel(sel{1}), numel(sel{2}));
fig = newfig(W, 14.5);
cmx = 0; for r = 1:2, cmx = max(cmx, max(arrayfun(@(k) max(fam{r}.models(k, :)), sel{r}))); end   % one colour scale
tl = tiledlayout(fig, 10, nc3, 'TileSpacing', 'compact', 'Padding', 'compact');   % per family: 2 rows anomaly, 3 rows section
for r = 1:2
    for c = 1:numel(sel{r})
        k = sel{r}(c); d = fam{r}.d(k, :);
        ax = nexttile(tl, (r - 1) * 5 * nc3 + c, [2 1]);
        d = d / 1000;                                                   % in 10^3 nT: short tick labels
        plot(ax, P1.x_obs / 1000, d, 'k-', 'LineWidth', 1.3);
        xlim(ax, xr(P1)); grid(ax, 'on'); set(ax, 'XTickLabel', []);
        yl = [min(d) max(d)]; ylim(ax, yl + [-0.08 0.12] * diff(yl)); yticks(ax, nice_ticks(yl));
        if c == 1, ylabel(ax, {'Anomaly', '(10^3 nT)'}); end
        ax = nexttile(tl, (r - 1) * 5 * nc3 + 2 * nc3 + c, [3 1]);
        section(ax, P1, squeeze(fam{r}.models(k, :, :)), [0 cmx], CHI, ZMAX);
        if c == 1, ylabel(ax, 'Depth (km)'); else, set(ax, 'YTickLabel', []); end
        if r == 2, xlabel(ax, 'Distance (km)'); else, set(ax, 'XTickLabel', []); end
        text(ax, 0.04, 0.04, sprintf('(%s)', char('a' + (r - 1) * nc3 + c - 1)), 'Units', 'normalized', ...
            'VerticalAlignment', 'bottom', 'FontSize', 11, 'BackgroundColor', 'w', 'Margin', 1);   % panel letter in the empty lower-left corner
    end
end
cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = 'Susceptibility (SI)';   % one colour bar for all panels
cb.Ruler.TickLabelFormat = '%.1f';
save_fig(fig, outdir, 'Fig3_training_examples');

%% Training curves (PR1): needs the three history files from notebook 1 in this folder
HB = 'dl_PR1_bodynet_history.json'; HU = 'dl_PR1_unet_history.json'; HC = 'dl_PR1_condnet_history.json';
if exist(HB, 'file') && exist(HU, 'file') && exist(HC, 'file')
    hb = jsondecode(fileread(HB)); hu = jsondecode(fileread(HU)); hc = jsondecode(fileread(HC));
    fig = newfig(W, 6.8);
    tl = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
    % (a) BodyNet: validation models with the correct number of sources
    ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on');
    plot(ax, hb.it / 1000, 100 * movmean(hb.count_acc, 5), 'k-', 'LineWidth', 1.4);
    ylim(ax, [0 100]); xlabel(ax, 'Iteration (\times10^3)'); ylabel(ax, 'Correct source count (%)');
    ltitle(ax, '(a) BodyNet');
    % (b) baseline U-Net: model R^2, training batches and validation models
    ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on');
    plot(ax, hu.it / 1000, hu.train_r2, '-', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.4, 'DisplayName', 'Training');
    plot(ax, hu.it / 1000, hu.val_r2, 'k-', 'LineWidth', 1.4, 'DisplayName', 'Validation');
    ylim(ax, [0 1]); xlabel(ax, 'Iteration (\times10^3)'); ylabel(ax, 'Model R^2');
    legend(ax, 'Location', 'southeast', 'Box', 'off');
    ltitle(ax, '(b) Baseline U-Net');
    % (c) parametric-guided U-Net: model R^2 and Dice coefficient of the validation models
    ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on');
    plot(ax, hc.it / 1000, hc.train_r2, '-', 'Color', [0.6 0.6 0.6], 'LineWidth', 1.4, 'DisplayName', 'Training R^2');
    plot(ax, hc.it / 1000, hc.val_r2, 'k-', 'LineWidth', 1.4, 'DisplayName', 'Validation R^2');
    plot(ax, hc.it / 1000, hc.val_dice, '--', 'Color', [0.55 0.20 0.65], 'LineWidth', 1.4, 'DisplayName', 'Validation Dice');
    ylim(ax, [0 1]); xlabel(ax, 'Iteration (\times10^3)'); ylabel(ax, 'R^2, Dice');
    legend(ax, 'Location', 'southeast', 'Box', 'off');
    ltitle(ax, '(c) Parametric-guided U-Net');
    save_fig(fig, outdir, 'Fig_training_curves');
else
    disp('Training curves skipped: put the three dl_PR1_*_history.json files from notebook 1 in this folder.');
end

%% Fig. 4 and 5  Synthetic test models and field-like models (all methods)
gallery(P1, P1.test_models, M, CHI, ZMAX, W, outdir, 'Fig4_test_models');
gallery(P1, P1.fieldlike_models, M, CHI, ZMAX, W, outdir, 'Fig5_fieldlike_models');

%% Fig. 6  Calibration of the source occupancy probability
fig = newfig(9.5, 9.5);
ax = axes(fig); hold(ax, 'on'); grid(ax, 'on'); axis(ax, 'square');
plot(ax, [0 1], [0 1], 'k--', 'LineWidth', 0.6, 'DisplayName', 'Perfect calibration');
cols = [0.20 0.35 0.70; 0.85 0.40 0.10];  mk = {'o', 's'};
PP = {P1, P5};
for k = 1:2
    if isempty(PP{k}) || ~isfield(PP{k}, 'calibration'), continue; end
    R = PP{k}.calibration.reliability;
    plot(ax, R(:, 1), R(:, 2), ['-' mk{k}], 'Color', cols(k, :), 'MarkerFaceColor', cols(k, :), ...
        'MarkerSize', 6, 'LineWidth', 1.4, 'DisplayName', sprintf('%s (ECE %.3f)', PP{k}.profile, PP{k}.calibration.ece));
end
xlim(ax, [0 1]); ylim(ax, [0 1]);
xlabel(ax, 'Predicted occupancy probability'); ylabel(ax, 'Observed fraction inside sources');
legend(ax, 'Location', 'northwest', 'Box', 'off');
save_fig(fig, outdir, 'Fig6_calibration');

%% Fig. 7 and 8  Field results
field_figure(P1, M, CHI, ZMAX, W, outdir, 'Fig7_field_PR1', 'northeast');   % legend position in panel (a)
if ~isempty(P5), field_figure(P5, M, CHI, ZMAX, W, outdir, 'Fig8_field_PR5', 'northwest'); end
disp(['Figures written to ' fullfile(pwd, outdir)]);


%% ======================================================================
function M = methods_info()
% key in the .mat file, label in the figures, line colour
% order of the columns and legend entries: the parametric-guided U-Net last
M = struct('key',   {'smooth', 'sparse', 'baseline_unet', 'parametric', 'pg_unet'}, ...
           'label', {'Smooth inversion', 'Sparse inversion', 'Baseline U-Net', 'Parametric model', 'Parametric-guided U-Net'}, ...
           'short', {{'Smooth', 'inversion'}, {'Sparse', 'inversion'}, {'Baseline', 'U-Net'}, {'Parametric', 'model'}, {'Parametric-guided', 'U-Net'}}, ...
           'color', {[0.55 0.55 0.55], [0.20 0.60 0.30], [0.15 0.45 0.80], [0.90 0.50 0.05], [0.55 0.20 0.65]});
end

function gallery(P, G, M, CHI, ZMAX, W, outdir, name)
% Rows: true model, then the five methods. Columns: test models. IoU in the corner of each panel.
if ~iscell(G), G = num2cell(G); end
n = min(3, numel(G)); nr = 1 + numel(M);     % three models are enough
fig = newfig(W, 3.4 * nr + 1.8);
tl = tiledlayout(fig, nr, n, 'TileSpacing', 'compact', 'Padding', 'compact');
cmax = 0;
for i = 1:n, cmax = max(cmax, max(G{i}.true_model(:))); end
cmax = 1.05 * cmax;
rowname = [{{'True', 'model'}}, {M.short}];
for rr = 1:nr
    for i = 1:n
        g = G{i};
        ax = nexttile(tl);
        if rr == 1
            section(ax, P, g.true_model, [0 cmax], CHI, ZMAX); outlines(ax, P, g.true_masks);
            % fixed position (not title) so all column titles sit at the same height
            text(ax, 0, 1.02, sprintf('(%s)', char('a' + i - 1)), ...
                'Units', 'normalized', 'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', ...
                'FontSize', 11, 'Clipping', 'off');
        elseif isfield(g.methods, M(rr - 1).key)
            r = g.methods.(M(rr - 1).key);
            section(ax, P, r.section, [0 cmax], CHI, ZMAX); outlines(ax, P, g.true_masks);
            text(ax, 0.97, 0.06, sprintf('IoU %.2f', r.iou_median), 'Units', 'normalized', 'FontSize', 10, ...
                'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom', 'BackgroundColor', 'w', 'Margin', 0.5);
        else
            axis(ax, 'off');
        end
        if i == 1
            % row names are given in the caption; 'Depth (km)' once for the figure
        else
            set(ax, 'YTickLabel', []);
        end
        if rr < nr, set(ax, 'XTickLabel', []); else, xlabel(ax, 'Distance (km)'); end
    end
end
colormap(fig, CHI); cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = 'Susceptibility (SI)';
ylabel(tl, 'Depth (km)', 'FontSize', 11);
save_fig(fig, outdir, name);
end

function field_figure(P, M, CHI, ZMAX, W, outdir, name, loc)
F = P.field;
fig = newfig(W, 23.0);
tl = tiledlayout(fig, 4, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
% (a) data and predicted data
ax = nexttile(tl, [1 2]); hold(ax, 'on'); grid(ax, 'on');
plot(ax, P.x_obs / 1000, F.d_obs, 'k.', 'MarkerSize', 9, 'DisplayName', 'Observed');
for j = 1:numel(M)
    if ~isfield(F.methods, M(j).key), continue; end
    r = F.methods.(M(j).key);
    plot(ax, P.x_obs / 1000, r.d_pred, '-', 'Color', M(j).color, 'LineWidth', 1.4, ...
        'DisplayName', M(j).label);
end
xlim(ax, xr(P)); ylabel(ax, 'Total-field anomaly (nT)');
yl = ylim(ax); ylim(ax, [yl(1), yl(1) + 1.35 * diff(yl)]);                       % room above the data for the legend
legend(ax, 'Location', loc, 'NumColumns', 1, 'Box', 'off', 'FontSize', 9);
xlabel(ax, 'Distance (km)');                               % distance shown on the data panel too
pn = strrep(strrep(P.profile, 'PR1', 'Profile 1'), 'PR5', 'Profile 2');   % names used in the paper
ltitle(ax, sprintf('(a) %s: observed and predicted data', pn));
% common colour scale for all susceptibility panels
cmax = 0.1;
for j = 1:numel(M)
    if isfield(F.methods, M(j).key), cmax = max(cmax, max(F.methods.(M(j).key).section(:))); end
end
cmax = min(cmax, 2);
% (b)-(f) the five methods
order = {'smooth', 'sparse', 'baseline_unet', 'parametric', 'pg_unet'};
letters = 'bcdef';
for k = 1:numel(order)
    ax = nexttile(tl);
    j = find(strcmp({M.key}, order{k}));
    if isfield(F.methods, order{k})
        r = F.methods.(order{k});
        section(ax, P, r.section, [0 cmax], CHI, ZMAX);
        ttl = sprintf('(%s) %s', letters(k), M(j).label);
    else
        axis(ax, 'off'); ttl = '';
    end
    ltitle(ax, ttl);
    decorate(ax, mod(k, 2) == 1, k == 5);
    if k < 5, set(ax, 'XTickLabel', []); end
end
% (g) source occupancy probability of the parametric-guided U-Net
if isfield(F, 'pg_unet_uq')
    U = F.pg_unet_uq;
    ax = nexttile(tl);
    section(ax, P, U.p_inside, [0 1], prob_cmap(256), ZMAX); hold(ax, 'on');
    contour(ax, P.xc / 1000, abs(P.zc) / 1000, U.p_inside, [0.5 0.9], 'k-', 'LineWidth', 0.6);
    colormap(ax, prob_cmap(256));
    ltitle(ax, '(g) Source occupancy probability');
    decorate(ax, false, true);
    axp = ax;
end
ax = findobj(fig, 'Type', 'axes'); ax = ax(end - 1);   % a susceptibility panel for the common colour bar
cb = colorbar(ax); cb.Layout.Tile = 'south'; cb.Label.String = 'Susceptibility (SI)';
if exist('axp', 'var')                                  % small probability bar inside the empty lower-right corner of (g)
    drawnow; pa = axp.Position;
    cbp = colorbar(axp, 'Location', 'manual'); cbp.Ticks = [0 0.5 1]; cbp.FontSize = 9; cbp.AxisLocation = 'in';
    cbp.Position = [pa(1) + 0.94 * pa(3), pa(2) + 0.06 * pa(4), 0.012, 0.32 * pa(4)];
end
save_fig(fig, outdir, name);
end

function ltitle(ax, str)
% title at the left edge of the panel, inside the figure
title(ax, str); ax.TitleHorizontalAlignment = 'left';
end

function s = nsrc(n)
if n == 1, s = '1 source'; else, s = sprintf('%d sources', n); end
end

function t = nice_ticks(yl)
% three round tick values inside the range yl
st = 10 ^ floor(log10(max(diff(yl), eps) / 2)); m = [1 2 5 10];
k = find(diff(yl) ./ (m * st) <= 3, 1); if isempty(k), k = 4; end
st = m(k) * st; t = (ceil(yl(1) / st):floor(yl(2) / st)) * st;
end

function decorate(ax, leftcol, bottomrow)
if leftcol, ylabel(ax, 'Depth (km)'); else, set(ax, 'YTickLabel', []); end
if bottomrow, xlabel(ax, 'Distance (km)'); end
end

function section(ax, P, C, cl, cmap, zmax)
% Draws a mesh section with the true cell sizes (thicker cells at depth).
xe = cedges(P.xc) / 1000; ze = cedges(abs(P.zc)) / 1000;
C = double(C);
if abs(P.zc(1)) > abs(P.zc(end)), C = flipud(C); ze = cedges(sort(abs(P.zc))) / 1000; end
Cp = [C, C(:, end); C(end, :), C(end, end)];
h = pcolor(ax, xe, ze, Cp); set(h, 'EdgeColor', 'none');
set(ax, 'YDir', 'reverse', 'Layer', 'top'); clim_(ax, cl); colormap(ax, cmap);
xlim(ax, [xe(1) xe(end)]); ylim(ax, [0 zmax]);
end

function outlines(ax, P, masks)
% True source outlines (cyan) on top of a section.
hold(ax, 'on');
if ndims(masks) == 2, masks = reshape(masks, [1 size(masks)]); end
z = abs(P.zc) / 1000;
for k = 1:size(masks, 1)
    m = double(squeeze(masks(k, :, :)));
    if abs(P.zc(1)) > abs(P.zc(end)), m = flipud(m); z = sort(z); end
    contour(ax, P.xc / 1000, z, m, [0.5 0.5], 'Color', [0 0.75 0.85], 'LineWidth', 1.2);
end
end

function e = cedges(c)
c = double(c(:))'; m = (c(1:end-1) + c(2:end)) / 2;
e = [c(1) - (m(1) - c(1)), m, c(end) + (c(end) - m(end))];
end

function r = xr(P), r = [min(P.xc) max(P.xc)] / 1000; end

function clim_(ax, cl)
if exist('clim', 'file'), clim(ax, cl); else, caxis(ax, cl); end
end

function fig = newfig(w, h)
fig = figure('Units', 'centimeters', 'Position', [2 2 w h], 'Color', 'w', ...
    'PaperUnits', 'centimeters', 'PaperSize', [w h], 'PaperPosition', [0 0 w h]);
end

function save_fig(fig, outdir, name)
drawnow;
exportgraphics(fig, fullfile(outdir, [name '.pdf']), 'ContentType', 'vector');
exportgraphics(fig, fullfile(outdir, [name '.png']), 'Resolution', 600);
end

function c = chi_cmap(n)
% white - yellow - orange - red - dark red (prints well, readable in greyscale)
k = [1 1 1; 1.00 0.93 0.60; 0.99 0.70 0.30; 0.89 0.29 0.14; 0.60 0.00 0.15; 0.30 0.00 0.05];
c = interp1(linspace(0, 1, size(k, 1)), k, linspace(0, 1, n));
end

function c = prob_cmap(n)
k = [1 1 1; 0.78 0.86 0.94; 0.42 0.68 0.84; 0.13 0.44 0.71; 0.03 0.19 0.42];
c = interp1(linspace(0, 1, size(k, 1)), k, linspace(0, 1, n));
end
