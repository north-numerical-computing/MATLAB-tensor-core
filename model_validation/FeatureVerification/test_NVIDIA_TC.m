function [npass, nfail] = test_NVIDIA_TC(gpus, n_gpu_data, data_dir)
% TEST_NVIDIA_TC  Tests of the NVIDIA tensor core models (models/*TC.m).
%
%   [npass, nfail] = test_NVIDIA_TC
%   [npass, nfail] = test_NVIDIA_TC(gpus)
%   [npass, nfail] = test_NVIDIA_TC(gpus, n_gpu_data, data_dir)
%
% gpus        cell array of GPU names (default: all of them):
%             'V100','A100','A2','A30','Ada','L40S','H100','H200','B200',
%             'RTXPRO6000'
% n_gpu_data  number of dot products per data set used in Part 2
%             (default 0 = Part 2 skipped; Inf = all lines)
% data_dir    folder with the GPU validation data (default: the folder
%             this file is in, i.e. model_validation/)
%
% Part 1 runs targeted tests. The expected results follow from the
% numerical features measured on the GPUs and reported in
%   F. A. Khattak and M. Mikaitis, "Accurate Models of NVIDIA Tensor
%   Cores", ACM TACO, 2026 (arXiv:2512.07004), Table II and Section IV,
% and from IEEE 754 for special values. Several tests are the paper's own
% vectors. Part 2 (optional) compares the models with the results measured
% on the GPUs in model_validation/<GPU>/<format>/. Sets measured through
% mma.sync with fp8 inputs (B200, and H100/H200 with fp16 output) are
% skipped, because the models implement the wgmma/QMMA path.
%
% Features used (fp32 output unless stated):
%
%   GPU               input        N_FMA  alignment grid at E_max = 0
%   V100              fp16           4    2^-23 (n_eab = 0)
%   A100/A2/A30,      fp16, bf16     8    2^-24 (n_eab = 1)
%   Ada, L40S         tf32           4    2^-24
%   Ada, L40S         fp8 (both)    16    2^-13 (13 fractional bits)
%   H100/H200,        fp16, bf16    16    2^-25 (n_eab = 2)
%   B200, RTX PRO     tf32           8    2^-25
%   H100/H200         fp8 (wgmma)   32    2^-13
%
%   All: c is added together with the first block of products ("early");
%   terms are aligned to the largest exponent E_max and the bits below
%   the grid are truncated (no sticky bit); products are not normalised
%   (exponent e_a + e_b, significand in [1, 4)); the sum is normalised and
%   truncated (RZ) for fp32 output and rounded to nearest-even for fp16
%   output; subnormals are supported on input and output; NaN has
%   precedence over Inf; blocks of N_FMA products are accumulated
%   recursively, d_k = TC(a_k, b_k, d_{k-1}).
%
% Model-only checks (not reported in the paper; confirm on a GPU): c = 0 is
% ignored when E_max is chosen (bf16), and the models' minimum alignment
% exponent min_exp_limit (E_max clamped to >= -132 / -133 for fp32 output
% and -19 / -20 / -21 for fp16 output; tests 6c and the fp16-output tests).
%
% Not covered in Part 1: B200 fp8 (the paper measured it only through
% mma.sync, which converts to fp16 and uses interleaving and late c with
% RNE; the model implements a different path), and fp64.
%
% Inputs are exactly representable in their formats, so CPFloat is not
% needed. Notation: U = ulp of 1 in the output accumulator
% (2^-23 for fp16/bf16/tf32 inputs, 2^-13 for fp8 inputs), G = alignment
% grid at E_max = 0.

all_gpus = {'V100', 'A100', 'Ada', 'H100', ...
            'B200'};
if nargin < 1 || isempty(gpus), gpus = all_gpus; end
if ischar(gpus), gpus = {gpus}; end
if nargin < 2 || isempty(n_gpu_data), n_gpu_data = 0; end
if nargin < 3 || isempty(data_dir)
    data_dir = fileparts(mfilename('fullpath'));
end

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'models'), '-end');        % keep any user path first
addpath(fullfile(here, '..', 'models', 'tools'), '-end');

T = struct('pass', 0, 'fail', 0);

%% ===================================================================
%  Part 1: targeted tests
%  ===================================================================
for g = 1:numel(gpus)
    gpu = gpus{g};
    cfgs = gpu_config(gpu);
    for k = 1:numel(cfgs)
        cfg = cfgs(k);
        fprintf('\n=== %s %s ===\n', gpu, cfg.fmt);
        T = run_fp32_tests(T, gpu, cfg);
        if cfg.fp16out
            T = run_fp16_out_tests(T, gpu, cfg);
        end
    end
end

%% ===================================================================
%  Part 2: comparison with the results measured on the GPUs
%  ===================================================================
if n_gpu_data > 0
    fprintf('\n=== GPU data in %s ===\n', data_dir);
    T = gpu_data_check(T, gpus, n_gpu_data, data_dir);
end

fprintf('\n%d passed, %d failed\n', T.pass, T.fail);
npass = T.pass;  nfail = T.fail;
end


%% -------------------------------------------------------------------
%  Features per GPU (paper, Table II)
%  -------------------------------------------------------------------
function cfgs = gpu_config(gpu)
    % fmt, N_FMA, grid exponent (G = 2^-gexp), fp16-output tests, and the
    % models' min_exp_limit for fp32 and fp16 output (E_max is clamped to
    % at least this value; NaN = no limit). The limits are model parameters,
    % not values reported in the paper.
    mk = @(fmt, nfma, gexp, fp16out, lim32, lim16) ...
        struct('fmt', fmt, 'nfma', nfma, 'gexp', gexp, 'fp16out', fp16out, ...
               'lim32', lim32, 'lim16', lim16);
    switch gpu
        case 'V100'
            cfgs = mk('fp16', 4, 23, true, NaN, -19);
        case {'A100', 'A2', 'A30'}
            cfgs = [mk('fp16', 8, 24, true, -132, -20), mk('bf16', 8, 24, false, -132, NaN), ...
                    mk('tf32', 4, 24, false, -132, NaN)];
        case {'Ada', 'L40S'}
            cfgs = [mk('fp16', 8, 24, true, -132, -20), mk('bf16', 8, 24, false, -132, NaN), ...
                    mk('tf32', 4, 24, false, -132, NaN), ...
                    mk('fp8-e4m3', 16, 13, true, NaN, NaN), mk('fp8-e5m2', 16, 13, true, NaN, NaN)];
        case {'H100', 'H200'}
            cfgs = [mk('fp16', 16, 25, true, -133, -21), mk('bf16', 16, 25, false, -133, NaN), ...
                    mk('tf32', 8, 25, false, -133, NaN), ...
                    mk('fp8-e4m3', 32, 13, true, NaN, NaN), mk('fp8-e5m2', 32, 13, true, NaN, NaN)];
        case {'B200', 'RTXPRO6000'}
            cfgs = [mk('fp16', 16, 25, true, -133, -21), mk('bf16', 16, 25, false, -133, NaN), ...
                    mk('tf32', 8, 25, false, -133, NaN)];
        otherwise
            error('test_NVIDIA_TC:gpu', 'Unknown GPU "%s".', gpu);
    end
end


%% -------------------------------------------------------------------
%  fp32 output
%  -------------------------------------------------------------------
function T = run_fp32_tests(T, gpu, cfg)
    f = cfg.fmt;  o = 'fp32';  K = cfg.nfma;
    is8 = strncmp(f, 'fp8', 3);
    G = 2^-cfg.gexp;                  % alignment grid at E_max = 0
    if is8, U = 2^-13; else, U = 2^-23; end
    FLT_MAX = (2 - 2^-23) * 2^127;
    m = max(2, round(U / G));         % number of grid probes
    id = @(n) 0:n-1;
    run = @(T, name, c, idx, a, b, expected, varargin) check(T, gpu, f, o, name, ...
        dot1(gpu, f, o, K, c, idx, a, b), expected, varargin{:});

    % Small products are given as a*b with both factors representable in
    % the input format (e.g. 2^-11 = 2^-5 * 2^-6 for E4M3).
    runp = @(T, name, c, idx, p, expected) run(T, name, c, idx, ...
        split_a(p), split_b(p), expected);

    % 1. Alignment grid and truncation (no sticky bit)
    T = runp(T, sprintf('grid: c = 1 + %d probes of G', m), ...
             1, id(m), G*ones(1, m), 1 + m*G);
    T = runp(T, sprintf('below grid: c = 1 + %d probes of G/2 (truncated)', m), ...
             1, id(m), (G/2)*ones(1, m), 1);
    T = runp(T, 'negative term below grid truncated toward zero', ...
             1, 0, -G/2, 1);
    if is8
        % Paper vectors (Ada / L40S): 13 fractional bits, early c
        T = run(T, 'paper: p1 = 1, p2 = p3 = 2^-13', ...
                0, [0 1 2], [1 2^-6 2^-6], [1 2^-7 2^-7], 1 + 2^-12);
        T = run(T, 'paper: c = 1, p1 = p2 = 2^-14 (c added early)', ...
                1, [0 1], [2^-7 2^-7], [2^-7 2^-7], 1);

        % fp8, fp32 output: the sum is exact on the 2^-13 grid, but after
        % normalisation the result is truncated again to 13 fractional bits,
        % so a carry costs the lowest grid bit(s). (With fp16 output, RNE sees
        % all grid bits instead; see the fp16-output tests.)
        T = runp(T, 'fp8 no carry: c = 1, p0 = 0.5, p1 = 2^-13 -> 1.5 + 2^-13 (kept)', ...
                 1, [0 1], [0.5 2^-13], 1.5 + 2^-13);
        T = runp(T, 'fp8 carry: c = 1, p0 = 1, p1 = 2^-13 -> 2 (not 2 + 2^-13)', ...
                 1, [0 1], [1 2^-13], 2);
        T = runp(T, 'fp8 carry: c = 1, p0 = 1, p1 = 2^-12 -> 2 + 2^-12 (kept)', ...
                 1, [0 1], [1 2^-12], 2 + 2^-12);
        T = runp(T, 'fp8 carry: -(c = 1, p0 = 1, p1 = 2^-13) -> -2', ...
                 -1, [0 1], [-1 -2^-13], -2);
        T = runp(T, 'fp8 two carries: c = 1, p0..p2 = 1, p3 = 2^-9, p4 = 2^-13 -> 4 + 2^-9', ...
                 1, 0:4, [1 1 1 2^-9 2^-13], 4 + 2^-9);
        T = runp(T, 'fp8 two carries: c = 1, p0..p2 = 1, p3 = 2^-9, p4 = 2^-12 -> 4 + 2^-9', ...
                 1, 0:4, [1 1 1 2^-9 2^-12], 4 + 2^-9);
        T = runp(T, 'fp8 two carries: c = 1, p0..p2 = 1, p3 = 2^-9, p4 = 2^-11 -> 4 + 2^-9 + 2^-11 (kept)', ...
                 1, 0:4, [1 1 1 2^-9 2^-11], 4 + 2^-9 + 2^-11);
        T = runp(T, 'fp8 on grid: c = 1, p0 = 2^-13 -> 1 + 2^-13 (kept, no carry)', ...
                 1, 0, 2^-13, 1 + 2^-13);
        T = runp(T, 'fp8 carry: c = 1, p0 = 1, p1 = p2 = 2^-13 -> 2 + 2^-12 (2^-13 terms summed first)', ...
                 1, [0 1 2], [1 2^-13 2^-13], 2 + 2^-12);

        % fp8, subnormal c, all products zero. A subnormal c counts as
        % exponent -126, so the grid is 2^(-126-13) = 2^-139 and bits of c
        % below it are truncated. (Model prediction; Hopper mma.sync keeps c
        % unchanged, wgmma / Ada mma.sync not yet measured.)
        T = run(T, 'fp8 subnormal c = 2^-127, no products -> c', ...
                2^-127, [], [], [], 2^-127);
        T = run(T, 'fp8 subnormal c = 2^-139 (lowest grid bit), no products -> c', ...
                2^-139, [], [], [], 2^-139);
        T = run(T, 'fp8 subnormal c = 2^-140 (below grid), no products -> +0', ...
                2^-140, [], [], [], 0, true);
    end

    % 2. Final rounding: truncation (RZ)
    T = runp(T, 'RZ: (2 - U) + 4U = 2 + 3U -> 2 + 2U', ...
             2 - U, 0, 4*U, 2 + 2*U);
    T = runp(T, 'RZ: -(2 - U) - 4U -> -(2 + 2U)', ...
             -(2 - U), 0, -4*U, -(2 + 2*U));
    if ~is8 && cfg.gexp >= 24
        T = run(T, 'RZ: 1 + 1.5u -> 1 + u', 1, 0, 1.5*2^-12, 2^-11, 1 + U);
    end

    % 3. FMA size: c = 2 - U, p_0 = 2U, p_i = U.
    %    Same block: 2 + 2U exact. Different blocks: 2 + U -> 2, then 2.
    for i = 1:2*K-1
        T = check(T, gpu, f, o, sprintf('N_FMA: 2U at 0, U at %d', i), ...
                  dot1(gpu, f, o, 2*K, 2 - U, [0 i], split_a([2*U U]), split_b([2*U U])), ...
                  ifelse(i < K, 2 + 2*U, 2));
    end

    % 4. Products are not normalised (paper, V100/A100/H100 vectors)
    if ~is8
        nG = 2^(cfg.gexp - 23);       % copies of G summing to u
        T = run(T, sprintf('denormalised products: 1.5*1.5 + u + %d*G', nG), ...
                0, id(2 + nG), [1.5, 2^-12, 2^-12*ones(1, nG)], ...
                [1.5, 2^-11, (G/2^-12)*ones(1, nG)], 2.25 + 2*U);
    end

    % 5. Cancellation
    T = runp(T, 'cancellation: 1 - 1 + G', 1, [0 1], [-1 G], G);
    T = runp(T, 'cancellation: 1 - 1 + G/2', 1, [0 1], [-1 G/2], 0);

    % 6. Subnormals on input and output
    switch f
        case 'fp16'
            T = run(T, 'subnormal input 2^-24 * 1', 0, 0, 2^-24, 1, 2^-24);
            T = run(T, 'subnormal inputs 2^-24 * 2^-24', 0, 0, 2^-24, 2^-24, 2^-48);
        case 'bf16'
            T = run(T, 'subnormal input 2^-133 * 1', 0, 0, 2^-133, 1, 2^-133);
            T = run(T, 'subnormal output 2^-75 * 2^-74', 0, 0, 2^-75, 2^-74, 2^-149);
            T = run(T, 'subnormal c + product: 2^-149 + 2^-149', ...
                    2^-149, 0, 2^-75, 2^-74, 2^-148);
        case 'tf32'
            T = run(T, 'subnormal input 2^-136 * 1', 0, 0, 2^-136, 1, 2^-136);
            T = run(T, 'subnormal output 2^-75 * 2^-74', 0, 0, 2^-75, 2^-74, 2^-149);
        case 'fp8-e4m3'
            T = run(T, 'subnormal input 2^-9 * 1', 0, 0, 2^-9, 1, 2^-9);
        case 'fp8-e5m2'
            T = run(T, 'subnormal input 2^-16 * 1', 0, 0, 2^-16, 1, 2^-16);
    end
    if ~is8
        T = run(T, 'subnormal c, no products', 2^-149, [], [], [], 2^-149);
    end

    % 6b. Is c = 0 ignored when E_max is chosen, or does it count as
    %     exponent -126? (bf16 only: needs products below 2^-126 and room
    %     for m+1 products in one block.)
    %     Not stated in the paper; the models ignore it (c_min_exp_limit = 0).
    %     p_0 = 2^-127 (e_a + e_b = -127), plus m probes of 2^(-150-n_eab)
    %     that sum to 2^-149.
    %     Ignored:      E_max = -127, grid 2^(-150-n_eab), probes kept
    %                   -> 2^-127 + 2^-149.
    %     Exponent -126: grid 2^(-149-n_eab), probes lost -> 2^-127.
    if strcmp(f, 'bf16')
        mz = 2^(cfg.gexp - 22);                   % 2^(n_eab + 1) probes
        za = [2^-63, 2^-75 * ones(1, mz)];
        zb = [2^-64, 2^-(75 + cfg.gexp - 23) * ones(1, mz)];
        T = run(T, 'c = +0 ignored when choosing E_max', ...
                0, id(1 + mz), za, zb, 2^-127 + 2^-149);
        T = run(T, 'c = -0 ignored when choosing E_max', ...
                -0, id(1 + mz), za, zb, 2^-127 + 2^-149);
        T = run(T, 'control: c = 2^-126 sets E_max = -126, probes lost', ...
                2^-126, id(1 + mz), za, zb, 1.5*2^-126);
    end

    % 6c. Minimum exponent for alignment (model: min_exp_limit = L).
    %     E_max is clamped to >= L, so with only tiny terms the grid stops
    %     at Gf = 2^(L - gexp). The result is p0 + (q + r) with
    %     q = 2^-149 - h, r = h: the sum reaches the fp32 step 2^-149 only if
    %     the h bits survive alignment (RZ otherwise drops it to p0).
    %     (A) E_max = L-1, h = Gf/2: clamp -> h lost -> p0
    %                              (no clamp, or limit <= L-1 -> p0 + 2^-149)
    %     (B) E_max = L,   h = Gf:   kept -> p0 + 2^-149
    %                              (limit >= L+1 -> p0)
    if strcmp(f, 'bf16') && ~isnan(cfg.lim32)
        L = cfg.lim32;  Gf = 2^(L - cfg.gexp);
        for t = 1:2
            if t == 1, Ep = L - 1; hh = Gf/2; tag = 'A'; else, Ep = L; hh = Gf; tag = 'B'; end
            k = round(-log2(hh) - 150);                % q = 2^-150 * (2 - 2^-k)
            [q1, q2] = two_minus_ulp(k);
            pa = [split_a(2^Ep), q1 * 2^-75, split_a(hh)];
            pb = [split_b(2^Ep), q2 * 2^-75, split_b(hh)];
            T = run(T, sprintf('min_exp_limit %d (%s): p0 = 2^%d, q = 2^-149 - 2^%d, r = 2^%d', ...
                    L, tag, Ep, log2(hh), log2(hh)), ...
                    0, [0 1 2], pa, pb, ifelse(t == 1, 2^Ep, 2^Ep + 2^-149));
        end
    end

    % 7. Special values (NaN before Inf)
    T = run(T, 'NaN input', 0, 0, NaN, 1, NaN);
    T = run(T, 'c = NaN', NaN, 0, 1, 1, NaN);
    T = run(T, 'c = +Inf', Inf, 0, 1, 1, Inf);
    T = run(T, 'c = -Inf', -Inf, 0, 1, 1, -Inf);
    if ~strcmp(f, 'fp8-e4m3')          % E4M3 has no infinities
        T = run(T, 'Inf * 0', 0, 0, Inf, 0, NaN);
        T = run(T, 'Inf * 2', 0, 0, Inf, 2, Inf);
        T = run(T, 'Inf - Inf', 0, [0 1], [Inf -Inf], [1 1], NaN);
        T = run(T, 'c = +Inf, product -Inf', Inf, 0, -Inf, 1, NaN);
        T = run(T, 'NaN and Inf', 0, [0 1], [NaN Inf], [1 1], NaN);
    end

    % 8. Overflow (needs the fp32 exponent range: bf16, tf32)
    if any(strcmp(f, {'bf16', 'tf32'}))
        T = run(T, 'overflow: FLT_MAX + 2^104 -> Inf', FLT_MAX, 0, 2^52, 2^52, Inf);
        T = run(T, 'no overflow: FLT_MAX + 2^103 -> FLT_MAX (RZ)', ...
                FLT_MAX, 0, 2^52, 2^51, FLT_MAX);
        T = run(T, 'overflow: -FLT_MAX - 2^104 -> -Inf', -FLT_MAX, 0, -2^52, 2^52, -Inf);
        % Products may exceed the fp32 range (prd_limit = 0 in the models)
        T = run(T, 'products beyond fp32 range cancel: 2^140 - 2^140', ...
                0, [0 1], [2^70 -2^70], [2^70 2^70], 0);
    end
end


%% -------------------------------------------------------------------
%  fp16 output (fp16 and fp8 inputs): round to nearest, ties to even
%  -------------------------------------------------------------------
function T = run_fp16_out_tests(T, gpu, cfg)
    f = cfg.fmt;  o = 'fp16';  K = cfg.nfma;
    run = @(T, name, c, idx, a, b, expected) check(T, gpu, f, o, name, ...
        dot1(gpu, f, o, K, c, idx, a, b), expected);

    T = run(T, 'RNE: exact 1 + 2^-10', 1, 0, 2^-5, 2^-5, 1 + 2^-10);
    T = run(T, 'RNE: tie 1 + 2^-11 -> 1', 1, 0, 2^-6, 2^-5, 1);
    T = run(T, 'RNE: tie 1 + 3*2^-11 -> 1 + 2^-9', 1, 0, 1.5*2^-5, 2^-5, 1 + 2^-9);
    T = run(T, 'RNE: -(1 + 3*2^-11) -> -(1 + 2^-9)', -1, 0, -1.5*2^-5, 2^-5, -(1 + 2^-9));
    T = run(T, 'RNE: 1 + 1.25*2^-11 -> 1 + 2^-10', 1, 0, 1.25*2^-6, 2^-5, 1 + 2^-10);
    T = run(T, 'RNE: 1 + 0.75*2^-11 -> 1', 1, 0, 1.5*2^-6, 2^-6, 1);
    T = run(T, 'overflow: 65504 + 16 (tie) -> Inf', 65504, 0, 4, 4, Inf);
    T = run(T, 'no overflow: 65504 + 8 -> 65504', 65504, 0, 4, 2, 65504);
    T = run(T, 'subnormal output 2^-18', 0, 0, 2^-9, 2^-9, 2^-18);
    T = run(T, 'NaN input', 0, 0, NaN, 1, NaN);
    if strncmp(f, 'fp8', 3)
        % fp8 inputs, fp16 output: the sum is exact on the 2^-13 grid and
        % RNE to fp16 sees all of its bits (no extra truncation to 13 bits).
        T = run(T, 'fp8 RNE: c = 1, p0 = 2^-13 -> 1 (below half an fp16 ulp)', ...
                1, 0, 2^-6, 2^-7, 1);
        % 2 + 2^-10 is a tie between 2 and 2 + 2^-9 (fp16 ulp at 2 is 2^-9).
        T = run(T, 'fp8 RNE: c = 1, p0 = 1, p1 = 2^-10 -> 2 (tie to even)', ...
                1, [0 1], [1 2^-5], [1 2^-5], 2);
        T = run(T, 'fp8 RNE: c = 1, p0 = 1, p1 = 2^-10, p2 = 2^-14 -> 2 (2^-14 below grid, still a tie)', ...
                1, [0 1 2], [1 2^-5 2^-7], [1 2^-5 2^-7], 2);
        T = run(T, 'fp8 RNE: c = 1, p0 = 1, p1 = 2^-10, p2 = 2^-13 -> 2 + 2^-9 (2^-13 breaks the tie)', ...
                1, [0 1 2], [1 2^-5 2^-6], [1 2^-5 2^-7], 2 + 2^-9);
    end
    % Minimum exponent for alignment (model: min_exp_limit = L, fp16 output).
    %     p0 + 2^-25 + h: 2^-25 is half the fp16 subnormal step, a tie that
    %     rounds to even (down to p0) unless the h bits survive alignment.
    %     (A) E_max = L-1, h = Gf/2: clamp -> h lost -> tie -> p0
    %     (B) E_max = L,   h = Gf:   kept -> p0 + 2^-24
    if strcmp(f, 'fp16') && ~isnan(cfg.lim16)
        L = cfg.lim16;  Gf = 2^(L - cfg.gexp);
        for t = 1:2
            if t == 1, Ep = L - 1; hh = Gf/2; tag = 'A'; else, Ep = L; hh = Gf; tag = 'B'; end
            pa = [split_a(2^Ep), 2^-12, split_a(hh)];
            pb = [split_b(2^Ep), 2^-13, split_b(hh)];
            T = run(T, sprintf('min_exp_limit %d (%s): p0 = 2^%d, p1 = 2^-25 (tie), p2 = 2^%d', ...
                    L, tag, Ep, log2(hh)), ...
                    0, [0 1 2], pa, pb, ifelse(t == 1, 2^Ep, 2^Ep + 2^-24));
        end
    end
end


%% -------------------------------------------------------------------
%  Part 2: GPU data
%  -------------------------------------------------------------------
function T = gpu_data_check(T, gpus, n_max, data_dir)
    fmts = {'fp16', 'bf16', 'tf32', 'E4M3', 'E5M2'};
    for g = 1:numel(gpus)
        gpu = gpus{g};
        for k = 1:numel(fmts)
            fdir = fullfile(data_dir, gpu, fmts{k});
            if ~exist(fdir, 'dir'), continue; end
            infmt = fmts{k};
            if any(strcmp(infmt, {'E4M3', 'E5M2'}))
                infmt = ['fp8-' lower(infmt)];
            end
            A = read_hex(fullfile(fdir, sprintf('a_%s_%s.txt', gpu, fmts{k})), n_max);
            B = read_hex(fullfile(fdir, sprintf('b_%s_%s.txt', gpu, fmts{k})), n_max);
            C = read_bin(fullfile(fdir, sprintf('c_%s_fp32.txt', gpu)), n_max);
            if any(strcmp(gpu, {'H100', 'H200'})) && strncmp(infmt, 'fp8', 3)
                C(:) = 0;             % wgmma: D = A*B + D with D = 0
            end
            for o = {'fp32', 'fp16'}
                dfile = fullfile(fdir, sprintf('d_%s_%s.txt', gpu, o{1}));
                if ~exist(dfile, 'file'), continue; end
                % These sets were measured through mma.sync (fp8 converted
                % to fp16, interleaved groups, c added last with RNE; paper
                % Table II). The models implement the wgmma/QMMA path, so
                % they are not expected to match.
                if strncmp(infmt, 'fp8', 3) && (strcmp(gpu, 'B200') || ...
                        (any(strcmp(gpu, {'H100', 'H200'})) && strcmp(o{1}, 'fp16')))
                    fprintf('  %-10s %-9s -> %s: skipped (mma.sync data, not modelled)\n', ...
                            gpu, infmt, o{1});
                    continue
                end
                D = read_bin(dfile, n_max);
                n = min([size(A, 1), size(B, 1), numel(C), numel(D)]);
                bad = 0;
                for r = 1:n
                    c = C(r);
                    if strcmp(o{1}, 'fp16'), c = round_fp16(c); end
                    d = call_model(gpu, A(r, :), B(r, :).', c, infmt, o{1});
                    if isequaln(single(d), single(D(r)))
                        T.pass = T.pass + 1;
                    else
                        T.fail = T.fail + 1;
                        bad = bad + 1;
                        if bad <= 3
                            fprintf('  FAIL [%s %s->%s] line %d: got %s, GPU %s\n', ...
                                gpu, infmt, o{1}, r, num2hex(single(d)), num2hex(single(D(r))));
                        end
                    end
                end
                fprintf('  %-10s %-9s -> %s: %5d dot products, %5d mismatches\n', ...
                        gpu, infmt, o{1}, n, bad);
            end
        end
    end
end

function X = read_hex(file, n_max)
    lines = read_lines(file, n_max);
    X = zeros(numel(lines), numel(strsplit(lines{1})));
    for i = 1:numel(lines)
        h = strsplit(lines{i});
        X(i, :) = double(typecast(uint32(hex2dec(h)), 'single'));
    end
end

function x = read_bin(file, n_max)
    lines = read_lines(file, n_max);
    x = zeros(numel(lines), 1);
    for i = 1:numel(lines)
        x(i) = double(typecast(uint32(bin2dec(lines{i})), 'single'));
    end
end

function lines = read_lines(file, n_max)
    fid = fopen(file, 'r');
    if fid < 0, error('test_NVIDIA_TC:file', 'Cannot open %s', file); end
    lines = {};
    while numel(lines) < n_max
        t = fgetl(fid);
        if ~ischar(t), break; end
        t = strtrim(t);
        if ~isempty(t), lines{end+1} = t; end %#ok<AGROW>
    end
    fclose(fid);
end

function y = round_fp16(x)
% Round a double to the nearest fp16 value, ties to even.
    if x == 0 || ~isfinite(x), y = x; return; end
    e = max(floor(log2(abs(x))), -14);
    q = 2^(e - 10);
    r = x / q;
    f = floor(r);
    if r - f > 0.5 || (r - f == 0.5 && mod(f, 2) == 1)
        f = f + 1;
    end
    y = f * q;
    if abs(y) > 65504, y = sign(y) * Inf; end
end


%% -------------------------------------------------------------------
%  Helpers
%  -------------------------------------------------------------------

% d = c + sum a(k)*b(k), with nonzero a, b only at the 0-based positions idx
function d = dot1(gpu, fmt, outfmt, K, c, idx, aval, bval)
    a = zeros(1, K);  b = ones(K, 1);
    a(idx + 1) = aval;
    b(idx + 1) = bval;
    % Guard: every input must be exact in its format, otherwise the GPU
    % (and the model with CPFloat) would see a different value.
    bad = [a(:); b(:)];
    bad = bad(~representable(bad, fmt));
    if ~isempty(bad)
        fprintf('  ERROR [%s %s->%s] input %.10g not representable in %s\n', ...
                gpu, fmt, outfmt, bad(1), fmt);
        d = [];
        return;
    end
    d = call_model(gpu, a, b, c, fmt, outfmt);
end

function [f1, f2] = two_minus_ulp(k)
% f1 * f2 = 2 - 2^-k with both factors exact in bf16 (8-bit significands).
    switch k
        case 6, f1 = 127/64;  f2 = 1;        % 1.111111b
        case 7, f1 = 3/2;     f2 = 85/64;    % 255/128 = 1.1b * 1.010101b
        case 8, f1 = 7/4;     f2 = 73/64;    % 511/256 = 1.11b * 1.001001b
        case 9, f1 = 33/32;   f2 = 31/16;    % 1023/512 = 1.00001b * 1.1111b
        otherwise, error('test_NVIDIA_TC:k', 'No factorisation for k = %d', k);
    end
end

function a = split_a(p)
% Factors p = split_a(p) .* split_b(p), each as large as possible in
% magnitude balance, so that both fit fp8/fp16 for tiny products.
    a = p;
    nz = isfinite(p) & p ~= 0;
    e = floor(log2(abs(p(nz))));
    a(nz) = p(nz) ./ 2.^e .* 2.^ceil(e/2);     % mantissa kept in a
end

function b = split_b(p)
    b = ones(size(p));
    nz = isfinite(p) & p ~= 0;
    e = floor(log2(abs(p(nz))));
    b(nz) = 2.^(e - ceil(e/2));
end

function ok = representable(x, fmt)
% True where x is exactly representable in the input format fmt
% (NaN allowed; Inf allowed except in E4M3, which has no infinities).
    switch fmt
        case 'fp16',     emin = -14;  p = 10;  xmax = 65504;               hasInf = true;
        case 'bf16',     emin = -126; p = 7;   xmax = (2 - 2^-7) * 2^127;  hasInf = true;
        case 'tf32',     emin = -126; p = 10;  xmax = (2 - 2^-10) * 2^127; hasInf = true;
        case 'fp8-e4m3', emin = -6;   p = 3;   xmax = 448;                 hasInf = false;
        case 'fp8-e5m2', emin = -14;  p = 2;   xmax = 57344;               hasInf = true;
        otherwise, error('test_NVIDIA_TC:fmt', 'Unknown format %s', fmt);
    end
    ok = true(size(x));
    ok(isinf(x)) = hasInf;
    f = isfinite(x) & x ~= 0;
    e = max(floor(log2(abs(x(f)))), emin);
    q = 2.^(e - p);                            % spacing at that exponent
    ok(f) = (abs(x(f)) <= xmax) & (x(f) ./ q == round(x(f) ./ q));
end

function d = call_model(gpu, a, b, c, fmt, outfmt)
    % evalc hides the "CPFloat not used" messages printed by GEMM.
    % A model error is reported and returned as an empty result (a failure).
    d = [];
    try
        if strcmp(gpu, 'V100')
            evalc('d = V100TC(1, a, b, 1, c, outfmt);');
        else
            evalc('d = feval([gpu ''TC''], 1, a, b, 1, c, fmt, outfmt);');
        end
    catch err
        fprintf('  ERROR [%s %s->%s] %s\n', gpu, fmt, outfmt, err.message);
    end
end

function T = check(T, gpu, fmt, outfmt, name, got, expected, plus_zero)
    if nargin < 8, plus_zero = false; end
    ok = isequaln(single(got), single(expected));
    if ok && plus_zero
        ok = (1/got > 0);                       % result must be +0
    end
    if ok
        T.pass = T.pass + 1;
    else
        T.fail = T.fail + 1;
        fprintf('  FAIL [%s %s->%s] %s: got %.10g (%s), expected %.10g\n', ...
                gpu, fmt, outfmt, name, got, num2hex(single(got)), expected);
    end
end

function y = ifelse(cond, a, b)
    if cond, y = a; else, y = b; end
end
