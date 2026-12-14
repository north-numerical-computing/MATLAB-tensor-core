function [npass, nfail] = test_AMD_MC(archs)
% TEST_AMD_MC  Tests of the AMD matrix core models (models/CDNA1.m, CDNA2.m, CDNA3.m).
%
%   [npass, nfail] = test_AMD_MC
%   [npass, nfail] = test_AMD_MC(archs)
%
% archs  cell array of architectures (default: all):
%        'CDNA1'   MI100
%        'CDNA2'   MI210, MI250
%        'CDNA3'   MI300A, MI300X
%
% The test vectors are those reported in
%   F. A. Khattak, M. Mikaitis and C. J. Graziani, "Accurate Models of AMD
%   Matrix Cores", arXiv:2609.14845, Sections 4.1-4.3,
% with outcomes measured on the GPUs. Tests marked (derived) follow from
% the features in the paper but are not listed there.
%
% Features (paper, Table 3 and Section 4):
%   CDNA 1  fp16: N_FMA = 4, exact accumulation within a block, RNE,
%                 subnormals kept.  bf16: N_FMA = 2, products exact and
%                 allowed beyond 2^128, Inf detected only on input.
%   CDNA 2  fp16/bf16: pairwise summation in groups of 4, RNE, subnormal
%                 inputs, c and results flushed to zero, products >= 2^128
%                 become Inf.
%   CDNA 3  fp16/bf16: N_FMA = 8, n_eab = 1, products not normalised,
%                 alignment rounds down (RD), c added late after RD
%                 alignment to 24 fractional bits, RD to 31 fractional bits
%                 after normalisation, then RNE to fp32; c = 0 counts as
%                 exponent -126; subnormals kept; |p| >= 2^128 -> Inf.
%           binary8 (FNUZ): N_FMA = 16 with odd/even partial sums
%                 combined before c is added.
%
% Not covered: fp32 inputs (sequential FMA on all three generations; no
% model in the repo), CDNA 2 bf16 "_1k" vs other instruction group sizes,
% and tf32/xf32 input truncation (needs CPFloat).
%
% All inputs are exact in their formats (checked before each call), so
% CPFloat is not needed. Products are given as a*b with both factors exact.

all_archs = {'CDNA1', 'CDNA2', 'CDNA3'};
if nargin < 1 || isempty(archs), archs = all_archs; end
if ischar(archs), archs = {archs}; end

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'models'), '-end');
addpath(fullfile(here, '..', 'models', 'tools'), '-end');

T = struct('pass', 0, 'fail', 0);
for g = 1:numel(archs)
    switch upper(archs{g})
        case 'CDNA1', T = test_cdna1(T, 'MI100MC');
        case 'CDNA2', T = test_cdna2(T, 'MI210MC');
        case 'CDNA3', T = test_cdna3(T, 'MI300XMC');
        otherwise, error('test_AMD_MC:arch', 'Unknown architecture "%s" (use CDNA1, CDNA2 or CDNA3).', archs{g});
    end
end

fprintf('\n%d passed, %d failed\n', T.pass, T.fail);
npass = T.pass;  nfail = T.fail;
end


%% ===================================================================
%  CDNA1 (MI100), Section 4.1
%  ===================================================================
function T = test_cdna1(T, gpu)
    x = 2^-23 + 2^-24;                         % 1.5 * 2^-23

    %% fp16 (Section 4.1.2): N_FMA = 4, exact within a block, RNE
    f = 'fp16';  K = 8;
    fprintf('\n=== %s %s ===\n', gpu, f);
    r = @(T, name, c, p, idx, expected) check(T, gpu, f, name, ...
            dotp(gpu, f, K, c, idx, p), expected);

    T = r(T, 'subnormal c = 2^-130, no products', 2^-130, [], [], 2^-130);
    T = r(T, 'subnormal c = -2^-140, no products', -2^-140, [], [], -2^-140);
    T = check(T, gpu, f, 'subnormal inputs 2^-24 * 2^-24', ...
              dotab(gpu, f, K, 0, 0, 2^-24, 2^-24), 2^-48);
    T = check(T, gpu, f, 'subnormal inputs 2^-24 * -2^-24', ...
              dotab(gpu, f, K, 0, 0, 2^-24, -2^-24), -2^-48);

    % Rounding: RNE
    T = r(T, 'RNE: c = 2^-24, p1 = 1 -> 1 (tie)', 2^-24, 1, 0, 1);
    T = r(T, 'RNE: c = -2^-24, p1 = -1 -> -1', -2^-24, -1, 0, -1);
    T = r(T, 'RNE: c = 2^-23+2^-24, p1 = 1 -> 1+2^-22', x, 1, 0, 1 + 2^-22);
    T = r(T, 'RNE: c = -(2^-23+2^-24), p1 = -1 -> -(1+2^-22)', -x, -1, 0, -(1 + 2^-22));

    % Exact within a block: any order of {1, x, x} over c, p1, p2
    v = [1 x x];
    for s = 0:2
        w = circshift(v, s);
        T = r(T, sprintf('exact: (c, p1, p2) = rotation %d of (1, x, x)', s), ...
              w(1), w(2:3), [0 1], 1 + 2^-22 + 2^-23);
    end

    % N_FMA = 4: c = 1, p1 = x, pj = x
    for j = 2:8
        T = r(T, sprintf('N_FMA: c = 1, p1 = p%d = 2^-23+2^-24', j), ...
              1, [x x], [0 j-1], ifelse(j <= 4, 1 + 2^-22 + 2^-23, 1 + 2^-21));
    end

    % Test (1): {1, 2^-24, 2^-(25+n)} in any order -> 1 + 2^-23
    for n = [0 4 10 23]
        v = [1 2^-24 2^-(25+n)];
        for s = 0:2
            w = circshift(v, s);
            T = r(T, sprintf('(1) n = %d, rotation %d of (1, 2^-24, 2^-(25+n))', n, s), ...
                  w(1), w(2:3), [0 1], 1 + 2^-23);
        end
    end
    % Test (2): {1, 2^-23+2^-24, -2^-(25+n)} in any order -> 1 + 2^-23
    for n = [0 4 10 22]
        v = [1 x -2^-(25+n)];
        for s = 0:2
            w = circshift(v, s);
            T = r(T, sprintf('(2) n = %d, rotation %d of (1, x, -2^-(25+n))', n, s), ...
                  w(1), w(2:3), [0 1], 1 + 2^-23);
        end
    end
    % Test (3): 1 + 2^-23 + (2^-25 + ... + 2^-L) + 2^-L = 1 + 1.5*2^-23 (tie)
    %   2^-25 + ... + 2^-L = 2^-24 - 2^-L = ((1-2^-m)*2^-12) * ((1+2^-m)*2^-12)
    for m = [1 3 10]
        L = 24 + 2*m;
        for sg = [1 -1]
            a = sg * [2^-12, (1 - 2^-m) * 2^-12, split_a(2^-L)];
            b =      [2^-11, (1 + 2^-m) * 2^-12, split_b(2^-L)];
            T = check(T, gpu, f, sprintf('(3) L = %d, sign %+d: 1 + 2^-23 + sum + 2^-L', L, sg), ...
                      dotab(gpu, f, K, sg, 0:2, a, b), sg * (1 + 2^-22));
        end
    end

    % Special values
    T = check(T, gpu, f, 'Inf * 1', dotab(gpu, f, K, 0, 0, Inf, 1), Inf);
    T = check(T, gpu, f, '-Inf * 1', dotab(gpu, f, K, 0, 0, -Inf, 1), -Inf);
    T = check(T, gpu, f, 'Inf - Inf -> NaN', dotab(gpu, f, K, 0, [0 1], [Inf -Inf], [1 1]), NaN);

    %% bf16 (Section 4.1.3): N_FMA = 2, products exact, may exceed 2^128
    f = 'bf16';  K = 4;
    fprintf('\n=== %s %s ===\n', gpu, f);
    r = @(T, name, c, p, idx, expected) check(T, gpu, f, name, ...
            dotp(gpu, f, K, c, idx, p), expected);

    for sg = [1 -1]
        T = check(T, gpu, f, sprintf('subnormal: %+d(1.5*2^-149 + 2^-149) -> 2^-148 (RNE tie)', sg), ...
                  dotab(gpu, f, K, 0, [0 1], sg*[1.5*2^-75, 2^-75], [2^-74, 2^-74]), sg * 2^-148);
        T = check(T, gpu, f, sprintf('subnormal: %+d(1.25*2^-148 + 2^-149) -> 2^-147 (RNE tie)', sg), ...
                  dotab(gpu, f, K, 0, [0 1], sg*[1.25*2^-74, 2^-75], [2^-74, 2^-74]), sg * 2^-147);
    end
    for n = [0 10 100 241]
        for sg = [1 -1]
            T = r(T, sprintf('exact: %+d(1 + (2^-23+2^-24) - 2^-(25+%d))', sg, n), ...
                  sg, sg * [x, -2^-(25+n)], [0 1], sg * (1 + 2^-23));
        end
    end
    % N_FMA = 2 (derived): c = 1, p1 = pj = x; one block -> exact, else two RNEs
    for j = 2:4
        T = r(T, sprintf('N_FMA (derived): c = 1, p1 = p%d = 2^-23+2^-24', j), ...
              1, [x x], [0 j-1], ifelse(j <= 2, 1 + 2^-22 + 2^-23, 1 + 2^-21));
    end
    T = check(T, gpu, f, 'Inf input (2^128 in bf16) * 2^-20 -> Inf', ...
              dotab(gpu, f, K, 0, 0, Inf, 2^-20), Inf);
    T = check(T, gpu, f, '-Inf input * 2^-20 -> -Inf', ...
              dotab(gpu, f, K, 0, 0, -Inf, 2^-20), -Inf);
    T = check(T, gpu, f, 'products beyond 2^128: 2^65*2^64 - 2^65*2^64 -> 0', ...
              dotab(gpu, f, K, 0, [0 1], [2^65 2^65], [2^64 -2^64]), 0);
    for sg = [1 -1]
        % c = 2^-149, p1 = 2^-151 + ... + 2^-156 = 2^-150 - 2^-156, p2 = 2^-156
        T = check(T, gpu, f, sprintf('underflow: %+d(2^-149 + (2^-150-2^-156) + 2^-156) -> 2^-148', sg), ...
                  dotab(gpu, f, K, sg * 2^-149, [0 1], ...
                        sg * [(1 - 2^-3) * 2^-75, 2^-78], [(1 + 2^-3) * 2^-75, 2^-78]), ...
                  sg * 2^-148);
    end
    T = check(T, gpu, f, 'Inf - Inf -> NaN', dotab(gpu, f, K, 0, [0 1], [Inf -Inf], [1 1]), NaN);
end


%% ===================================================================
%  CDNA2 (MI210, MI250), Section 4.2
%  ===================================================================
function T = test_cdna2(T, gpu)
    x = 2^-23 + 2^-24;

    %% fp16 (Section 4.2.1): pairwise in groups of 4, subnormals flushed
    f = 'fp16';  K = 8;
    fprintf('\n=== %s %s ===\n', gpu, f);
    r = @(T, name, c, p, idx, expected) check(T, gpu, f, name, ...
            dotp(gpu, f, K, c, idx, p), expected);

    T = r(T, 'subnormal c = 2^-130 flushed, no products', 2^-130, [], [], 0);
    T = check(T, gpu, f, 'subnormal input 2^-24 * 1 flushed', ...
              dotab(gpu, f, K, 0, 0, 2^-24, 1), 0);
    T = r(T, 'RNE: c = 2^-24, p1 = 1 -> 1 (tie)', 2^-24, 1, 0, 1);
    T = r(T, 'RNE: c = -2^-24, p1 = -1 -> -1', -2^-24, -1, 0, -1);
    T = r(T, 'RNE: c = 2^-23+2^-24, p1 = 1 -> 1+2^-22', x, 1, 0, 1 + 2^-22);
    T = r(T, 'RNE: c = -(2^-23+2^-24), p1 = -1 -> -(1+2^-22)', -x, -1, 0, -(1 + 2^-22));

    % Test (2): c = 1, p1 = pj = x
    for j = 2:8
        T = r(T, sprintf('(2) c = 1, p1 = p%d = 2^-23+2^-24', j), ...
              1, [x x], [0 j-1], ifelse(j <= 4, 1 + 2^-22 + 2^-23, 1 + 2^-21));
    end
    % Test (3): c = 0, one product 1, two products x
    T = r(T, '(3) c = 0, p1 = 1, p3 = p4 = x', 0, [1 x x], [0 2 3], 1 + 2^-22 + 2^-23);
    T = r(T, '(3) c = 0, p2 = 1, p3 = p4 = x', 0, [1 x x], [1 2 3], 1 + 2^-22 + 2^-23);
    % Test (4): pairwise sums
    T = r(T, '(4) c = 0, p1 = p3 = 1, p2 = p4 = x -> 2 + 2^-21', ...
          0, [1 x 1 x], 0:3, 2 + 2^-21);
    T = r(T, '(4) c = 2^-23+2^-25, p1 = p3 = 1, p2 = p4 = x -> 2 + 2^-21 + 2^-22', ...
          2^-23 + 2^-25, [1 x 1 x], 0:3, 2 + 2^-21 + 2^-22);
    T = check(T, gpu, f, 'Inf - Inf -> NaN', dotab(gpu, f, K, 0, [0 1], [1 1], [Inf -Inf]), NaN);

    %% bf16 (Section 4.2.2)
    f = 'bf16';  K = 4;
    fprintf('\n=== %s %s ===\n', gpu, f);
    T = check(T, gpu, f, 'product 2^128 -> Inf: 2^128 - 2^128 -> NaN', ...
              dotab(gpu, f, K, 0, [0 1], [2^64 2^64], [2^64 -2^64]), NaN);
    T = check(T, gpu, f, 'subnormal products 2^-127 + 2^-127 flushed -> 0', ...
              dotab(gpu, f, K, 0, [0 1], [2^-64 2^-63], [2^-63 2^-64]), 0);
end


%% ===================================================================
%  CDNA3 (MI300A, MI300X), Section 4.3
%  ===================================================================
function T = test_cdna3(T, gpu)
    h = 2^-24;

    %% fp16 (Section 4.3.1)
    f = 'fp16';  K = 16;
    fprintf('\n=== %s %s ===\n', gpu, f);
    r = @(T, name, c, p, idx, expected) check(T, gpu, f, name, ...
            dotp(gpu, f, K, c, idx, p), expected);

    % c, p1, p2 from {1, 2^-24, 2^-24}
    v = [1 h h];
    for s = 0:2
        for sg = [1 -1]
            w = sg * circshift(v, s);
            T = r(T, sprintf('%+d * rotation %d of (1, 2^-24, 2^-24) over (c, p1, p2)', sg, s), ...
                  w(1), w(2:3), [0 1], sg * (1 + 2^-23));
        end
    end
    % N_FMA = 8
    for j = 2:16
        T = r(T, sprintf('N_FMA: c = 1, p1 = p%d = 2^-24%s', j, ifelse(j > 8, ' (derived)', '')), ...
              1, [h h], [0 j-1], ifelse(j <= 8, 1 + 2^-23, 1));
    end
    % n_eab: bits below 2^-24 lost when E_max = 0
    for j = [1 5 10]
        for sg = [1 -1]
            T = r(T, sprintf('n_eab: %+d(1 + 2^-24(1+2^-%d)) -> %+d', sg, j, sg), ...
                  0, sg * [1, h * (1 + 2^-j)], [0 1], sg);
        end
    end
    % Products not normalised
    T = check(T, gpu, f, 'denormalised products: 1.5*1.5 + 2^-23 + 2^-24 + 2^-24', ...
              dotab(gpu, f, K, 0, 0:3, [1.5 2^-12 2^-12 2^-12], [1.5 2^-11 2^-12 2^-12]), ...
              2.25 + 2^-22);
    T = check(T, gpu, f, 'control: 2.25*1 + 2^-23 + 2^-24 + 2^-24', ...
              dotab(gpu, f, K, 0, 0:3, [2.25 2^-12 2^-12 2^-12], [1 2^-11 2^-12 2^-12]), 2.25);
    % c added late
    T = r(T, 'late c: c = 1, p1 = p2 = 2^-25, p3 = 2^-24', 1, [2^-25 2^-25 h], 0:2, 1 + 2^-23);
    T = r(T, 'late c: c = 2^-24, p1 = 1, p2 = 2^-24', h, [1 h], [0 1], 1 + 2^-23);
    % c aligned with RD to 24 fractional bits
    for j = [1 10 20]
        T = r(T, sprintf('c RD: c = 2^-24(1+2^-%d), p1 = 1 -> 1', j), h * (1 + 2^-j), 1, 0, 1);
        T = r(T, sprintf('c RD: c = -2^-24(1+2^-%d), p1 = -1 -> -1-2^-23', j), ...
              -h * (1 + 2^-j), -1, 0, -1 - 2^-23);
    end
    % Test (1): RD to 31 fractional bits after normalisation
    for j = 1:10
        T = r(T, sprintf('(1) c = 1, p1 = 2^-24(1+2^-%d)', j), 1, h * (1 + 2^-j), 0, ...
              ifelse(j < 8, 1 + 2^-23, 1));
        T = r(T, sprintf('(1) c = -1, p1 = -2^-24(1+2^-%d) -> -1-2^-23', j), ...
              -1, -h * (1 + 2^-j), 0, -1 - 2^-23);
    end
    % Test (2): c = 1, sum of products -(2^-24 + 2^-26 + ... + 2^-(30+j)),
    %   given as at most 3 products so they stay in one block of 8:
    %   2^-26 + ... + 2^-30 = (1-2^-5)*2^-25, 2^-31 + ... + 2^-(30+j) = (1-2^-j)*2^-30.
    %   Exact: 1 - 1.5*2^-24 + 2^-(30+j), just above the tie. The 2^-(30+j) bit
    %   survives RD to 31 fractional bits (result exponent -1) only for j <= 2.
    for j = 0:10
        a = -[2^-12, (1 - 2^-5) * 2^-12];   b = [2^-12, 2^-13];
        if j > 0
            a = [a, -(1 - 2^-j) * 2^-10];   b = [b, 2^-20];
        end
        T = check(T, gpu, f, sprintf('(2) c = 1, sum p = -(2^-24 + 2^-26..2^-%d)', 30+j), ...
                  dotab(gpu, f, K, 1, 0:numel(a)-1, a, b), ifelse(j <= 2, 1 - 2^-24, 1 - 2^-23));
    end
    % Test (3)
    p = [-h, -2.^-(26:31), 2^-33];
    T = r(T, '(3) c = 1, p = -(2^-24, 2^-26..2^-31) + 2^-33', 1, p, 0:numel(p)-1, 1 - 2^-24);
    % Truncation after normalisation (RD to 31 bits)
    for j = 24:32
        k = j - 23;
        T = check(T, gpu, f, sprintf('trunc: c = 2-2^-22, p1 = 2^-22, p2 = 2^-23+2^-%d', j), ...
                  dotab(gpu, f, K, 2 - 2^-22, [0 1], [2^-11, (1 + 2^-k) * 2^-12], [2^-11, 2^-11]), ...
                  ifelse(j <= 30, 2 + 2^-22, 2));
    end
    for j = 28:32
        k = j - 23;
        T = check(T, gpu, f, sprintf('trunc: c = -2+2^-21, p = -2^-21, -2^-22, -(2^-23-2^-%d)', j), ...
                  dotab(gpu, f, K, -2 + 2^-21, 0:2, ...
                        [-2^-10, -2^-11, -(1 - 2^-k) * 2^-12], [2^-11, 2^-11, 2^-11]), ...
                  ifelse(j <= 30, -2 - 2^-22, -2 - 2^-21));
    end
    T = r(T, 'c = 1, p1 = 2^-24, p2 = 2^-31 -> 1+2^-23', 1, [h 2^-31], [0 1], 1 + 2^-23);
    T = r(T, 'c = 1, p1 = 2^-24, p2 = 2^-32 -> 1', 1, [h 2^-32], [0 1], 1);
    p = -[h, 2.^-(26:32)];
    T = r(T, 'norm: c = 1, p = -(2^-24, 2^-26..2^-32) -> 1-2^-24', 1, p, 0:numel(p)-1, 1 - 2^-24);

    % Algorithm 1, Case B (products below c): after c is added, the sum is
    % normalised and rounded DOWN (towards -Inf) to 31 fractional bits, then
    % rounded to fp32 with RNE. Bits below 2^-31 (result exponent 0) are lost,
    % but RD moves a negative sum down, which breaks the tie at 2^-24.
    for k = [1 2 5 10]
        T = r(T, sprintf('RD 31 bits: c = 1, p = 2^-24, 2^-%d -> 1 (bit lost, tie to even)', 31+k), ...
              1, [h 2^-(31+k)], [0 1], 1);
        T = r(T, sprintf('RD 31 bits: c = -1, p = -2^-24, -2^-%d -> -(1+2^-23) (RD breaks the tie)', 31+k), ...
              -1, [-h -2^-(31+k)], [0 1], -(1 + 2^-23));
    end
    % Same after a carry (result exponent 1: lowest kept bit 2^-30).
    for j = [31 32]
        k = j - 23;
        T = check(T, gpu, f, sprintf('RD 31 bits after carry: c = -(2-2^-22), p = -2^-22, -(2^-23+2^-%d) -> -(2+2^-22)', j), ...
                  dotab(gpu, f, K, -(2 - 2^-22), [0 1], [-2^-11, -(1 + 2^-k) * 2^-12], [2^-11, 2^-11]), ...
                  -(2 + 2^-22));
    end
    T = check(T, gpu, f, 'Inf - Inf -> NaN', dotab(gpu, f, K, 0, [0 1], [Inf -Inf], [1 1]), NaN);

    %% bf16 (Sections 4.3.1-4.3.2: vectors that need the fp32 exponent range)
    f = 'bf16';  K = 16;
    fprintf('\n=== %s %s ===\n', gpu, f);
    r = @(T, name, c, p, idx, expected) check(T, gpu, f, name, ...
            dotp(gpu, f, K, c, idx, p), expected);

    T = r(T, 'c = 2^10, p1 = 2^35, p2 = -2^35 -> 0 (c below the 24-bit grid)', ...
          2^10, [2^35 -2^35], [0 1], 0);
    for i = [0 3 10]
        T = r(T, sprintf('c = 0 as exponent -126: p = -2^-150 - 2^-%d -> -2^-149', 152+i), ...
              0, -[2^-150, 2^-(152+i)], [0 1], -2^-149);
    end
    % Positive side: if c = 0 counts as exponent -126, the products are
    % aligned to that exponent and 2^-(152+i) survives (31 fractional bits,
    % grid 2^-157) only for i < 6; then the tie at 2^-150 rounds up.
    % If c = 0 were ignored, everything would be exact: 2^-149 for all i.
    for i = 0:8
        T = r(T, sprintf('c = 0 as exponent -126: p = 2^-150 + 2^-%d', 152+i), ...
              0, [2^-150, 2^-(152+i)], [0 1], ifelse(i < 6, 2^-149, 0));
    end
    % For a subnormal result the 31 fractional bits count from exponent -126,
    % so 2^-(154+j) survives only for j <= 3 (grid 2^-157).
    for j = 0:10
        T = r(T, sprintf('subnormal c = 2^-127-2^-140, p = 2^-140, 2^-150, 2^-%d', 154+j), ...
              2^-127 - 2^-140, [2^-140, 2^-150, 2^-(154+j)], 0:2, ...
              ifelse(j <= 3, 2^-127 + 2^-149, 2^-127));
    end
    % Subnormal-aware normalisation (Algorithm 1, steps 10-11): for a
    % subnormal result the 31 fractional bits count from exponent -126
    % (lowest kept bit 2^-157), not from the result's leading bit.
    % c = 2^-140 (subnormal), p1 = 2^-150 (half the fp32 subnormal step:
    % a tie), p2 = 2^-(157+k).
    %   Subnormal-aware: p2 survives only for k = 0 -> 2^-140 + 2^-149,
    %                    else the tie goes to even -> 2^-140.
    %   Normalising to the leading bit (exponent -140) would keep p2 up to
    %   k = 14 and always round up.
    %   Negative: RD moves the sum down, so the tie is broken for every k.
    for k = [0 1 2 3 8 14]
        T = r(T, sprintf('subnormal-aware RD: c = 2^-140, p = 2^-150, 2^-%d', 157+k), ...
              2^-140, [2^-150, 2^-(157+k)], [0 1], ifelse(k == 0, 2^-140 + 2^-149, 2^-140));
        T = r(T, sprintf('subnormal-aware RD: c = -2^-140, p = -2^-150, -2^-%d', 157+k), ...
              -2^-140, -[2^-150, 2^-(157+k)], [0 1], -(2^-140 + 2^-149));
    end
    T = check(T, gpu, f, 'product 2^64*2^64 = 2^128 -> Inf', ...
              dotab(gpu, f, K, 0, 0, 2^64, 2^64), Inf);
    T = check(T, gpu, f, 'product -2^64*2^64 -> -Inf', ...
              dotab(gpu, f, K, 0, 0, -2^64, 2^64), -Inf);
    T = check(T, gpu, f, '1.5*2^64 * 1.5*2^63 twice, opposite signs -> NaN', ...
              dotab(gpu, f, K, 0, [0 1], [1.5*2^64 1.5*2^64], [1.5*2^63 -1.5*2^63]), NaN);

    %% binary8 E5M2 FNUZ (Section 4.3.4): odd/even partial sums, N_FMA = 16
    f = 'fp8-e5m2';  K = 16;
    fprintf('\n=== %s %s (FNUZ) ===\n', gpu, f);
    r = @(T, name, c, p, idx, expected) check(T, gpu, f, name, ...
            dotp(gpu, f, K, c, idx, p), expected);

    % c = +-2^-(24+i), p1 = +-1 (odd index), p2 = +-2^-24 (even index)
    for i = [1:8, 10, 20, 50, 101]
        T = r(T, sprintf('c = 2^-%d, p1 = 1, p2 = 2^-24 -> 1', 24+i), ...
              2^-(24+i), [1 h], [0 1], 1);
        T = r(T, sprintf('c = -2^-%d, p1 = -1, p2 = -2^-24', 24+i), ...
              -2^-(24+i), [-1 -h], [0 1], ifelse(i == 1, -(1 + 2^-23), -1));
    end
    for i = [0:8, 10, 15, 20, 22]          % c = 2^-24 + 2^-(25+i) is fp32-exact only for i <= 22
        T = r(T, sprintf('c RD: c = 2^-24+2^-%d, p1 = 1 -> 1', 25+i), h + 2^-(25+i), 1, 0, 1);
        T = r(T, sprintf('c RD: c = -(2^-24+2^-%d), p1 = -1 -> -1-2^-23', 25+i), ...
              -(h + 2^-(25+i)), -1, 0, -1 - 2^-23);
    end
    T = r(T, 'c = 2^-24+2^-25, p1 = 1, p2 = 2^-25 -> 1', h + 2^-25, [1 2^-25], [0 1], 1);
    T = r(T, 'c = -(2^-24+2^-25), p1 = -1, p2 = -2^-25 -> -(1+2^-22)', ...
          -(h + 2^-25), [-1 -2^-25], [0 1], -(1 + 2^-22));
    % Permutations of (1, 0, y), y = 2^-24 + 2^-25, over p1, p2, p3 (c = 0).
    %   p2 is the only even-indexed product: if it is 0, d = +-1;
    %   otherwise d = 1 (positive) or -(1 + 2^-23) (negative).
    y = 2^-24 + 2^-25;
    P = perms([1 0 y]);
    for k = 1:size(P, 1)
        for sg = [1 -1]
            pv = sg * P(k, :);
            if P(k, 2) == 0
                expd = sg;
            elseif sg > 0
                expd = 1;
            else
                expd = -(1 + 2^-23);
            end
            T = r(T, sprintf('perm: %+d(p1, p2, p3) = %+d(%s)', sg, sg, ...
                  strjoin(arrayfun(@lbl, P(k, :), 'UniformOutput', false), ', ')), ...
                  0, pv, 0:2, expd);
        end
    end
    T = check(T, gpu, f, 'odd/even: c = 2^-20, p = 1, 32, 0, -32 -> 1', ...
              dotab(gpu, f, K, 2^-20, 0:3, [1 32 0 -32], [1 1 0 1]), 1);
end


%% -------------------------------------------------------------------
%  Helpers
%  -------------------------------------------------------------------

% d = c + sum p(k), products given by value (split into exact a*b)
function d = dotp(gpu, fmt, K, c, idx, p)
    d = dotab(gpu, fmt, K, c, idx, split_a(p), split_b(p));
end

% d = c + sum a(k)*b(k), nonzero only at the 0-based positions idx
function d = dotab(gpu, fmt, K, c, idx, aval, bval)
    a = zeros(1, K);  b = zeros(K, 1);
    a(idx + 1) = aval;
    b(idx + 1) = bval;
    bad = [a(:); b(:)];
    bad = bad(~representable(bad, fmt));
    if ~isempty(bad)
        fprintf('  ERROR [%s %s] input %.10g not representable\n', gpu, fmt, bad(1));
        d = [];
        return;
    end
    if ~isnan(c) && double(single(c)) ~= c
        fprintf('  ERROR [%s %s] c = %.17g is not an fp32 number\n', gpu, fmt, c);
        d = [];
        return;
    end
    d = [];
    try
        evalc('d = feval(gpu, 1, a, b, 1, c, fmt);');   % CDNA1/2/3; hide GEMM messages
    catch err
        fprintf('  ERROR [%s %s] %s\n', gpu, fmt, err.message);
    end
end

function a = split_a(p)
% Factors p = split_a(p) .* split_b(p): mantissa in a, exponent shared.
    a = p;
    nz = isfinite(p) & p ~= 0;
    e = floor(log2(abs(p(nz))));
    a(nz) = p(nz) ./ 2.^e .* 2.^ceil(e/2);
end

function b = split_b(p)
    b = ones(size(p));
    nz = isfinite(p) & p ~= 0;
    e = floor(log2(abs(p(nz))));
    b(nz) = 2.^(e - ceil(e/2));
end

function ok = representable(x, fmt)
% True where x is exact in the input format (AMD fp8 = FNUZ variants:
% no infinities, bias 8 / 16).
    switch fmt
        case 'fp16',     emin = -14;  p = 10;  xmax = 65504;               hasInf = true;
        case 'bf16',     emin = -126; p = 7;   xmax = (2 - 2^-7) * 2^127;  hasInf = true;
        case 'tf32',     emin = -126; p = 10;  xmax = (2 - 2^-10) * 2^127; hasInf = true;
        case 'fp8-e4m3', emin = -7;   p = 3;   xmax = 240;                 hasInf = false;
        case 'fp8-e5m2', emin = -15;  p = 2;   xmax = 57344;               hasInf = false;
        otherwise, error('test_AMD_MC:fmt', 'Unknown format %s', fmt);
    end
    ok = true(size(x));
    ok(isinf(x)) = hasInf;
    f = isfinite(x) & x ~= 0;
    e = max(floor(log2(abs(x(f)))), emin);
    q = 2.^(e - p);
    ok(f) = (abs(x(f)) <= xmax) & (x(f) ./ q == round(x(f) ./ q));
end

function T = check(T, gpu, fmt, name, got, expected)
    ok = isequaln(single(got), single(expected));
    if ok
        T.pass = T.pass + 1;
    else
        T.fail = T.fail + 1;
        if isempty(got), got = NaN; end
        fprintf('  FAIL [%s %s] %s: got %.10g (%s), expected %.10g\n', gpu, fmt, ...
                name, got, num2hex(single(got)), expected);
    end
end

function t = lbl(v)
% Short label for 0, 1 and 2^-24 + 2^-25 in test names.
    if v == 0, t = '0'; elseif v == 1, t = '1'; else, t = '2^-24+2^-25'; end
end

function y = ifelse(cond, a, b)
    if cond, y = a; else, y = b; end
end
