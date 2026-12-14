function [npass, nfail] = test_PVXMX(ref_file, n_random)
% TEST_PVXMX  Tests of the Ponte Vecchio XMX model (PVXMX.m).
%
%   [npass, nfail] = test_PVXMX
%   [npass, nfail] = test_PVXMX(ref_file, n_random)
%
% Part 1 runs the targeted tests that determined the model on the
% Intel Data Center GPU Max 1550, with the outcomes measured on the GPU.
% Part 2 (optional) compares PVXMX with reference results from the
% hardware-validated C++ emulator. ref_file has one dot product per line:
%   fmt K c a_1..a_K b_1..b_K d     (fp32 bit patterns in hex)
% n_random limits the number of lines used per format (default: all).
%
% Notation: u = 2^-23 (unit roundoff of fp32 is u/2), h = 2^-24 = u/2.
% One DPAS covers K = 16 (fp16, bf16) or K = 8 (tf32) products.

if nargin < 1, ref_file = ''; end
if nargin < 2, n_random = Inf; end

u = 2^-23;  h = 2^-24;  FLT_MAX = (2 - 2^-23) * 2^127;
T = struct('pass', 0, 'fail', 0);

%% ===================================================================
%  BF16 (K = 16 per DPAS)
%  ===================================================================
f = 'bf16';  K = 16;
fprintf('\n=== bf16 ===\n');

% 1. Products do not overflow
T = check(T, f, 'product overflow, same step', ...
          dot1(f, K, 0, [0 1], [2^70 -2^70], [2^70 2^70]), 0);
T = check(T, f, 'product overflow, different chains', ...
          dot1(f, K, 0, [0 2], [2^70 -2^70], [2^70 2^70]), NaN);

% 2. Special inputs
T = check(T, f, 'Inf*0',            dot1(f, K, 0, 0, Inf, 0), NaN);
T = check(T, f, 'NaN input',        dot1(f, K, 0, 0, NaN, 1), NaN);
T = check(T, f, 'c = +Inf',         dot1(f, K, Inf, 0, 1, 1), Inf);
T = check(T, f, 'c = -Inf',         dot1(f, K, -Inf, 0, 1, 1), -Inf);
T = check(T, f, 'Inf - Inf',        dot1(f, K, 0, [0 1], [Inf -Inf], [1 1]), NaN);
T = check(T, f, '1*1 - 1*1 = +0',   dot1(f, K, 0, [0 1], [1 -1], [1 1]), 0, true);
T = check(T, f, 'c = -0 gives +0',  dot1(f, K, -0, [], [], []), 0, true);

% 3. Rounding mode (RNE, ties to even)
T = check(T, f, '1 + 1.5u',      dot1(f, K, 1, 0, 1.5*u, 1), 1 + 2*u);
T = check(T, f, '-(1 + 1.5u)',   dot1(f, K, -1, 0, -1.5*u, 1), -(1 + 2*u));
T = check(T, f, 'tie 1 + h',     dot1(f, K, 1, 0, h, 1), 1);
T = check(T, f, 'tie -(1 + h)',  dot1(f, K, -1, 0, -h, 1), -1);

% 4. Subnormals: bf16 inputs, c and results are flushed
T = check(T, f, 'subnormal input 2^-127', ...
          dot1(f, K, 0, 0, 2^-127, 2^126), 0);
T = check(T, f, 'subnormal c, no products', dot1(f, K, 2^-127, [], [], []), 0);
T = check(T, f, 'subnormal c + 2^-126', ...
          dot1(f, K, 2^-127, 0, 2^-63, 2^-63), 2^-126);
T = check(T, f, 'subnormal result 2^-130', ...
          dot1(f, K, 0, 0, 2^-65, 2^-65), 0);
T = check(T, f, 'tiny product kept: 2^-126 + 2^-130', ...
          dot1(f, K, 2^-126, 0, 2^-65, 2^-65), 2^-126 + 2^-130);

% 4b. Zero accumulator is ignored when E_max is chosen.
%     p_0 = 1.125*2^-126 (e_a + e_b = -127), p_1 = 2^-150 + 2^-154.
%     Ignored: E_max = -127, grid 2^-154, p_1 exact -> rounds up.
%     Exponent -126: grid 2^-153, 2^-154 bit dropped -> tie, to even.
zz_a = [1.5*2^-63, 1.0625*2^-75];  zz_b = [1.5*2^-64, 2^-75];
zz_d = 1.125*2^-126 + 2^-149;
T = check(T, f, 'c = +0 ignored (chain X)', dot1(f, K,  0, [0 1], zz_a, zz_b), zz_d);
T = check(T, f, 'c = -0 ignored (chain X)', dot1(f, K, -0, [0 1], zz_a, zz_b), zz_d);
T = check(T, f, 'zero start of chain Y ignored, c = +0', dot1(f, K,  0, [2 3], zz_a, zz_b), zz_d);
T = check(T, f, 'zero start of chain Y ignored, c = -0', dot1(f, K, -0, [2 3], zz_a, zz_b), zz_d);
T = check(T, f, 'control: c = 2^-126 sets E_max = -126', ...
          dot1(f, K, 2^-126, [0 1], [2^-63, 1.0625*2^-75], [2^-64, 2^-75]), 1.5*2^-126);

% 5. Three terms in one step, two products per step
P3 = perms([1 h h]);
for r = 1:size(P3, 1)
    T = check(T, f, sprintf('permute 1,h,h (%d)', r), ...
              dot1(f, K, P3(r,1), [0 1], P3(r,2:3), [1 1]), 1 + u);
end
for i = 1:K-1
    T = check(T, f, sprintf('c = 1, h at 0 and %d', i), ...
              dot1(f, K, 1, [0 i], [h h], [1 1]), ifelse(i == 1, 1 + u, 1));
end

% 6. Extra alignment bits: grid 2^(Emax-27); negative probe never lost
for i = 1:8
    T = check(T, f, sprintf('probe h*2^-%d', i), ...
              dot1(f, K, 1, [0 1], [h h], [1 2^-i]), ifelse(i <= 3, 1 + u, 1));
end
for i = [1 4 8 30 100 126 127]
    T = check(T, f, sprintf('negative probe -h*2^-%d', i), ...
              dot1(f, K, -1, [0 1], [-h -h], [1 2^-i]), ifelse(i <= 126, -(1 + u), -1));
end

% 7. Bits below the grid: each term rounded down, no sticky bit
for i = [1 2 4 20 126 127]
    T = check(T, f, sprintf('c = h + 2^-27, p1 = -2^(-27-%d)', i), ...
              dot1(f, K, h + 2^-27, [0 1], [1 -2^-27], [1 2^-i]), ifelse(i <= 126, 1, 1 + u));
end
T = check(T, f, 'no sticky: c = h + 2^-28, p1 = 2^-28', ...
          dot1(f, K, h + 2^-28, [0 1], [1 2^-28], [1 1]), 1);

% 8. Products are not normalised (alignment uses e_a + e_b)
for i = 1:5
    T = check(T, f, sprintf('1.5*1.5 with probe h*2^-%d', i), ...
              dot1(f, K, u, [0 1], [1.5 h], [1.5 2^-i]), ifelse(i <= 3, 2.25 + 2*u, 2.25));
    T = check(T, f, sprintf('2.25*1 with probe h*2^-%d', i), ...
              dot1(f, K, u, [0 1], [2.25 h], [1 2^-i]), ifelse(i <= 2, 2.25 + 2*u, 2.25));
end

% 9. Overflow of the result
T = check(T, f, '2^127 + 2^127', dot1(f, K, 2^127, 0, 2^127, 1), Inf);
T = check(T, f, 'FLT_MAX + 2^103 (tie, rounds up)', ...
          dot1(f, K, FLT_MAX, 0, 2^103, 1), Inf);
T = check(T, f, 'FLT_MAX + 2^102', dot1(f, K, FLT_MAX, 0, 2^102, 1), FLT_MAX);

% 10. Steps and chains
for l = 0:K-2
    T = check(T, f, sprintf('c = 1, h at %d and %d', l, l+1), ...
              dot1(f, K, 1, [l l+1], [h h], [1 1]), ifelse(mod(l, 2) == 0, 1 + u, 1));
end
for l = 0:2:K-2
    T = check(T, f, sprintf('c = h, p_%d = 1, p_%d = h', l, l+1), ...
              dot1(f, K, h, [l l+1], [1 h], [1 1]), ifelse(mod(l, 4) == 0, 1 + u, 1));
end
T = check(T, f, 'chain X forward: h, h, then 1', ...
          dot1(f, K, 0, [0 4 8], [h h 1], [1 1 1]), 1 + u);
T = check(T, f, 'chain Y forward: h, h, then 1', ...
          dot1(f, K, 0, [2 6 10], [h h 1], [1 1 1]), 1 + u);
T = check(T, f, 'chain X backward: 1, then h, h', ...
          dot1(f, K, 0, [0 4 8], [1 h h], [1 1 1]), 1);
T = check(T, f, 'join: X = 1 (c), Y = h + 2^-30', ...
          dot1(f, K, 1, [2 3], [h 2^-30], [1 1]), 1 + u);
T = check(T, f, 'join: X = 1 (p_4), Y = h + 2^-30', ...
          dot1(f, K, 0, [4 2 3], [1 h 2^-30], [1 1 1]), 1 + u);
T = check(T, f, 'join swapped: X = h + 2^-30, Y = 1', ...
          dot1(f, K, 0, [0 1 2], [h 2^-30 1], [1 1 1]), 1 + u);

% 11. Cancellation
for i = [26 27 28 30]
    T = check(T, f, sprintf('1 - 1 + 2^-%d', i), ...
              dot1(f, K, 1, [0 1], [-1 2^-i], [1 1]), ifelse(i <= 27, 2^-i, 0));
    T = check(T, f, sprintf('1 - 1 - 2^-%d', i), ...
              dot1(f, K, 1, [0 1], [-1 -2^-i], [1 1]), ifelse(i <= 27, -2^-i, -2^-27));
end
T = check(T, f, 'cancellation across chains: -1, -2^-30 in Y', ...
          dot1(f, K, 1, [2 3], [-1 -2^-30], [1 1]), 0);
T = check(T, f, 'cancellation in X: -1, -2^-30 with c', ...
          dot1(f, K, 1, [0 1], [-1 -2^-30], [1 1]), -2^-27);

% 12. Two DPAS (K = 32): c enters the second DPAS through chain X
T = check(T, f, 'K = 32: c = h, p_16 = 1, p_17 = h', ...
          dot1(f, 32, h, [16 17], [1 h], [1 1]), 1 + u);
T = check(T, f, 'K = 32: c = h, p_18 = 1, p_19 = h', ...
          dot1(f, 32, h, [18 19], [1 h], [1 1]), 1);

%% ===================================================================
%  FP16 (K = 16 per DPAS): same model, subnormal inputs are kept
%  ===================================================================
f = 'fp16';  K = 16;
fprintf('\n=== fp16 ===\n');

T = check(T, f, 'subnormal input 2^-15 * 1', dot1(f, K, 0, 0, 2^-15, 1), 2^-15);
T = check(T, f, 'subnormal inputs 2^-20 * 2^-20', ...
          dot1(f, K, 0, 0, 2^-20, 2^-20), 2^-40);
T = check(T, f, 'subnormal input 2^-24 * 4', dot1(f, K, 0, 0, 2^-24, 4), 2^-22);
T = check(T, f, 'subnormal c, no products', dot1(f, K, 2^-127, [], [], []), 0);
T = check(T, f, 'tie 1 + h (RNE)', dot1(f, K, 1, 0, h, 1), 1);
T = check(T, f, 'largest products cancel exactly', ...
          dot1(f, K, 0, [0 1], [65504 -65504], [65504 65504]), 0);
for l = 0:2:K-2
    T = check(T, f, sprintf('c = h, p_%d = 1, p_%d = h', l, l+1), ...
              dot1(f, K, h, [l l+1], [1 h], [1 1]), ifelse(mod(l, 4) == 0, 1 + u, 1));
end
for i = 1:6
    T = check(T, f, sprintf('probe h*2^-%d', i), ...
              dot1(f, K, 1, [0 1], [h 2^-i], [1 h]), ifelse(i <= 3, 1 + u, 1));
end
T = check(T, f, 'join: X = 1 (c), Y = h + 2^-30', ...
          dot1(f, K, 1, [2 3], [h 2^-15], [1 2^-15]), 1 + u);

%% ===================================================================
%  TF32 (K = 8 per DPAS): one product per step, X = even k, Y = odd k
%  ===================================================================
f = 'tf32';  K = 8;
fprintf('\n=== tf32 ===\n');

if exist('cpfloat', 'file')
    % Inputs are converted to tf32 by truncation (only with CPFloat)
    tu = 2^-10;
    T = check(T, f, 'input 1 + 0.75 ulp truncated', dot1(f, K, 0, 0, 1 + 0.75*tu, 1), 1);
    T = check(T, f, 'input 1 + 1.5 ulp truncated',  dot1(f, K, 0, 0, 1 + 1.5*tu, 1), 1 + tu);
    T = check(T, f, 'input -(1 + 0.75 ulp)',        dot1(f, K, 0, 0, -(1 + 0.75*tu), 1), -1);
else
    fprintf('  (skipped: tf32 input truncation needs CPFloat)\n');
end
T = check(T, f, 'tie 1 + h (RNE)', dot1(f, K, 1, 0, h, 1), 1);
T = check(T, f, 'product overflow cancelled by c (Test 1F)', ...
          dot1(f, K, -2^127, 0, 2^64, 2^64), 2^127);
T = check(T, f, 'product overflow, different chains', ...
          dot1(f, K, 0, [0 1], [2^70 -2^70], [2^70 2^70]), NaN);
for l = 0:K-2
    T = check(T, f, sprintf('c = 1, h at %d and %d', l, l+1), ...
              dot1(f, K, 1, [l l+1], [h h], [1 1]), 1);
end
for i = 0:K-1
    for j = i+1:K-1
        T = check(T, f, sprintf('c = 1, h at %d and %d (chain map)', i, j), ...
                  dot1(f, K, 1, [i j], [h h], [1 1]), ...
                  ifelse(mod(i, 2) == 1 && mod(j, 2) == 1, 1 + u, 1));
    end
end
for l = 0:K-1
    T = check(T, f, sprintf('c = h + 2^-30, p_%d = 1', l), ...
              dot1(f, K, h + 2^-30, l, 1, 1), ifelse(mod(l, 2) == 0, 1, 1 + u));
end
for i = 1:6
    T = check(T, f, sprintf('grid: c = h(1 + 2^-%d), p_0 = 1', i), ...
              dot1(f, K, h*(1 + 2^-i), 0, 1, 1), ifelse(i <= 3, 1 + u, 1));
end
for i = [26 28 30 40]
    T = check(T, f, sprintf('1 - 1 + 2^-%d (small term in Y)', i), ...
              dot1(f, K, 1, [0 1], [-1 2^-i], [1 1]), 2^-i);
    T = check(T, f, sprintf('1 - 1 - 2^-%d (small term in X)', i), ...
              dot1(f, K, 1, [0 2], [-1 -2^-i], [1 1]), -2^-i);
end
T = check(T, f, 'K = 32: stagnation, h at every even k', ...
          dot1(f, 32, 1, 0:2:30, h*ones(1, 16), ones(1, 16)), 1);
T = check(T, f, 'K = 32: stagnation, h at every k', ...
          dot1(f, 32, 1, 0:31, h*ones(1, 32), ones(1, 32)), 1 + 2^-20);

%% ===================================================================
%  Random comparison with the C++ emulator
%  ===================================================================
if ~isempty(ref_file)
    fprintf('\n=== random comparison with %s ===\n', ref_file);
    T = random_check(T, ref_file, n_random);
end

fprintf('\n%d passed, %d failed\n', T.pass, T.fail);
npass = T.pass;  nfail = T.fail;
end


%% -------------------------------------------------------------------
%  Helpers
%  -------------------------------------------------------------------

% d = c + sum a(k)*b(k), with nonzero a, b only at the 0-based positions idx
function d = dot1(fmt, K, c, idx, aval, bval)
    a = zeros(1, K);  b = ones(K, 1);
    a(idx + 1) = aval;
    b(idx + 1) = bval;
    evalc('d = PVXMX(1, a, b, 1, c, fmt);');   % evalc hides GEMM messages
end

function T = check(T, fmt, name, got, expected, plus_zero)
    if nargin < 6, plus_zero = false; end
    ok = isequaln(single(got), single(expected));
    if ok && plus_zero
        ok = (1/got > 0);                       % result must be +0
    end
    if ok
        T.pass = T.pass + 1;
    else
        T.fail = T.fail + 1;
        fprintf('  FAIL [%s] %s: got %.10g (%s), expected %.10g\n', fmt, name, ...
                got, num2hex(single(got)), expected);
    end
end

function y = ifelse(cond, a, b)
    if cond, y = a; else, y = b; end
end

function T = random_check(T, ref_file, n_random)
    fid = fopen(ref_file);
    if fid < 0
        fprintf('  cannot open %s\n', ref_file);
        return
    end
    h2s = @(x) double(typecast(uint32(hex2dec(x)), 'single'));
    count = struct('bf16', 0, 'fp16', 0, 'tf32', 0);
    bad   = count;
    while true
        line = fgetl(fid);
        if ~ischar(line), break; end
        t = strsplit(strtrim(line));
        fmt = t{1};
        if count.(fmt) >= n_random, continue; end
        K = str2double(t{2});
        c = h2s(t{3});
        a = cellfun(h2s, t(4:3+K));
        b = cellfun(h2s, t(4+K:3+2*K));
        dref = h2s(t{end});
        evalc('d = PVXMX(1, a, b(:), 1, c, fmt);');
        count.(fmt) = count.(fmt) + 1;
        if isequaln(single(d), single(dref)) || (d == 0 && dref == 0)
            T.pass = T.pass + 1;
        else
            T.fail = T.fail + 1;
            bad.(fmt) = bad.(fmt) + 1;
            if bad.(fmt) <= 5
                fprintf('  FAIL [%s] random line: got %s, expected %s\n', fmt, ...
                        num2hex(single(d)), num2hex(single(dref)));
            end
        end
    end
    fclose(fid);
    for f = {'bf16', 'fp16', 'tf32'}
        fprintf('  %s: %d dot products, %d mismatches\n', f{1}, count.(f{1}), bad.(f{1}));
    end
end
