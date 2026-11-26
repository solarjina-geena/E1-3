"""Mini NPU 시뮬레이터.

MAC(Multiply-Accumulate) 연산을 반복문으로 직접 구현하여
Cross(십자가) / X 패턴을 판별하는 콘솔 애플리케이션.

- 모드 1: 3x3 필터 A, B와 패턴을 콘솔로 입력받아 판정
- 모드 2: data.json의 필터(5x5, 13x13, 25x25)와 패턴을 일괄 판정

표준 라이브러리(json, math, os, re, sys, time)만 사용한다.
"""

import json
import math
import os
import re
import sys
import time

# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------
EPSILON = 1e-9                 # 동점 판정 허용오차
REPEAT = 10                    # 성능 측정 반복 횟수
BENCH_SIZES = (3, 5, 13, 25)   # 성능 분석 대상 크기
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.json")

LABEL_CROSS = "Cross"
LABEL_X = "X"
UNDECIDED = "UNDECIDED"

# 원본 라벨 -> 표준 라벨 (소문자/공백 제거 후 조회)
LABEL_MAP = {
    "+": LABEL_CROSS,
    "cross": LABEL_CROSS,
    "x": LABEL_X,
}

PATTERN_KEY_RE = re.compile(r"^size_(\d+)_(\d+)$")
FILTER_KEY_RE = re.compile(r"^size_(\d+)$")

LINE = "#" + "-" * 39


# ---------------------------------------------------------------------------
# 4.1 데이터 구조: n x n 2차원 배열
# ---------------------------------------------------------------------------
def create_matrix(n, fill=0.0):
    """n x n 크기의 2차원 배열을 만든다."""
    return [[fill for _ in range(n)] for _ in range(n)]


def set_value(matrix, row, col, value):
    """특정 위치(row, col)에 값을 저장한다."""
    matrix[row][col] = value


def get_value(matrix, row, col):
    """특정 위치(row, col)의 값을 읽어온다."""
    return matrix[row][col]


def matrix_size(matrix):
    """정사각 행렬이면 n을, 아니면 None을 반환한다."""
    if not isinstance(matrix, list) or len(matrix) == 0:
        return None
    n = len(matrix)
    for row in matrix:
        if not isinstance(row, list) or len(row) != n:
            return None
    return n


def describe_shape(raw):
    """오류 메시지용: 배열의 실제 모양을 사람이 읽을 수 있게 설명한다."""
    if not isinstance(raw, list):
        return "배열이 아닌 {} 값".format(type(raw).__name__)
    if len(raw) == 0:
        return "빈 배열"
    lengths = [len(r) if isinstance(r, list) else None for r in raw]
    if None in lengths:
        return "{}번째 행이 배열이 아님".format(lengths.index(None) + 1)
    if len(set(lengths)) == 1:
        return "{}행×{}열".format(len(raw), lengths[0])
    return "{}행, 행 길이 제각각 {}".format(len(raw), sorted(set(lengths)))


def to_float_matrix(raw):
    """JSON에서 읽은 2차원 배열을 검증하고 float 행렬로 변환한다.

    정사각형이 아니거나 숫자가 아닌 값이 있으면 ValueError를 발생시킨다.
    """
    n = matrix_size(raw)
    if n is None:
        raise ValueError("정사각 2차원 배열이 아닙니다 ({})".format(describe_shape(raw)))
    result = create_matrix(n)
    for i in range(n):
        for j in range(n):
            v = raw[i][j]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("숫자가 아닌 값 포함 ({}, {}): {!r}".format(i, j, v))
            try:
                fv = float(v)
            except OverflowError:
                raise ValueError("float 범위를 넘는 값 ({}, {})".format(i, j))
            if not math.isfinite(fv):
                raise ValueError("유한한 숫자가 아님 ({}, {}): {!r}".format(i, j, v))
            set_value(result, i, j, fv)
    return result


# ---------------------------------------------------------------------------
# 4.4 라벨 정규화
# ---------------------------------------------------------------------------
def normalize_label(raw):
    """원본 라벨('+', 'x', 'cross', 'Cross', 'X' ...)을 표준 라벨로 변환한다.

    알 수 없는 라벨이면 None을 반환한다.
    """
    if not isinstance(raw, str):
        return None
    return LABEL_MAP.get(raw.strip().lower())


# ---------------------------------------------------------------------------
# 4.5 MAC 연산 (반복문 직접 구현)
# ---------------------------------------------------------------------------
def mac(pattern, filt):
    """2차원 패턴과 필터의 위치별 곱을 모두 더한 점수를 반환한다."""
    n = len(pattern)
    total = 0.0
    for i in range(n):
        p_row = pattern[i]
        f_row = filt[i]
        for j in range(n):
            total += p_row[j] * f_row[j]
    return total


def flatten(matrix):
    """보너스 5.1: 2차원 배열을 길이 N^2의 1차원 배열로 변환한다."""
    flat = []
    for row in matrix:
        for v in row:
            flat.append(v)
    return flat


def mac_flat(pattern_flat, filter_flat):
    """보너스 5.1: 1차원 배열 기반 MAC 연산."""
    total = 0.0
    for k in range(len(pattern_flat)):
        total += pattern_flat[k] * filter_flat[k]
    return total


# ---------------------------------------------------------------------------
# 4.6 점수 비교 정책 (epsilon)
# ---------------------------------------------------------------------------
def compare_scores(score_a, score_b, eps=EPSILON):
    """A가 크면 'A', B가 크면 'B', |A-B| < eps 이면 None(동점)."""
    if not (math.isfinite(score_a) and math.isfinite(score_b)):
        return None  # inf/nan은 크기 비교가 무의미
    if abs(score_a - score_b) < eps:
        return None
    return "A" if score_a > score_b else "B"


# ---------------------------------------------------------------------------
# 보너스 5.2: 패턴 생성기
# ---------------------------------------------------------------------------
def generate_cross(n):
    """N x N 십자가 패턴. 짝수 N이면 가운데 두 줄을 사용한다."""
    m = create_matrix(n)
    centers = {n // 2} if n % 2 == 1 else {n // 2 - 1, n // 2}
    for i in range(n):
        for j in range(n):
            if i in centers or j in centers:
                set_value(m, i, j, 1.0)
    return m


def generate_x(n):
    """N x N X 패턴 (두 대각선)."""
    m = create_matrix(n)
    for i in range(n):
        set_value(m, i, i, 1.0)
        set_value(m, i, n - 1 - i, 1.0)
    return m


# ---------------------------------------------------------------------------
# 4.8 성능 분석
# ---------------------------------------------------------------------------
def time_ms(func, *args, repeat=REPEAT):
    """func(*args)를 repeat번 호출하여 평균 시간(ms)을 반환한다.

    I/O를 제외하고 연산 함수 호출 구간만 측정한다.
    """
    total = 0.0
    for _ in range(repeat):
        start = time.perf_counter()
        func(*args)
        total += time.perf_counter() - start
    return total / repeat * 1000.0


def benchmark(sizes=BENCH_SIZES, repeat=REPEAT, samples=None):
    """크기별 평균 MAC 시간(2D / 1D)을 측정한다.

    samples: {n: (pattern, filter)} — 주어지지 않은 크기는 생성기로 만든다.
    """
    samples = samples or {}
    rows = []
    for n in sizes:
        if n in samples:
            pattern, filt = samples[n]
        else:
            pattern, filt = generate_cross(n), generate_x(n)
        # 워밍업 1회 (첫 호출 오버헤드 제거)
        mac(pattern, filt)
        t2d = time_ms(mac, pattern, filt, repeat=repeat)
        pf, ff = flatten(pattern), flatten(filt)
        mac_flat(pf, ff)
        t1d = time_ms(mac_flat, pf, ff, repeat=repeat)
        rows.append((n, t2d, t1d, n * n))
    return rows


NOISE_PCT = 5.0    # 이 범위(±%) 안의 개선율은 측정 잡음으로 간주
BAR_PCT = 2.0      # 막대 한 칸 = 2%p


def improvement_pct(t2d, t1d):
    """2D 대비 1D가 줄인 시간의 비율(%). 양수 = 1D가 빠름."""
    if t2d <= 0:
        return 0.0
    return (t2d - t1d) / t2d * 100.0


def speedup(t2d, t1d):
    """1D가 2D보다 몇 배 빠른지. 1.0 = 같음."""
    if t1d <= 0:
        return float("inf")
    return t2d / t1d


def improvement_bar(pct):
    """개선율을 막대로 표현한다. 1D가 느리면 '░'로 표시."""
    blocks = int(round(abs(pct) / BAR_PCT))
    return ("█" if pct >= 0 else "░") * blocks


def verdict(pct):
    if abs(pct) < NOISE_PCT:
        return "비슷함(잡음 범위)"
    return "1D가 빠름" if pct > 0 else "1D가 느림"


def print_benchmark(rows, repeat=REPEAT):
    # 1) 숫자 표: 2D / 1D 시간과 개선율, 속도 배수
    print("크기     2D(ms)     1D(ms)     연산 횟수   개선율    속도")
    print("-" * 64)
    for n, t2d, t1d, ops in rows:
        size = "{}×{}".format(n, n)
        pct = improvement_pct(t2d, t1d)
        print("{:<8} {:<10.5f} {:<10.5f} {:<11} {:>+6.1f}%   {:.2f}배".format(
            size, t2d, t1d, ops, pct, speedup(t2d, t1d)))
    print("(평균/{}회 반복, 2D 리스트 MAC vs 1D 평탄화 MAC)".format(repeat))
    print("개선율 = (2D 시간 - 1D 시간) / 2D 시간 × 100")
    print("속도   = 2D 시간 / 1D 시간  (2.00배 = 1D가 절반 시간에 끝남)")

    # 2) 막대그래프: 크기별 개선율을 한눈에 비교
    print()
    print("[개선율 막대]  █ 1칸 = {:.0f}%p,  ░ = 1D가 더 느림".format(BAR_PCT))
    for n, t2d, t1d, ops in rows:
        size = "{}×{}".format(n, n)
        pct = improvement_pct(t2d, t1d)
        print("{:<8} {:<26} {:>+6.1f}%  {}".format(
            size, improvement_bar(pct), pct, verdict(pct)))
    print("(±{:.0f}% 이내는 측정 잡음 수준이라 '비슷함'으로 표시)".format(NOISE_PCT))


# ---------------------------------------------------------------------------
# 출력 도우미
# ---------------------------------------------------------------------------
def section(title):
    print()
    print(LINE)
    print("# " + title)
    print(LINE)


def fmt_score(score):
    """부동소수점 오차가 보이도록 repr 기반으로 출력한다."""
    return repr(score)


# ---------------------------------------------------------------------------
# 모드 1: 사용자 입력 (3x3)
# ---------------------------------------------------------------------------
def read_line(prompt=""):
    try:
        return input(prompt)
    except EOFError:
        print("\n입력이 종료되어 프로그램을 끝냅니다.")
        sys.exit(0)


def read_matrix(name, n=3):
    """n줄을 공백 구분으로 입력받는다. 오류 시 전체 재입력을 유도한다."""
    while True:
        print("{} ({}줄 입력, 공백 구분)".format(name, n))
        matrix = create_matrix(n)
        ok = True
        for i in range(n):
            tokens = read_line().split()
            if len(tokens) != n:
                print("입력 형식 오류: 각 줄에 {}개의 숫자를 공백으로 구분해 입력하세요. "
                      "({}번째 줄에 {}개 입력됨)".format(n, i + 1, len(tokens)))
                ok = False
                break
            try:
                for j, tok in enumerate(tokens):
                    set_value(matrix, i, j, parse_number(tok))
            except ValueError:
                print("입력 형식 오류: 숫자가 아닌 값이 있습니다 ({}번째 줄: {!r}). "
                      "유한한 숫자만 입력하세요 (nan, inf 불가).".format(i + 1, " ".join(tokens)))
                ok = False
                break
        if ok:
            return matrix
        print("{}를 처음부터 다시 입력하세요.\n".format(name))


def parse_number(token):
    """문자열을 유한한 float로 변환한다. 'nan', 'inf' 등은 ValueError.

    float()는 'nan', 'inf', 'infinity'도 받아들이지만, 이런 값이 들어가면
    MAC 점수가 nan/inf가 되어 비교 결과가 무의미해지므로 거부한다.
    """
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("유한한 숫자가 아님: {!r}".format(token))
    return value


def print_matrix(matrix):
    for row in matrix:
        print("  " + " ".join("{:g}".format(v) for v in row))


def run_user_mode():
    n = 3
    section("[1] 필터 입력")
    filter_a = read_matrix("필터 A", n)
    print()
    filter_b = read_matrix("필터 B", n)
    print("\n✓ 필터 저장 완료")
    print("필터 A:")
    print_matrix(filter_a)
    print("필터 B:")
    print_matrix(filter_b)

    section("[2] 패턴 입력")
    pattern = read_matrix("패턴", n)

    score_a = mac(pattern, filter_a)
    score_b = mac(pattern, filter_b)
    elapsed = (time_ms(mac, pattern, filter_a) + time_ms(mac, pattern, filter_b))
    winner = compare_scores(score_a, score_b)

    section("[3] MAC 결과" + (" (판정 불가)" if winner is None else ""))
    print("A 점수: {}".format(fmt_score(score_a)))
    print("B 점수: {}".format(fmt_score(score_b)))
    print("연산 시간(평균/{}회, A+B): {:.5f} ms".format(REPEAT, elapsed))
    if not (math.isfinite(score_a) and math.isfinite(score_b)):
        print("판정: 판정 불가 (점수 오버플로: 입력 값이 너무 큼)")
    elif winner is None:
        print("판정: 판정 불가 (|A-B| < {:g})".format(EPSILON))
    else:
        print("판정: {}".format(winner))

    section("[4] 성능 분석 (3×3, 평균/{}회)".format(REPEAT))
    print_benchmark(benchmark(sizes=(3,), samples={3: (pattern, filter_a)}))


# ---------------------------------------------------------------------------
# 모드 2: data.json 분석
# ---------------------------------------------------------------------------
def load_json(path):
    """JSON 파일을 읽는다. 실패하면 (None, 오류메시지)."""
    try:
        with open(path, "r", encoding="utf-8-sig") as f:  # BOM 유무 모두 허용
            return json.load(f), None
    except FileNotFoundError:
        return None, "파일을 찾을 수 없습니다: {}".format(path)
    except json.JSONDecodeError as e:
        return None, "JSON 파싱 오류: {}".format(e)
    except UnicodeDecodeError:
        return None, "인코딩 오류: UTF-8 형식의 파일이 아닙니다 (CP949 등으로 저장되었는지 확인)"
    except OSError as e:
        return None, "파일 읽기 오류: {}".format(e)


def load_filters(raw_filters):
    """filters 섹션을 읽어 {N: {'Cross': m, 'X': m}} 형태로 반환한다.

    필터 키(cross / x)는 표준 라벨로 정규화한다.
    문제가 있는 필터는 건너뛰고 오류를 기록한다.
    """
    filters = {}
    errors = {}
    if not isinstance(raw_filters, dict):
        print("✗ 'filters' 키가 없거나 객체가 아닙니다")
        return filters, errors

    for key in sorted(raw_filters, key=_size_sort_key):
        m = FILTER_KEY_RE.match(key)
        if not m:
            print("✗ {}: 필터 키 형식 오류 (size_N 형태가 아님) - 건너뜀".format(key))
            continue
        n = int(m.group(1))
        entry = raw_filters[key]
        if not isinstance(entry, dict):
            errors[n] = "{} 필터가 객체가 아닙니다".format(key)
            print("✗ {}: {}".format(key, errors[n]))
            continue

        loaded = {}
        problem = None
        for raw_label, raw_matrix in entry.items():
            label = normalize_label(raw_label)
            if label is None:
                problem = "알 수 없는 필터 라벨 '{}'".format(raw_label)
                break
            try:
                matrix = to_float_matrix(raw_matrix)
            except ValueError as e:
                problem = "{} 필터 데이터 오류: {}".format(label, e)
                break
            if len(matrix) != n:
                problem = "{} 필터 크기 불일치 (키 N={}, 실제 {}×{})".format(
                    label, n, len(matrix), len(matrix))
                break
            loaded[label] = matrix

        if problem is None:
            missing = [lb for lb in (LABEL_CROSS, LABEL_X) if lb not in loaded]
            if missing:
                problem = "필터 누락: {}".format(", ".join(missing))

        if problem:
            errors[n] = "{} 필터 로드 실패 - {}".format(key, problem)
            print("✗ {:<7} {}".format(key, problem))
        else:
            filters[n] = loaded
            print("✓ {:<7} 필터 로드 완료 (Cross, X)".format(key))
    return filters, errors


def _size_sort_key(key):
    nums = re.findall(r"\d+", key)
    return tuple(int(x) for x in nums) if nums else (float("inf"),)


def analyze_pattern(key, entry, filters, filter_errors):
    """하나의 패턴 케이스를 분석한다.

    반환: dict(key, cross, x, verdict, expected, passed, reason)
    어떤 오류가 나도 예외를 던지지 않고 FAIL 결과로 반환한다.
    """
    result = {"key": key, "cross": None, "x": None, "verdict": None,
              "expected": None, "passed": False, "reason": ""}

    m = PATTERN_KEY_RE.match(key)
    if not m:
        result["reason"] = "패턴 키 형식 오류 (size_N_idx 형태가 아님)"
        return result
    n = int(m.group(1))

    if not isinstance(entry, dict):
        result["reason"] = "패턴 항목이 객체가 아님"
        return result

    # expected 라벨 정규화
    if "expected" not in entry:
        result["reason"] = "expected 키 누락"
        return result
    raw_expected = entry["expected"]
    expected = normalize_label(raw_expected)
    result["expected"] = expected if expected else repr(raw_expected)
    if expected is None:
        result["reason"] = "expected 라벨 오류 ({!r})".format(raw_expected)
        return result

    # 필터 선택
    if n not in filters:
        result["reason"] = filter_errors.get(n, "size_{} 필터가 없음".format(n))
        return result
    filt = filters[n]

    # 입력 검증
    if "input" not in entry:
        result["reason"] = "input 키 누락"
        return result
    try:
        pattern = to_float_matrix(entry["input"])
    except ValueError as e:
        result["reason"] = "input 데이터 오류: {}".format(e)
        return result
    if len(pattern) != n:
        result["reason"] = "크기 불일치 (키 N={}, 패턴 {}×{}, 필터 {}×{})".format(
            n, len(pattern), len(pattern), n, n)
        return result

    # MAC + 판정
    score_cross = mac(pattern, filt[LABEL_CROSS])
    score_x = mac(pattern, filt[LABEL_X])
    result["cross"], result["x"] = score_cross, score_x
    if not (math.isfinite(score_cross) and math.isfinite(score_x)):
        result["reason"] = "점수 오버플로 (Cross={}, X={}): 입력/필터 값이 너무 커서 비교 불가".format(
            score_cross, score_x)
        return result
    winner = compare_scores(score_cross, score_x)
    verdict = {None: UNDECIDED, "A": LABEL_CROSS, "B": LABEL_X}[winner]
    result["verdict"] = verdict

    if verdict == expected:
        result["passed"] = True
    elif verdict == UNDECIDED:
        result["reason"] = "동점(UNDECIDED) 처리 규칙에 따라 FAIL (|Cross-X| < {:g})".format(EPSILON)
    else:
        result["reason"] = "판정 불일치 (판정 {}, expected {})".format(verdict, expected)
    return result


def run_json_mode(path=DATA_FILE):
    data, err = load_json(path)
    if err:
        print("\n✗ " + err)
        return
    if not isinstance(data, dict):
        print("\n✗ data.json 최상위 구조가 객체가 아닙니다")
        return

    section("[1] 필터 로드")
    filters, filter_errors = load_filters(data.get("filters"))

    section("[2] 패턴 분석 (라벨 정규화 적용)")
    raw_patterns = data.get("patterns")
    if not isinstance(raw_patterns, dict):
        print("✗ 'patterns' 키가 없거나 객체가 아닙니다")
        raw_patterns = {}

    results = []
    samples = {}
    for key in sorted(raw_patterns, key=_size_sort_key):
        try:
            r = analyze_pattern(key, raw_patterns[key], filters, filter_errors)
        except Exception as e:  # 마지막 안전망: 어떤 케이스도 프로그램을 멈추지 않게
            r = {"key": key, "cross": None, "x": None, "verdict": None,
                 "expected": None, "passed": False,
                 "reason": "예기치 못한 오류: {}".format(e)}
        results.append(r)

        print("--- {} ---".format(key))
        if r["verdict"] is None:
            print("FAIL ({})".format(r["reason"]))
            continue
        print("Cross 점수: {}".format(fmt_score(r["cross"])))
        print("X 점수: {}".format(fmt_score(r["x"])))
        status = "PASS" if r["passed"] else "FAIL"
        extra = " (동점 규칙)" if r["verdict"] == UNDECIDED else ""
        print("판정: {} | expected: {} | {}{}".format(
            r["verdict"], r["expected"], status, extra))

        # 성능 분석용 실제 데이터 샘플 (크기별 첫 번째 정상 케이스)
        n = int(PATTERN_KEY_RE.match(key).group(1))
        if n not in samples:
            samples[n] = (to_float_matrix(raw_patterns[key]["input"]), filters[n][LABEL_CROSS])

    section("[3] 성능 분석 (평균/{}회)".format(REPEAT))
    print_benchmark(benchmark(samples=samples))

    section("[4] 결과 요약")
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed
    print("총 테스트: {}개".format(total))
    print("통과: {}개".format(passed))
    print("실패: {}개".format(failed))
    if failed:
        print("\n실패 케이스:")
        for r in results:
            if not r["passed"]:
                print("- {}: {}".format(r["key"], r["reason"]))
    print("\n(상세 원인 분석 및 복잡도 설명은 README.md의 \"결과 리포트\" 섹션에 작성)")


# ---------------------------------------------------------------------------
# 보너스: 패턴 생성기 데모
# ---------------------------------------------------------------------------
def run_generator_mode():
    while True:
        # N=2에서는 Cross와 X가 모두 '전부 1'이 되어 구별이 불가능하므로 3 이상만 허용
        raw = read_line("생성할 크기 N (3 이상 정수): ").strip()
        try:
            n = int(raw)
            if n >= 3:
                break
        except ValueError:
            pass
        print("입력 형식 오류: 3 이상의 정수를 입력하세요. (N=2는 Cross와 X 모양이 같아 구별 불가)")

    cross, x = generate_cross(n), generate_x(n)
    section("[1] 생성된 패턴 ({}×{})".format(n, n))
    print("Cross:")
    print_matrix(cross)
    print("X:")
    print_matrix(x)

    section("[2] 생성 패턴 자기 검증 (Cross/X 필터로 판정)")
    for name, pattern in ((LABEL_CROSS, cross), (LABEL_X, x)):
        sc, sx = mac(pattern, cross), mac(pattern, x)
        winner = compare_scores(sc, sx)
        verdict = {None: UNDECIDED, "A": LABEL_CROSS, "B": LABEL_X}[winner]
        status = "PASS" if verdict == name else "FAIL"
        print("{:<5} 패턴 → Cross {} / X {} → {} | {}".format(
            name, fmt_score(sc), fmt_score(sx), verdict, status))

    section("[3] 성능 분석 (평균/{}회)".format(REPEAT))
    sizes = sorted(set(BENCH_SIZES) | {n})
    print_benchmark(benchmark(sizes=sizes))


# ---------------------------------------------------------------------------
# 진입점
# ---------------------------------------------------------------------------
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    print("=== Mini NPU Simulator ===")
    while True:
        print("\n[모드 선택]\n")
        print("1. 사용자 입력 (3x3)")
        print("2. data.json 분석")
        print("3. 패턴 생성기 (보너스)")
        choice = read_line("선택: ").strip()
        if choice == "1":
            run_user_mode()
            return
        if choice == "2":
            run_json_mode()
            return
        if choice == "3":
            run_generator_mode()
            return
        print("입력 오류: 1, 2, 3 중 하나를 입력하세요.")


if __name__ == "__main__":
    main()
