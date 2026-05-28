"""deploy.log 사후 분석 — 추론 timing / STALL / exception / freeze 한눈에.

사용:
    python3 tools/analyze_deploy_log.py /workspace/logs/deploy.log

본 도구는 read-only — log 파일만 읽고 통계 출력. 운영 환경 영향 없음.
"""
from __future__ import annotations
import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional


_RTC_RE = re.compile(
    r"\[DP/RTC\]\s+#(\d+)\s+infer=(\d+)ms\s+lag=(\d+)ms.*?stall_w60=(\d+)"
)
_STALL_TAG = "⚠️STALL"
_MEM_RE = re.compile(
    r"\[DP/MEM\]\s+rtc=#(\d+).*?vmrss=(\d+)MB"
)
_EXC_RE = re.compile(r"\[DP_SLOW\] inference exception:\s*(\S+):\s*(.*)")
_FREEZE_RE = re.compile(r"\[MON\] ⚠️ DP FREEZE 감지 — action_ts 가 (\d+\.\d+)s")
_BYE_RE = re.compile(r"All threads joined \+ DP subprocess exited\. Bye\.")
_SPIKE_RE = re.compile(r"\[DP/STALL-SPIKE\] 최근 60s 안 STALL (\d+)회")


def _pct(values: List[int], p: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    idx = max(0, min(len(s) - 1, int(round(p * (len(s) - 1)))))
    return s[idx]


def analyze(path: Path) -> int:
    if not path.exists():
        print(f"[ERROR] log 파일 없음: {path}", file=sys.stderr)
        return 1

    rtc_count: int = 0
    rtc_last_n: int = 0
    infer_ms: List[int] = []
    lag_ms: List[int] = []
    stall_w60_seen: List[int] = []
    stall_lines: int = 0
    vmrss_mb: List[int] = []
    exception_kinds: Counter = Counter()
    exception_total: int = 0
    freeze_events: List[str] = []
    spike_events: List[int] = []
    bye_count: int = 0

    with path.open("r", errors="replace") as f:
        for line in f:
            m = _RTC_RE.search(line)
            if m:
                n = int(m.group(1))
                infer_ms.append(int(m.group(2)))
                lag_ms.append(int(m.group(3)))
                stall_w60_seen.append(int(m.group(4)))
                rtc_count += 1
                rtc_last_n = max(rtc_last_n, n)
                if _STALL_TAG in line:
                    stall_lines += 1
                continue
            m = _MEM_RE.search(line)
            if m:
                vmrss_mb.append(int(m.group(2)))
                continue
            m = _EXC_RE.search(line)
            if m:
                exception_total += 1
                exception_kinds[m.group(1)] += 1
                continue
            m = _FREEZE_RE.search(line)
            if m:
                freeze_events.append(m.group(1))
                continue
            m = _SPIKE_RE.search(line)
            if m:
                spike_events.append(int(m.group(1)))
                continue
            if _BYE_RE.search(line):
                bye_count += 1

    # ---- 출력 ----
    print(f"=== deploy.log 분석: {path} ===\n")

    print("[Inference cycle]")
    print(f"  [DP/RTC] 로그 라인       : {rtc_count}")
    print(f"  가장 큰 cycle index      : #{rtc_last_n}")
    if infer_ms:
        print(f"  infer ms  (min/p50/p99/max)  : "
              f"{min(infer_ms)} / {_pct(infer_ms, 0.5)} / "
              f"{_pct(infer_ms, 0.99)} / {max(infer_ms)}")
    if lag_ms:
        print(f"  lag   ms  (min/p50/p99/max)  : "
              f"{min(lag_ms)} / {_pct(lag_ms, 0.5)} / "
              f"{_pct(lag_ms, 0.99)} / {max(lag_ms)}")
    print()

    print("[STALL]")
    print(f"  STALL 표시된 cycle (⚠️STALL) : {stall_lines}")
    if stall_w60_seen:
        print(f"  stall_w60 (시점별 윈도우 카운트)  max : {max(stall_w60_seen)}")
    print(f"  [DP/STALL-SPIKE] warning 발생  : {len(spike_events)}회"
          f" (max w60 = {max(spike_events) if spike_events else 0})")
    print()

    print("[Exception]")
    print(f"  [DP_SLOW] inference exception 총 : {exception_total}")
    if exception_kinds:
        for kind, cnt in exception_kinds.most_common():
            print(f"    - {kind}: {cnt}")
    print()

    print("[Freeze & shutdown]")
    print(f"  [MON] ⚠️ DP FREEZE 감지         : {len(freeze_events)}회"
          f"{' (timeout: ' + ', '.join(freeze_events) + 's)' if freeze_events else ''}")
    print(f"  정상 종료 'Bye' line           : {bye_count}")
    print()

    if vmrss_mb:
        print("[메모리]")
        print(f"  [DP/MEM] vmrss MB  (min/p50/p99/max) : "
              f"{min(vmrss_mb)} / {_pct(vmrss_mb, 0.5)} / "
              f"{_pct(vmrss_mb, 0.99)} / {max(vmrss_mb)}")
        print()

    # ---- 결론 ----
    print("[판정]")
    healthy = True
    if exception_total > 0:
        print(f"  ⚠️ exception {exception_total}건 — DP_SLOW 가 매 cycle 추론 실패. 위 traceback 확인 필요.")
        healthy = False
    if freeze_events:
        print(f"  ⚠️ freeze {len(freeze_events)}회 — watchdog 가 emergency 자동 발동.")
        healthy = False
    if stall_lines > 0:
        ratio = stall_lines / max(1, rtc_count)
        print(f"  ⚠️ STALL {stall_lines}건 ({ratio:.1%}) — RTC drift 있음.")
        healthy = False
    if healthy:
        print(f"  ✅ 깨끗 — exception/freeze/STALL 0건, {rtc_count} cycle 운영")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log_path", type=Path, help="deploy.log 경로")
    args = ap.parse_args(argv)
    return analyze(args.log_path)


if __name__ == "__main__":
    sys.exit(main())
