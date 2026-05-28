"""Jetson DP deploy 의 스레드 모음.

데스크탑 `workers/` 의 mp.Process 워커들을 단일 프로세스 안의 threading.Thread 로
재구성. SHM 직렬화 비용 없이 공유 객체 (`threads.shared`) 에 직접 접근.
"""
