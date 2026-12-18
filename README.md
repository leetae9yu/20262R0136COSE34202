# 20262R0136COSE34202

Korea University COSE342-02 Project 2: TCP Congestion Control client.

## 개요

고려대학교 컴퓨터네트워크(COSE342-02) Project 2 "TCP Congestion Control" 제출 코드입니다. 여러 팀원이 하나의 병목 링크를 공유하며 1,000 라운드 동안 매 라운드 보낼 데이터 양(bid)을 정하고, 링크 용량을 넘기면 손실과 패널티가 발생합니다. `proj2_client.py`의 `Algorithm` 클래스가 매 라운드 bid를 결정합니다.

## 실행 방법

```bash
python -m pip install requests
python proj2_client.py --student-id <학번>
python proj2_client.py --student-id <학번> --week 2
```

- 2주차 네트워크는 `--week 2` 옵션을 추가해 실행합니다.
- 비밀번호는 `--password`로 넘기거나, 생략하면 실행 시 직접 입력받습니다.

## 알고리즘 요약

- 팀 전체 전송률 T를 정한 뒤, 내 몫(내 초기 데이터 / 100,000)만큼 전송합니다.
- 숨은 대역폭 W에 대해 (1) 매 라운드 독립인 정규분포 가설과 (2) High/Low 두 수준이 번갈아 나타나는 가설을 두고, 내 피드백(delivered, lost, penalty)만으로 베이즈 갱신합니다.
- 수준 지속 길이의 전환 확률은 실행 중 EM(Baum-Welch)으로 다시 추정합니다.
- floor 반올림 손실도 패널티 정보에서 온라인으로 추정해 반영합니다.
- 팀원 수나 다른 팀원의 데이터에 의존하지 않고 독립적으로 동작합니다.
