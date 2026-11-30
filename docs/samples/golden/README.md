# Feature 계산 정답 샘플 (이전 MVP)

이 폴더의 `events.csv`, `tickets.csv`, `expected_features.csv`는 **이전 MVP의 7개 Feature**
(`booking_count`, `cancel_count`, `cancel_rate`, `avg_booking_interval`, `short_interval_booking_count`,
`attendance_rate`, `avg_booking_duration`) 기준입니다. 현재 서빙 모델(`fds-if-v4.0.0`, Feature 6개)의 입력과 다릅니다.

| 파일 | 쓰는 곳 |
|---|---|
| `scripts/build_golden.py` | 이 샘플을 만드는 스크립트 (이전 `main.py` 계산) |
| `tests/test_golden_features.py` | 이전 `main.py` 계산이 손으로 계산한 값과 같은지 검증 |

현재 Feature 6개는 이 저장소가 아니라 BTS 백엔드(ticket-fds-admin `FeatureAggregationService`)가 계산합니다.
계산식은 [POST /predict 명세](../../predict_feature_spec.md) 2절이 기준이고, 검증 위치는 다음과 같습니다.

- ticket-fds-admin `FeatureAggregationServiceTest`: BTS 계산 단위 테스트
- [experiments/issue14-real-validation](../../../experiments/issue14-real-validation/README.md): 실제 Demo·BTS 이벤트를 내보내 같은 식으로 다시 계산

현재 Feature 6개용 골든 샘플은 아직 없습니다. 만들게 되면 BTS 테스트와 같은 입력·기대값을 공유하는 방식으로 두는 것이 좋습니다.
