# 실시간 드론 임무 실행

## 실행 전 확인

1. 관리자 페이지에서 현재 팀/임무 코드를 `ZTK6YTZL`로 선택한다.
2. 드론 파일 수신 프로그램이 아래 폴더에 사진을 저장하는지 확인한다.
   - `C:\Users\Admin\Documents\filerecvsender\local_inbox`
3. 네트워크가 `http://192.168.250.2:8080`에 연결되어 있는지 확인한다.
4. 저장소 루트의 `.env`에 `GEMINI_API_KEY`가 설정되어 있어야 한다.
5. 고고도 UXO/폭파구 모델을 `models/overview_hazards/best.pt`에 둔다.
6. 저고도 UXO/폭파구 모델을 `models/low_alt_hazards/best.pt`에 둔다.

## 한 번에 실행

저장소 루트의 `run_live_mission.bat`을 더블 클릭한다.

PowerShell에서 실행하려면 다음 명령을 사용한다.

```powershell
.\run_live_mission.bat
```

실행 순서는 다음과 같다.

1. 설정, 모델, 서버, Gemini 환경을 사전 점검한다.
2. 필요한 모델을 GPU에 올리고 warmup한다.
3. `start.json`을 서버로 전송한다.
4. 실행 전에 inbox에 있던 사진은 무시하고 새 사진만 감시한다.
5. 새 파일의 크기와 수정 시각이 2회 연속 같으면 FIFO queue에 넣는다.
6. queue에서 한 장씩 꺼내 사진 유형을 판별하고 실제 파이프라인을 실행한다.
7. 변경된 결과 JSON과 보고서를 서버로 전송한다.

## 고고도 실제 모델

고고도 사진은 ArUco Homography로 5000x4000 BEV를 만든 뒤 화재와 파손을 먼저 분류한다. 이어서 RW/TW가 차지하는 5000x2400 영역만 crop하고 `models/overview_hazards/best.pt`를 1024x1024, overlap 20% SAHI 방식으로 실행한다.

- 모델 클래스 순서는 `cluster`, `dumb`, `missile`, `crater_small`, `crater_medium`, `crater_big`이어야 한다.
- tile 검출 좌표는 전체 BEV 좌표로 복원한 뒤 실제 world 좌표와 `RW-*`/`TW-*` 구역으로 변환한다.
- RW/TW polygon 밖의 결과는 버리고, 통과한 결과만 기존 MissionState, 활주로 상태, UXO/폭파구 JSON과 보고서에 병합한다.
- 이 모델은 저고도 모델과 별도 weight 및 detector 인스턴스를 사용한다.

## 저고도 실제 모델

저고도 RW/TW 사진은 SIFT 위치 정합과 구역 판정이 성공한 뒤 `models/low_alt_hazards/best.pt`를 SAHI 방식으로 실행한다.

- 모델 클래스 순서는 `cluster`, `dumb`, `missile`, `crater_small`, `crater_medium`, `crater_big`이어야 한다.
- 프로그램은 `start.json` 전송 전에 고고도·저고도 모델 파일 존재 여부와 클래스 순서를 검사하고 GPU warm-up을 수행한다.
- 모델이 없거나 클래스가 다르면 더미 결과를 만들지 않고 실행을 중단한다.
- 탐지 결과는 기존 좌표 변환, RW/TW 필터링, 중복 관리, 상태 갱신, JSON 생성 및 서버 전송 경로를 그대로 통과한다.

## 진행 상황 확인

콘솔에는 다음 정보가 실시간으로 표시된다.

- 사전 점검 및 모델 warmup 상태
- `start.json` 전송 응답
- 감시 중인 inbox와 queue 길이
- 발견, 처리 완료, 실패한 사진 수
- ArUco/SIFT 정합 결과와 사진 라우팅 유형
- 화재/파손 분류 결과
- 고고도 RW/TW crop 기반 UXO/폭파구 SAHI 탐지 결과
- 저고도 UXO/폭파구 SAHI 탐지 결과
- JSON별 생성 및 HTTP 전송 결과

대기 중에도 5초마다 `[LIVE] watching` 상태가 출력된다. 종료하려면 콘솔에서 `Ctrl+C`를 한 번 누른다. 실행 결과와 로그는 `runs/<실행시각>/`에 저장된다.

