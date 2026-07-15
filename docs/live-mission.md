# 실시간 드론 임무 실행

## 실행 전 확인

1. 관리자 페이지에서 임무 코드 `ZTK6YTZL`을 선택한다.
2. 드론 파일 수신 폴더가 `C:\Users\Admin\Documents\filerecvsender\local_inbox`인지 확인한다.
3. `http://192.168.250.2:8080` 서버에 연결할 수 있는지 확인한다.
4. 저장소 루트의 `.env`에 `GEMINI_API_KEY`가 설정되어 있는지 확인한다.

## 실행

저장소 루트에서 `run_live_mission.bat`을 더블 클릭하거나 PowerShell에서 실행한다.

```powershell
.\run_live_mission.bat
```

실행은 두 번의 운영자 확인으로 나뉜다.

1. 실행 직후 `[WAIT 1/2]`에서 대기한다. 이 시점에는 설정 검사, 기준맵 로딩, 모델 로딩, inbox 감시를 수행하지 않는다.
2. 첫 번째 Enter를 누르면 `start.json`만 검증하고 서버로 전송한다.
3. 전송이 승인되면 `[WAIT 2/2]`에서 다시 대기한다. 이 사이에도 모델과 감시기는 준비하지 않는다.
4. 두 번째 Enter를 누르면 preflight, 기준맵 로딩, 모델 warmup을 수행하고 inbox 감시를 시작한다.
5. 이후 새 사진은 파일 크기와 수정 시각이 안정된 순서대로 FIFO queue에 들어가 처리된다.
6. 종료할 때는 `Ctrl+C`를 한 번 누른다.

각 확인 화면에서 `Q`를 입력하면 다음 단계로 진행하지 않는다. 두 번째 확인에서 취소하면 `start.json`은 이미 전송된 상태지만 모델과 감시기는 실행되지 않는다.

## 로그

콘솔에는 운영자가 바로 확인할 항목만 한 줄씩 표시한다.

- `[SEND]`: JSON 전송 결과
- `[MODEL]`: 모델 준비 시작과 완료
- `[WATCH]`: 새 사진 감시 시작
- `[QUEUE]`: 새 사진 수신 및 queue 등록
- `[IMAGE]`: 사진 처리 시작과 완료 시간
- `[ROUTE]`: topview, 저고도, 시설 근접 사진 분기 결과
- `[STOP]`: 임무 종료 및 결과 저장 위치

세부 단계 시간, ArUco/SIFT 결과, 모델별 처리 정보, HTTP 응답 등 분석용 로그는 다음 파일에 저장된다.

```text
runs/<실행시각>/logs/pipeline.log
```

사진별 단계 시간은 같은 실행 폴더의 `image_timings.json`, 전체 시간은 `timings.json`에서 확인한다.

## 현재 저고도 모드

현재 `models/low_alt_hazards/best.pt`가 없으므로 저고도 사진은 SIFT 위치 정합과 구역 판정까지만 실제 로직을 사용한다. 정합 성공 시 `missile` 1개와 `crater_medium` 1개를 더미 결과로 생성해 기존 상태 갱신 및 JSON 전송 경로를 검증한다.
