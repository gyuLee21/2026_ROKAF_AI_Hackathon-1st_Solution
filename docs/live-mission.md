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
2. 첫 번째 Enter를 누르면 `start.json`만 검증하고 서버 전송을 시도한다.
3. 전송 성공 여부를 로그로 남긴 뒤 `[WAIT 2/2]`에서 다시 대기한다. 서버가 막혔거나 응답이 `ignored`여도 로컬 임무는 중단하지 않으며, 이 사이에도 모델과 감시기는 준비하지 않는다.
4. 두 번째 Enter를 누르면 preflight, 기준맵 로딩, 모델 warmup을 수행하고 inbox 감시를 시작한다.
5. 이후 새 사진은 파일 크기와 수정 시각이 안정된 순서대로 FIFO queue에 들어가 처리된다.
6. 종료할 때는 `Ctrl+C`를 한 번 누른다.

각 확인 화면에서 `Q`를 입력하면 다음 단계로 진행하지 않는다. 두 번째 확인에서 취소하면 `start.json` 전송 시도만 끝난 상태이며 모델과 감시기는 실행되지 않는다.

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

## 현재 모델과 라우팅

두 번째 확인 뒤 다음 5개 모델을 로드하고 warm-up한다.

- `overview_fire`: FA crop의 `fire1/fire2/nonfire` 분류
- `overview_damage`: 같은 FA crop의 `damage/normal` 분류
- `low_alt_hazards`: 저고도 UXO 3종과 폭파구 3종 통합 탐지
- `facility_building`: 시설 근접 사진의 building 검출
- `facility_condition`: 선택된 building crop의 `damage/normal` 분류

현재 `event_pipeline.low_alt_hazards_mode`는 `real`이다. 저고도 RW/TW 사진은 SIFT/MAGSAC으로 기준 BEV에 정합한 뒤 1024px tile, overlap 0.20, batch 4로 실제 SAHI 추론을 한 번 수행한다. 타일 중복은 같은 클래스끼리 IOS 0.45 이상일 때 병합한다. 최종 반영 threshold는 `configs/model_paths.yaml`, SAHI 설정은 `configs/mission.yaml`을 따른다.

실전 설정의 `pipeline.dummy_if_model_missing`은 `false`이므로 모델 누락이나 로드 실패를 더미 결과로 대체하지 않고 즉시 실패한다. 더미 결과는 명시적인 `dry_run`에서만 사용한다.
