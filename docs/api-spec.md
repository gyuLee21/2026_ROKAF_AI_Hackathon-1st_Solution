# Runtime Boundary API

이 문서는 이미지 입력 감시, event router 호출, JSON 매핑과 서버 전송 사이의 현재 경계를 정의합니다. YOLO, ArUco, SIFT 등 분석 내부 구현은 이 경계 밖입니다.

## 0. 실행 설정 계약

기본 실행은 인자 없이 시작할 수 있습니다.

```bash
python -m bda_pipeline.app.run_mission
```

`ExecutionSettings`가 `configs/mission.yaml`의 `execution`을 단일 실행 설정으로 읽습니다. CLI 옵션은 YAML을 임시로 덮어쓸 때만 사용하며 우선순위는 다음과 같습니다.

```text
CLI override > execution YAML > built-in defaults
```

`mode`, `source`, `watch`, `send`, `max_images`, `latest_only`, `poll_sec`, Gemini/schema 생략 여부와 debug 여부가 이 경계에서 확정됩니다. 이전 설정 파일의 `server.send_enabled`, `pipeline.source`, `event_pipeline.enabled` 형식도 fallback으로 읽을 수 있습니다.

## 1. 이미지 입력 계약

기본 감시 경로는 `configs/mission.yaml`의 `paths.local_inbox`입니다.

허용 확장자:

```text
.jpg .jpeg .png .bmp
```

`DirectoryImageWatcher`는 다음 조건을 만족한 파일만 방출합니다.

- 일반 파일이며 숨김 파일이 아닐 것
- 허용 확장자일 것
- 파일 크기가 0보다 클 것
- 크기와 수정 시각이 `stable_polls`회 연속으로 동일할 것
- 현재 watcher 실행 중 아직 방출하지 않은 경로일 것

ADB 수신기는 다운로드 중 `.part`로 저장하고 완료 후 원래 이미지 확장자로 rename합니다. 따라서 local watcher와 ADB 수신기는 동일한 완성 파일 계약을 공유합니다.

## 2. 감시와 라우터 호출

```text
DirectoryImageWatcher producer thread
  -> ImageQueue[Path]
  -> EventMissionPipeline.process_image(path)
```

감시와 추론은 분리되어 있습니다. 여러 이미지가 들어오면 수정 시각과 파일명 순으로 queue에 들어가며, 라우터 호출은 worker 1개가 순차 실행합니다. 이 정책은 이미지 유실을 막고 GPU 모델과 `MissionState`의 동시 변경을 방지합니다.

현재 라우터 공개 진입점:

```python
EventMissionPipeline.process_image(image_path: Path) -> None
```

팀원의 메인 분석부와 통합할 때는 이 메서드 내부 또는 얇은 adapter만 교체하고 watcher와 JSON dispatcher는 유지합니다.

## 3. State와 JSON 매핑

분석 결과는 `MissionState`에 반영된 뒤 `MissionJsonBuilder`가 고정된 8개 파일로 변환합니다.

| 변경 영역 | JSON 파일 |
| --- | --- |
| 임무 시작 | `start.json` |
| 폭파구 | `crater_detect.json`, `crater_count.json`, `runway_status.json` |
| 시설 | `facility_status.json` |
| 불발탄 | `uxo_detect.json`, `uxo_count.json` |
| 종합 보고 | `report.json` |

각 payload는 `configs/schemas`로 검증된 후 UTF-8 JSON으로 원자적 저장됩니다.

## 4. Dashboard 전송 계약

```text
POST <server.dashboard_json_url>
Content-Type: multipart/form-data
field name: file
file name: 대회 지정 JSON 파일명
file content type: application/json
```

Python wire 형태:

```python
files = {"file": (path.name, file_handle, "application/json")}
requests.post(url, files=files, timeout=timeout_sec)
```

- HTTP 오류 또는 네트워크 예외는 설정된 횟수만큼 재시도합니다.
- 성공한 payload만 마지막 전송 hash로 기록합니다.
- 실패한 payload는 pending으로 유지하고 다음 이미지 처리 전 또는 pipeline 종료 시 다시 전송합니다.
- 성공 파일은 `data/sent`, 실패 파일은 `data/failed`, run별 JSON은 `runs/<run_id>/json`에 보관합니다.
- `--send`가 없으면 dry-run client가 네트워크를 호출하지 않습니다.

## 5. 현재 제한

- 이미지 처리 이력은 watcher 프로세스 메모리에 있으므로 프로그램 재시작 후의 영구 중복 방지는 아직 지원하지 않습니다.
- local watch의 라우터 worker는 의도적으로 1개입니다.
- 대회 종료/착륙 신호와 연계한 전송 차단은 아직 별도 구현이 필요합니다.
