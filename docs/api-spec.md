# Runtime Boundary API

이 문서는 이미지 입력 감시, event router 호출, JSON 매핑과 서버 전송 사이의 현재 경계를 정의합니다. YOLO, ArUco, SIFT 등 분석 내부 구현은 이 경계 밖입니다.

## 공식 규정과 구현 계약의 구분

`docs/materials/사전교육자료_제8회공군해커톤AI경진대회.pdf`가 확정하는 전송 요구사항은 다음과 같습니다.

- 대시보드는 TCP/IP 기반으로 데이터를 수신합니다.
- 데이터 형식은 JSON입니다.
- 지정된 8개 파일명을 사용하고 모든 JSON에 8자리 `mission_code`를 포함합니다.
- UTF-8, 필수 필드, String/Integer 타입, 지정 enum을 지킵니다.
- `start.json`은 준비단계에서 1회 전송합니다.
- 임무 중 나머지 JSON은 순서와 관계없이 중복 전송할 수 있습니다.
- 최종 착륙 전에 서버가 수신한 데이터만 유효합니다.

PDF는 URL, 포트, HTTP method, multipart field, 응답 형식을 지정하지 않습니다. 2026-07-14 테스트 대시보드의 공식 JSON 보고 템플릿에서 `POST http://192.168.250.2:8080/<MISSION_CODE>`, `multipart/form-data`, `file` 필드, JSON 파일 Content-Type을 확인했으며 현재 adapter는 이 계약을 따릅니다.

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

전송 시점은 외부 스키마와 별개로 다음 상태 정책을 따릅니다.

- 첫 overview: `facility_status.json`만 초기 전송
- 첫 유효 RW/TW 저고도 분석: UXO/폭파구 baseline, `runway_status.json`, `report.json` 전송
- 이후 폭파구/활주로 변경: crater 2종, runway, report를 함께 갱신
- 유효 저고도 분석 없이 종료: crater/runway/report를 만들지 않고 임무 불완전 기록

## 4. Dashboard 전송 계약

### 4.1 현재 HTTP adapter

```text
POST http://192.168.250.2:8080/<MISSION_CODE>
Content-Type: multipart/form-data
field name: file
file name: 대회 지정 JSON 파일명
file content type: application/json
```

설정에는 `{mission_code}` 또는 `<MISSION_CODE>` placeholder를 둘 수 있고 전송 전에 활성 임무코드로 치환합니다. 현재 `ZTK6YTZL`의 실제 URL은 `http://192.168.250.2:8080/ZTK6YTZL`입니다. `facility_status`는 `zone` key를 사용하고 UXO 미사일 값은 내부와 공식 wire 모두 `missile`을 사용합니다.

Python wire 형태:

```python
files = {"file": (path.name, file_handle, "application/json")}
requests.post(url, files=files, timeout=timeout_sec)
```

- HTTP 오류 또는 네트워크 예외는 설정된 횟수만큼 재시도합니다.
- 현재 adapter는 HTTP 2xx를 성공으로 판정하고 응답 본문의 `ignored` 같은 업무 상태는 해석하지 않습니다. 응답 본문은 `pipeline.log`에 남으므로 관리자 페이지의 활성 임무 코드와 함께 확인해야 합니다.
- 성공한 payload만 마지막 전송 hash로 기록합니다.
- 실패한 payload는 pending으로 유지하고 다음 이미지 처리 전 또는 pipeline 종료 시 다시 전송합니다.
- 성공 파일은 `data/sent`, 실패 파일은 `data/failed`, run별 JSON은 `runs/<run_id>/json`에 보관합니다.
- `--send`가 없으면 dry-run client가 네트워크를 호출하지 않습니다.

### 4.2 현장 확인 항목

- 실제 서버 URL과 포트
- HTTP 사용 여부와 method
- multipart field 이름, 파일명 보존 여부, content type
- 성공 status code와 response body
- 연결·응답 timeout과 재시도 허용 횟수
- 빈 결과 배열과 0 값의 공식 표현
- enum의 공식 철자

확인 결과가 현재 계약과 다르면 분석 모듈을 수정하지 않고 전송 adapter와 설정만 교체해야 합니다.

## 5. 현재 제한

- 이미지 처리 이력은 watcher 프로세스 메모리에 있으므로 프로그램 재시작 후의 영구 중복 방지는 아직 지원하지 않습니다.
- local watch의 라우터 worker는 의도적으로 1개입니다.
- HTTP 2xx 응답 본문의 업무상 거부/무시 여부는 자동 실패로 승격하지 않습니다.
- 대회 종료/착륙 신호와 연계한 전송 차단은 아직 별도 구현이 필요합니다.
