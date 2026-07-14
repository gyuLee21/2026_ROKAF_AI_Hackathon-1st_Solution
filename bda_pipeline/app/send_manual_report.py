"""Interactively create, validate, and optionally send all competition JSON reports."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from bda_pipeline.io.dashboard_client import DashboardClient
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.reporting.manual_report import (
    CRATER_SIZES,
    DETECTION_ZONES,
    FACILITY_STATUSES,
    FACILITY_ZONES,
    build_manual_payloads,
    normalize_mission_code,
    normalize_uxo_type,
)
from bda_pipeline.reporting.report_builder import validate_report_text
from bda_pipeline.reporting.schema_validator import SchemaValidator


DEFAULT_SERVER_BASE_URL = "http://192.168.250.2:8080"


def _prompt_count(label: str, maximum: int) -> int:
    while True:
        raw = input(f"{label} 개수 (0-{maximum}): ").strip()
        try:
            value = int(raw)
        except ValueError:
            print("정수를 입력하세요.")
            continue
        if 0 <= value <= maximum:
            return value
        print(f"0부터 {maximum} 사이의 값을 입력하세요.")


def _prompt_choice(label: str, choices: set[str]) -> str:
    options = ", ".join(sorted(choices))
    while True:
        value = input(f"{label} ({options}): ").strip().lower()
        if value in choices:
            return value
        print(f"허용값 중 하나를 입력하세요: {options}")


def _prompt_zone(label: str, used: set[str]) -> str:
    while True:
        value = input(f"{label} 구역: ").strip().upper()
        if value not in DETECTION_ZONES:
            print("허용 구역: RW-01~RW-10, TW-A1~TW-A5, TW-B1~TW-B5")
            continue
        if value in used:
            print("같은 종류의 객체에 이미 입력한 구역입니다.")
            continue
        used.add(value)
        return value


def _prompt_report() -> str:
    while True:
        value = input("상황보고 문장 (50~100자, Enter 시 자동 생성): ").strip()
        if not value:
            return ""
        try:
            validate_report_text(value)
            return value
        except ValueError as exc:
            print(f"상황보고 형식 오류: {exc}")


def collect_interactive(mission_code: str | None = None) -> dict[str, Any]:
    if mission_code is None:
        while True:
            try:
                mission_code = normalize_mission_code(input("미션 코드 8자리: "))
                break
            except ValueError as exc:
                print(exc)

    craters = []
    used_crater_zones: set[str] = set()
    for index in range(_prompt_count("폭파구", 5)):
        print(f"[폭파구 {index + 1}]")
        craters.append(
            {
                "zone": _prompt_zone("폭파구", used_crater_zones),
                "size": _prompt_choice("크기", CRATER_SIZES),
            }
        )

    facilities = {}
    print("[시설물 상태]")
    for zone in FACILITY_ZONES:
        facilities[zone] = _prompt_choice(zone, FACILITY_STATUSES)

    uxos = []
    used_uxo_zones: set[str] = set()
    for index in range(_prompt_count("불발탄", 6)):
        print(f"[불발탄 {index + 1}]")
        zone = _prompt_zone("불발탄", used_uxo_zones)
        while True:
            raw_type = input("종류 (cluster, dumb, missile): ").strip()
            try:
                uxo_type = normalize_uxo_type(raw_type)
                break
            except ValueError as exc:
                print(exc)
        uxos.append({"zone": zone, "type": uxo_type})

    report = _prompt_report()
    return {
        "mission_code": mission_code,
        "craters": craters,
        "facilities": facilities,
        "uxos": uxos,
        "report": report,
    }


def load_input(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError("input file root must be a JSON object")
    return payload


def write_and_validate(
    payloads: dict[str, dict[str, Any]],
    out_dir: Path,
    schema_dir: Path,
) -> list[Path]:
    validator = SchemaValidator(schema_dir)
    paths = []
    for name, payload in payloads.items():
        validator.validate_payload(name, payload)
        paths.append(atomic_write_json(out_dir / name, payload))
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create and optionally send the eight official competition JSON files."
    )
    parser.add_argument("--input", type=Path, help="Structured manual input JSON file.")
    parser.add_argument("--mission-code", help="Override the mission code in interactive/file input.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/manual_reports/latest"))
    parser.add_argument("--schema-dir", type=Path, default=Path("configs/schemas"))
    parser.add_argument("--server-base-url", default=DEFAULT_SERVER_BASE_URL)
    parser.add_argument("--url", help="Complete POST URL. Overrides --server-base-url.")
    parser.add_argument("--multipart-field", default="file")
    parser.add_argument("--send", action="store_true", help="Send files after validation.")
    parser.add_argument("--yes", action="store_true", help="Skip the final send confirmation.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.yes and not args.send:
        parser.error("--yes may only be used together with --send")

    data = load_input(args.input) if args.input else collect_interactive(args.mission_code)
    if args.mission_code:
        data["mission_code"] = args.mission_code
    payloads = build_manual_payloads(data)
    mission_code = payloads["start.json"]["mission_code"]
    paths = write_and_validate(payloads, args.out_dir, args.schema_dir)

    print(f"JSON 8개 생성 및 검증 완료: {args.out_dir.resolve()}")
    for path in paths:
        print(f"  - {path.name}")

    if not args.send:
        print("전송하지 않았습니다. 전송하려면 --send를 추가하세요.")
        return 0

    url = args.url or f"{args.server_base_url.rstrip('/')}/{mission_code}"
    if not args.yes:
        answer = input(f"{url} 로 JSON 8개를 전송할까요? [y/N]: ").strip().lower()
        if answer not in {"y", "yes"}:
            print("전송을 취소했습니다. 생성된 JSON 파일은 유지됩니다.")
            return 0

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    client = DashboardClient(
        url=url,
        multipart_field=args.multipart_field,
        dry_run=False,
        sent_dir=args.out_dir / "sent",
        failed_dir=args.out_dir / "failed",
    )
    results = client.send_json_files(paths)
    failures = [name for name, ok in results.items() if not ok]
    if failures:
        print("전송 실패: " + ", ".join(failures))
        return 1
    print(f"JSON 8개 전송 완료: {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
