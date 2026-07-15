"""독립 현장 워크벤치 실행 진입점.

입력 경로: 각 subcommand 도움말에 표시된 실제 사진, dataset, config 경로.
출력 경로: 기본 ``runs/field_workbench/<시각>/<명령>/``이며 서버로 전송하지 않는다.
확인 목적: ``python -m field_workbench --help``로 각 단위 점검 명령을 선택한다.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m field_workbench",
        description="Competition-independent training and visual field checks",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    from field_workbench import (
        low_alt_hazards_map_check,
        model_tools,
        overview_check,
        overview_damage_dataset,
        overview_fire_compare,
        overview_fire_dataset,
        overview_fire_infer,
        registration_check,
        routing_check,
        tile_low_alt_hazards,
        train,
    )

    modules = (
        train,
        model_tools,
        overview_check,
        overview_damage_dataset,
        overview_fire_compare,
        overview_fire_dataset,
        overview_fire_infer,
        registration_check,
        low_alt_hazards_map_check,
        routing_check,
        tile_low_alt_hazards,
    )
    for module in modules:
        module.register(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return int(handler(args))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
