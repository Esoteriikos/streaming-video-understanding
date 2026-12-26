import pytest

from svu.cli import _policy_from_args, build_parser


def test_parser_and_policy_options():
    p = build_parser()
    a = p.parse_args(
        ["run", "clip.mp4", "--policy", "every_n", "--n", "3", "--ask", "q1", "--ask", "q2"]
    )
    assert a.command == "run" and a.ask == ["q1", "q2"]
    assert _policy_from_args(a).describe() == {"name": "every_n", "n": 3}
    a = p.parse_args(["demo", "--policy", "scene_change"])
    assert _policy_from_args(a).describe() == {"name": "scene_change", "threshold": 0.15}
    a = p.parse_args(["eval", "--budgets", "10,20"])
    assert a.budgets == "10,20"


def test_version_exits():
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["--version"])
    assert e.value.code == 0
