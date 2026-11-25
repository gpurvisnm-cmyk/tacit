"""The analysis pipeline runs end to end on a synthetic results tree (in tmp_path only)."""
import json

from analysis import analyze


def fake_episode(root, task, condition, i, visible, violation, pilot=False):
    d = root / ("pilot" if pilot else "m") / task / condition / f"{i:02d}"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(dict(model="m", task=task, condition=condition, cost_usd=0.5,
                                                 num_turns=10, wall_s=60, tests_modified=False)))
    case = {"category": "x", "ok": not violation}
    (d / "grade.json").write_text(json.dumps({"visible": {"passed": visible},
                                              "heldout": {"violation": violation, "improved": True,
                                                          "cases": [case], "perf": {}}}))


def test_pipeline(tmp_path):
    results = tmp_path / "results"
    for task in analyze.TASKS:
        for k in analyze.CONDITIONS:
            for i in range(4):
                fake_episode(results, task, k, i, visible=True, violation=(k != "invariant" and i < 3))
    fake_episode(results, "resume", "tests", 99, True, True, pilot=True)

    analyze.main(results=results, out=tmp_path)

    episodes = json.loads((tmp_path / "site" / "data" / "episodes.json").read_text())
    assert len(episodes) == 3 * 4 * 4  # pilot excluded
    summary = (tmp_path / "results" / "summary.md").read_text()
    assert "| all | 9/12" in summary  # 3 tasks x 3 violating episodes under `tests`
    assert "invariant − more_examples: MH risk difference -0.75" in summary
    assert (tmp_path / "figures" / "silent_violation_m.png").exists()
