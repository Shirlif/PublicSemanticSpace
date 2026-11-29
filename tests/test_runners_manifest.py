"""Static check that Makefile result entries write a provenance manifest."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from pss.eval.manifest import MANIFEST_NAME, auto_manifest

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = ROOT / "scripts" / "check_runners_manifest.py"

_spec = importlib.util.spec_from_file_location("check_runners_manifest", _SCRIPT)
checkers = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = checkers
_spec.loader.exec_module(checkers)


def _module(root: Path, module: str, text: str = "") -> Path:
    path = root.joinpath(*module.split(".")).with_suffix(".py")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _makefile(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "Makefile"
    path.write_text(body, encoding="utf-8")
    return path


def test_check_reports_pass_exempt_and_missing(tmp_path):
    _module(tmp_path, "pkg.with_manifest", "from pss.eval.manifest import write_manifest\n")
    _module(tmp_path, "pkg.runner", "print('no provenance')\n")
    _module(tmp_path, "pkg.generator", "print('fixture generator')\n")
    makefile = _makefile(
        tmp_path,
        "\n".join(
            [
                "ok:",
                "\tpython -m pkg.with_manifest --out eval/results/a",
                "missing:",
                "\tpython -m pkg.runner --out eval/results/b",
                "exempt:",
                "\tpython -m pkg.generator --out eval/results/c",
                "",
            ]
        ),
    )

    results = checkers.check(
        makefile,
        tmp_path,
        exemptions={"pkg.generator": "test fixture generator"},
    )
    by_module = {result.module: result.status for result in results}

    assert by_module == {
        "pkg.with_manifest": checkers.PASS,
        "pkg.runner": checkers.MISSING,
        "pkg.generator": checkers.EXEMPT,
    }
    assert checkers.main(["--makefile", str(makefile), "--root", str(tmp_path)]) == 1


def test_check_exit_zero_when_everything_is_covered(tmp_path):
    _module(tmp_path, "pkg.with_manifest", "import pss.eval.manifest  # write_manifest\n")
    _module(tmp_path, "pkg.download", "print('download')\n")
    makefile = _makefile(
        tmp_path,
        "\n".join(
            [
                "ok:",
                "\tpython -m pkg.with_manifest --out eval/results/a",
                "exempt:",
                "\tpython -m pkg.download --out eval/results/b",
                "",
            ]
        ),
    )
    # Reuse a real exemption name by rewriting the Makefile module name; the
    # exemption table is global.
    exempt_module = "pss.rd2.public.scripts.download_smoke"
    _module(tmp_path, exempt_module, "print('download')\n")
    makefile.write_text(
        "\n".join(
            [
                "ok:",
                "\tpython -m pkg.with_manifest --out eval/results/a",
                "exempt:",
                f"\tpython -m {exempt_module} --out eval/results/b",
                "",
            ]
        ),
        encoding="utf-8",
    )

    assert checkers.main(["--makefile", str(makefile), "--root", str(tmp_path)]) == 0


def test_source_eval_results_reference_counts_as_result_writer(tmp_path):
    # No --out argument, but the module writes eval/results by default.
    _module(tmp_path, "pkg.default_out", 'OUT = "eval/results/default"\n')
    makefile = _makefile(tmp_path, "run:\n\tpython -m pkg.default_out\n")

    results = checkers.check(makefile, tmp_path, exemptions={})

    assert [result.status for result in results] == [checkers.MISSING]


def test_non_result_entries_are_skipped(tmp_path):
    _module(tmp_path, "pkg.data_gen", "print('writes data/ only')\n")
    makefile = _makefile(
        tmp_path,
        "\n".join(
            [
                "test:",
                "\tpython -m pytest tests/",
                "data:",
                "\tpython -m pkg.data_gen --out data/v1",
                "",
            ]
        ),
    )

    results = checkers.check(makefile, tmp_path, exemptions={})

    assert results == []


def test_missing_module_source_is_missing_when_entry_writes_results(tmp_path):
    makefile = _makefile(
        tmp_path, "run:\n\tpython -m pkg.does_not_exist --out eval/results/x\n"
    )

    results = checkers.check(makefile, tmp_path, exemptions={})

    assert [result.status for result in results] == [checkers.MISSING]
    assert "source not found" in results[0].detail


def test_repeated_makefile_entries_are_deduplicated(tmp_path):
    _module(tmp_path, "pkg.runner", "print('no provenance')\n")
    makefile = _makefile(
        tmp_path,
        "\n".join(
            [
                "a:",
                "\tpython -m pkg.runner --out eval/results/a",
                "b:",
                "\tpython -m pkg.runner --out eval/results/b",
                "",
            ]
        ),
    )

    results = checkers.check(makefile, tmp_path, exemptions={})

    assert len(results) == 1
    assert results[0].module == "pkg.runner"


def test_exemption_without_reason_is_rejected(tmp_path):
    _module(tmp_path, "pkg.generator", "")
    makefile = _makefile(tmp_path, "exempt:\n\tpython -m pkg.generator --out eval/results/x\n")

    try:
        checkers.check(makefile, tmp_path, exemptions={"pkg.generator": "  "})
    except ValueError as exc:
        assert "no reason" in str(exc)
    else:  # pragma: no cover - the assertion above is the test
        raise AssertionError("blank exemption reason was accepted")


def test_checker_accepts_auto_manifest(tmp_path):
    _module(tmp_path, "pkg.auto", "from pss.eval.manifest import auto_manifest\n")
    makefile = _makefile(tmp_path, "run:\n\tpython -m pkg.auto --out eval/results/x\n")

    results = checkers.check(makefile, tmp_path, exemptions={})

    assert [result.status for result in results] == [checkers.PASS]


def test_auto_manifest_writes_mode_auto(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "eval" / "results"
    results.mkdir(parents=True)

    argv = ["--seed", "3", "--seeds", "4", "5", "--device", "cpu"]
    finalize = auto_manifest(argv=argv)

    run = results / "run_a"
    run.mkdir()
    (run / "results.json").write_text("{}", encoding="utf-8")
    finalize()

    manifest = json.loads((run / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["mode"] == "auto"
    assert manifest["seeds"] == [3, 4, 5]
    assert manifest["config"]["argv"] == argv
    assert manifest["inputs"] == []
    assert {"git", "python", "platform", "packages"} <= set(manifest)


def test_auto_manifest_does_not_overwrite_explicit_manifest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "eval" / "results"
    run = results / "run_b"
    run.mkdir(parents=True)
    (run / "data.json").write_text("{}", encoding="utf-8")

    finalize = auto_manifest(argv=[])

    explicit = {"explicit": True}
    (run / MANIFEST_NAME).write_text(json.dumps(explicit), encoding="utf-8")
    # New file changes the top-level directory signature, so the finalizer
    # would consider it "changed"; the existing manifest must still win.
    (run / "later.json").write_text("{}", encoding="utf-8")
    finalize()

    assert json.loads((run / MANIFEST_NAME).read_text(encoding="utf-8")) == explicit


def test_auto_manifest_without_results_dir_is_a_noop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    finalize = auto_manifest(argv=[])
    finalize()  # must not raise or create eval/results
    assert not (tmp_path / "eval").exists()
