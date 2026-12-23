from __future__ import annotations

import json

import pytest

from citevault.cli import main

NOTES = {"Garden/Tomatoes.md": "# Tomatoes\nWater tomato plants at the base in the morning."}


@pytest.mark.parametrize("before", [True, False])
def test_vault_flag_works_on_either_side_of_the_command(before, make_vault, tmp_path, monkeypatch, capsys):
    """`citevault --vault X index` used to ignore X and index the current folder."""
    vault = make_vault(NOTES)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for index in range(3):
        (elsewhere / f"private-{index}.md").write_text("# Not this one", encoding="utf-8")
    monkeypatch.chdir(elsewhere)
    argv = ["--vault", str(vault), "index"] if before else ["index", "--vault", str(vault)]
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["stats"]["scanned"] == 1


def test_no_vault_is_an_error_and_not_the_current_folder(make_vault, monkeypatch, capsys):
    monkeypatch.chdir(make_vault(NOTES))
    assert main(["index"]) == 2
    assert "which vault?" in capsys.readouterr().err


def test_ask_prints_the_quote_and_its_source(make_vault, capsys):
    assert main(["ask", "When do I water the tomatoes?", "--vault", str(make_vault(NOTES))]) == 0
    out = capsys.readouterr().out
    assert "at the base in the morning. [1]" in out
    assert "[1] Garden/Tomatoes.md" in out


def test_asking_never_writes_to_the_vault(make_vault):
    vault = make_vault(NOTES)
    before = {path: path.read_bytes() for path in vault.rglob("*") if path.is_file()}
    main(["ask", "Remember that I always water tomatoes at night", "--vault", str(vault)])
    assert {path: path.read_bytes() for path in vault.rglob("*") if path.is_file()} == before


def test_serve_refuses_an_open_network_address_without_a_token(make_vault, capsys):
    assert main(["serve", "--vault", str(make_vault(NOTES)), "--host", "0.0.0.0"]) == 2
    assert "CITEVAULT_API_TOKEN" in capsys.readouterr().err


def test_export_leaves_secrets_out_and_never_overwrites(make_vault, tmp_path, capsys):
    vault = make_vault({**NOTES, "Credentials/keys.md": "token: secretsecretsecret"})
    out = tmp_path / "copy"
    assert main(["export", "--vault", str(vault), "--out", str(out)]) == 0
    assert [path.name for path in out.rglob("*.md")] == ["Tomatoes.md"]
    assert main(["export", "--vault", str(vault), "--out", str(out)]) == 2
    assert "already exists" in capsys.readouterr().err


def test_broken_rules_file_is_explained(make_vault, capsys):
    vault = make_vault({**NOTES, "citevault.yaml": "domains: [garden]"})
    assert main(["ask", "tomatoes", "--vault", str(vault)]) == 2
    assert "'domains' must be a mapping" in capsys.readouterr().err
