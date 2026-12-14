# tests/test_fetch_structures.py
import json
import types

from caddack.fetch import fetch_structures as fs


class DummyResp:
    def __init__(self, code, text="", json_data=None):
        self.status_code = code
        self.text = text
        self._json = json_data or {}
    def json(self): return self._json
    def iter_content(self, chunk_size=8192):
        yield b"ATOM  "  # minimal payload

def test_fetch_pdb_file_writes_under_repo_root(monkeypatch, tmp_path):
    def fake_get(url, *, timeout, stream=False, headers=None):
        return DummyResp(200, text="ATOM")
    monkeypatch.setattr(fs, "_get", fake_get)

    fs.REPO_ROOT = tmp_path
    out = fs.fetch_pdb_file("1CRN")
    assert out["error"] is None
    assert (tmp_path / "data" / "raw" / "pdb" / "1CRN.pdb").exists()

def test_full_run_emits_files_and_index(monkeypatch, tmp_path, capsys):
    # mock all endpoints, distinguishing molecule vs activity ChEMBL routes
    def fake_get(url, *, timeout, stream=False, headers=None):
        if "activity" in url:
            return DummyResp(200, json_data={"activities": [{"pchembl_value": "7.0"}]})
        if "molecule/" in url:
            return DummyResp(200, json_data={"molecule_structures": {"canonical_smiles": "CCO"}})
        if url.endswith(".fasta"):
            return DummyResp(200, text=">hdr\nSEQUENCE")
        if url.endswith(".pdb"):
            return DummyResp(200, text="ATOM")
        return DummyResp(404)
    monkeypatch.setattr(fs, "_get", fake_get)

    fs.REPO_ROOT = tmp_path

    args = types.SimpleNamespace(
        chembl=["CHEMBL25"],
        chembl_target=None,     # no bulk target harvest
        chembl_ids_file=None,
        uniprot=["P00734"],
        pdb=["1CRN"],
        pdb_fmt="pdb",
        pdb_outdir=None,        # default: <REPO_ROOT>/data/raw/pdb
        emit_mols_csv=str(tmp_path / "data" / "raw" / "mols.csv"),
        out=str(tmp_path / "data" / "processed" / "fetch_index.json"),
    )

    fs.run(args)

    # Check files exist
    smi = tmp_path / "data" / "raw" / "chembl" / "CHEMBL25.smi"
    fasta = tmp_path / "data" / "raw" / "uniprot" / "P00734.fasta"
    pdbf = tmp_path / "data" / "raw" / "pdb" / "1CRN.pdb"
    mols = tmp_path / "data" / "raw" / "mols.csv"
    index = tmp_path / "data" / "processed" / "fetch_index.json"

    assert smi.exists() and fasta.exists() and pdbf.exists()
    assert mols.exists() and index.exists()

    # Validate index JSON
    data = json.loads(index.read_text(encoding="utf-8"))
    assert data["meta"]["ok"] is True
    assert "chembl" in data and "uniprot" in data and "pdb" in data
    assert data["chembl"]["CHEMBL25"]["smiles_path"].endswith("CHEMBL25.smi")
    assert data["uniprot"]["P00734"]["fasta_path"].endswith("P00734.fasta")
    assert data["pdb"]["1CRN"]["path"].endswith("1CRN.pdb")

    # Validate mols.csv content
    txt = mols.read_text(encoding="utf-8").strip().splitlines()
    assert txt[0].strip() == "SMILES,chembl_id,pIC50"
    assert "CCO,CHEMBL25" in txt[1]


# --- the exit code must agree with meta.ok -----------------------------------
# run() computed ok=False and recorded the errors, then returned None, so a run
# that downloaded nothing exited 0 and printed nothing. The README's Quickstart
# chains commands, so the next one trained against a file that never appeared.

def _args(tmp_path, **over):
    base = dict(
        chembl=[], chembl_target=None, chembl_ids_file=None,
        uniprot=[], pdb=["1CRN"], pdb_fmt="pdb",
        pdb_outdir=str(tmp_path / "pdb"), emit_mols_csv=None,
        out=str(tmp_path / "index.json"),
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def test_a_failed_download_exits_non_zero(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fs, "_get",
                        lambda url, *, timeout, stream=False, headers=None: DummyResp(404))
    fs.REPO_ROOT = tmp_path

    rc = fs.run(_args(tmp_path))

    assert rc == 1, "a run that fetched nothing must not report success"
    data = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert data["meta"]["ok"] is False
    # and it must say so where a person or a shell will see it
    assert "failed" in capsys.readouterr().err


def test_a_successful_download_exits_zero(monkeypatch, tmp_path):
    monkeypatch.setattr(fs, "_get",
                        lambda url, *, timeout, stream=False, headers=None:
                        DummyResp(200, text="ATOM"))
    fs.REPO_ROOT = tmp_path

    rc = fs.run(_args(tmp_path))

    assert rc == 0
    data = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert data["meta"]["ok"] is True


def test_a_partial_failure_also_exits_non_zero(monkeypatch, tmp_path):
    """Two requested, one served: the index records the gap, so the code should."""
    def fake_get(url, *, timeout, stream=False, headers=None):
        return DummyResp(200, text="ATOM") if "1CRN" in url else DummyResp(404)

    monkeypatch.setattr(fs, "_get", fake_get)
    fs.REPO_ROOT = tmp_path

    rc = fs.run(_args(tmp_path, pdb=["1CRN", "9ZZZ"]))

    assert rc == 1
    data = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert data["pdb"]["1CRN"] is not None and data["pdb"]["9ZZZ"] is None
