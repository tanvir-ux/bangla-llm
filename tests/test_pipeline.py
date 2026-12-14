import json
from pathlib import Path

from bangla_llm.data.pipeline import pipeline_config_from_dict, run_pipeline
from bangla_llm.data.sources import load_catalog, resolve_source
from bangla_llm.yaml_util import load_yaml


def _ids(output_dir: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for path in sorted((output_dir / "shards").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            found[row["id"]] = row["text"]
    return found


def test_sample_pipeline_end_to_end(tmp_path: Path):
    raw = load_yaml("configs/data/sample.yaml")
    raw["output_dir"] = str(tmp_path)
    manifest = run_pipeline(pipeline_config_from_dict(raw))
    kept = _ids(tmp_path)
    assert "en-01" not in kept
    assert "short-01" not in kept
    assert "empty-01" not in kept
    assert "rep-01" not in kept
    assert "url-01" not in kept
    assert "digit-01" not in kept
    assert "bn-03" in kept
    assert "bn-03-dup" not in kept
    assert "bn-01" in kept
    assert "bn-01-near" not in kept
    assert "১৯৭১" in kept["digits-keep"]
    assert "1971" not in kept["digits-keep"]
    assert "\u200c" in kept["joiner-01"]
    assert "\u200b" not in kept["zwsp-01"]
    assert "বাংলাদেশের" in kept["zwsp-01"]
    assert manifest["stats"]["output_docs"] == len(kept)
    assert manifest["stats"]["dropped_exact"] >= 1
    assert manifest["stats"]["dropped_near"] >= 1
    assert len(list((tmp_path / "shards").glob("*.jsonl"))) >= 2
    card = (tmp_path / "dataset_card.md").read_text(encoding="utf-8")
    assert "bangla-sample-smoke" in card
    assert "CC BY-SA" not in card  # fixture is not Wikipedia
    assert "Original short texts" in card
    assert (tmp_path / "manifest.json").is_file()


def test_data_sources_doc_names_the_catalogue():
    text = Path("docs/data_sources.md").read_text(encoding="utf-8")
    for name in load_catalog():
        assert name in text


def test_catalogue_licences_and_gated_guard():
    catalog = load_catalog()
    assert catalog["wikipedia_bn"]["enabled"] is True
    assert "CC BY-SA 3.0" in catalog["wikipedia_bn"]["license"]
    assert "Common Crawl" in catalog["oscar_2301_bn"]["license"]
    assert catalog["oscar_2301_bn"]["license_review_required"] is True
    assert catalog["culturax_bn"]["license_review_required"] is True
    try:
        resolve_source({"catalog": "oscar_2301_bn"}, catalog)
    except ValueError as exc:
        assert "acknowledge_license" in str(exc)
    else:
        raise AssertionError("gated source was resolved without acknowledgement")
    allowed = resolve_source({"catalog": "oscar_2301_bn", "acknowledge_license": True}, catalog)
    assert allowed["kind"] == "huggingface"


def test_web_crawl_config_is_refused_until_acknowledged():
    raw = load_yaml("configs/data/web_crawl_bn.yaml")
    try:
        run_pipeline(pipeline_config_from_dict(raw))
    except ValueError as exc:
        assert "acknowledge_license" in str(exc)
    else:
        raise AssertionError("web crawl config ran without a licence acknowledgement")
