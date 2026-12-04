from retrieval.chunking import chunk_all, chunk_document, slugify


def test_slugify():
    assert slugify("24 to 48 hours before departure") == "24-to-48-hours-before-departure"
    assert slugify("Tolls, parking and permits") == "tolls-parking-and-permits"


def test_chunk_document_splits_on_h2_and_keeps_heading():
    md = "# Title\n\nIntro text.\n\n## First rule\n\nBody one.\n\n## Second rule\n\nBody two.\n"
    chunks = chunk_document(md, "x.md")
    assert [c["chunk_id"] for c in chunks] == ["x.md#overview", "x.md#first-rule", "x.md#second-rule"]
    assert chunks[1]["text"].startswith("First rule\n")
    assert chunks[0]["doc_title"] == "Title"


def test_duplicate_headings_get_unique_ids():
    chunks = chunk_document("## A\n\nx\n\n## A\n\ny\n", "d.md")
    assert [c["chunk_id"] for c in chunks] == ["d.md#a", "d.md#a-2"]


def test_policy_chunk_ids_are_unique():
    ids = [c["chunk_id"] for c in chunk_all()]
    assert len(ids) == len(set(ids)) > 20
