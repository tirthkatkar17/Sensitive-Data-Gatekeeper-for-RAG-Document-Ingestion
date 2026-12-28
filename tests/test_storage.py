import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex

from gatekeeper.models import ClearanceLevel
from gatekeeper.storage import PgVectorStore, allowed_clearances


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        (ClearanceLevel.PUBLIC, ("public",)),
        (ClearanceLevel.INTERNAL, ("public", "internal")),
        (ClearanceLevel.CONFIDENTIAL, ("public", "internal", "confidential")),
        (
            ClearanceLevel.RESTRICTED,
            ("public", "internal", "confidential", "restricted"),
        ),
    ],
)
def test_clearance_filter_only_includes_levels_within_caller_clearance(level, expected):
    assert allowed_clearances(level) == expected


def test_vector_search_sql_includes_clearance_filter():
    store = PgVectorStore("postgresql+psycopg://unused", dimension=3)
    distance = store.chunks.c.embedding.cosine_distance([0.1, 0.2, 0.3])
    statement = (
        store.chunks.select()
        .where(
            store.chunks.c.clearance.in_(
                allowed_clearances(ClearanceLevel.INTERNAL)
            )
        )
        .order_by(distance)
        .limit(5)
    )

    compiled = statement.compile(dialect=postgresql.dialect())
    sql = str(compiled)

    assert "gatekeeper_chunks.clearance IN" in sql
    assert "gatekeeper_chunks.embedding <=> " in sql
    assert tuple(compiled.params["clearance_1"]) == ("public", "internal")


def test_vector_store_declares_cosine_hnsw_index():
    store = PgVectorStore("postgresql+psycopg://unused", dimension=3)
    index = next(
        index
        for index in store.chunks.indexes
        if index.name == "ix_gatekeeper_chunks_embedding_hnsw"
    )

    sql = str(CreateIndex(index).compile(dialect=postgresql.dialect()))

    assert "USING hnsw (embedding vector_cosine_ops)" in sql


def test_vector_store_rejects_mismatched_embedding_counts_and_dimensions():
    store = PgVectorStore("postgresql+psycopg://unused", dimension=3)

    with pytest.raises(ValueError, match="exactly one embedding"):
        store.replace_document(None, ClearanceLevel.PUBLIC, [], [[1.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="3 dimensions"):
        store.search([1.0, 0.0], ClearanceLevel.PUBLIC)
