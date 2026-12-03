//! Near-real-time search: `IndexWriter::flush` + `IndexReader::reload_from_writer`.

use crate::collector::Count;
use crate::index::SegmentId;
use crate::indexer::NoMergePolicy;
use crate::query::TermQuery;
use crate::schema::{Field, IndexRecordOption, Schema, FAST, TEXT};
use crate::{
    Index, IndexReader, IndexSettings, IndexSortByField, IndexWriter, Order, ReloadPolicy, Term,
};

const HEAP: usize = 20_000_000;

fn text_schema() -> (Schema, Field) {
    let mut schema_builder = Schema::builder();
    let text = schema_builder.add_text_field("text", TEXT);
    (schema_builder.build(), text)
}

/// One indexing thread and no background merge: every flush is exactly one segment.
fn writer_of(index: &Index) -> IndexWriter {
    let writer: IndexWriter = index.writer_with_num_threads(1, HEAP).unwrap();
    writer.set_merge_policy(Box::new(NoMergePolicy));
    writer
}

fn manual_reader(index: &Index) -> IndexReader {
    index
        .reader_builder()
        .reload_policy(ReloadPolicy::Manual)
        .try_into()
        .unwrap()
}

fn count(reader: &IndexReader, field: Field, word: &str) -> usize {
    let query = TermQuery::new(Term::from_field_text(field, word), IndexRecordOption::Basic);
    reader.searcher().search(&query, &Count).unwrap()
}

fn segment_ids(reader: &IndexReader) -> Vec<SegmentId> {
    reader
        .searcher()
        .segment_readers()
        .iter()
        .map(|segment_reader| segment_reader.segment_id())
        .collect()
}

#[test]
fn flushed_documents_are_searchable_before_the_first_commit() {
    let (schema, text) = text_schema();
    let index = Index::create_in_ram(schema);
    let mut writer = writer_of(&index);
    let reader = manual_reader(&index);

    writer.add_document(doc!(text => "alpha")).unwrap();
    // pending in the writer: not even a segment yet
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 0);

    writer.flush().unwrap();
    // flushed, but the reader was not reloaded
    assert_eq!(count(&reader, text, "alpha"), 0);
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1);

    // nothing was published: the index has no committed segment
    assert!(index.searchable_segment_ids().unwrap().is_empty());
    // a plain reload is the last commit
    reader.reload().unwrap();
    assert_eq!(count(&reader, text, "alpha"), 0);
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1);

    writer.commit().unwrap();
    reader.reload().unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1);
    assert_eq!(reader.searcher().num_docs(), 1);
}

#[test]
fn flush_without_documents_creates_nothing() {
    let (schema, text) = text_schema();
    let index = Index::create_in_ram(schema);
    let mut writer = writer_of(&index);
    let reader = manual_reader(&index);

    writer.flush().unwrap();
    writer.flush().unwrap();
    reader.reload_from_writer(&writer).unwrap();
    assert!(segment_ids(&reader).is_empty());

    // the writer still works after empty flushes
    writer.add_document(doc!(text => "alpha")).unwrap();
    writer.flush().unwrap();
    writer.flush().unwrap();
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(segment_ids(&reader).len(), 1);
    assert_eq!(count(&reader, text, "alpha"), 1);
}

#[test]
fn flushes_add_up_with_the_committed_segments() {
    let (schema, text) = text_schema();
    let index = Index::create_in_ram(schema);
    let mut writer = writer_of(&index);
    let reader = manual_reader(&index);

    writer.add_document(doc!(text => "alpha")).unwrap();
    writer.add_document(doc!(text => "alpha beta")).unwrap();
    writer.commit().unwrap();

    writer.add_document(doc!(text => "alpha")).unwrap();
    writer.flush().unwrap();
    writer.add_document(doc!(text => "beta")).unwrap();
    writer.flush().unwrap();

    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(segment_ids(&reader).len(), 3);
    assert_eq!(reader.searcher().num_docs(), 4);
    assert_eq!(count(&reader, text, "alpha"), 3);
    assert_eq!(count(&reader, text, "beta"), 2);

    // the commit publishes exactly what the flushed view showed
    writer.commit().unwrap();
    reader.reload().unwrap();
    assert_eq!(segment_ids(&reader).len(), 3);
    assert_eq!(count(&reader, text, "alpha"), 3);
    assert_eq!(count(&reader, text, "beta"), 2);
    // and the view from the writer is now the same
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(reader.searcher().num_docs(), 4);
}

#[test]
fn several_indexing_threads_flush_every_document() {
    let (schema, text) = text_schema();
    let index = Index::create_in_ram(schema);
    let mut writer: IndexWriter = index.writer_with_num_threads(4, 4 * HEAP).unwrap();
    writer.set_merge_policy(Box::new(NoMergePolicy));
    let reader = manual_reader(&index);

    for round in 1..=3u64 {
        for _ in 0..500 {
            writer.add_document(doc!(text => "alpha")).unwrap();
        }
        writer.flush().unwrap();
        reader.reload_from_writer(&writer).unwrap();
        assert_eq!(reader.searcher().num_docs(), round * 500);
        assert_eq!(count(&reader, text, "alpha"), (round * 500) as usize);
    }
    writer.commit().unwrap();
    reader.reload().unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1500);
}

#[test]
fn a_delete_applies_to_the_segment_flushed_after_it() {
    let (schema, text) = text_schema();
    let index = Index::create_in_ram(schema);
    let mut writer = writer_of(&index);
    let reader = manual_reader(&index);

    writer.add_document(doc!(text => "alpha old")).unwrap();
    writer.delete_term(Term::from_field_text(text, "alpha"));
    writer.add_document(doc!(text => "alpha new")).unwrap();
    writer.flush().unwrap();

    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(reader.searcher().num_docs(), 1);
    assert_eq!(count(&reader, text, "alpha"), 1);
    assert_eq!(count(&reader, text, "old"), 0);
    assert_eq!(count(&reader, text, "new"), 1);

    writer.commit().unwrap();
    reader.reload().unwrap();
    assert_eq!(count(&reader, text, "old"), 0);
    assert_eq!(count(&reader, text, "new"), 1);
}

#[test]
fn a_delete_applies_to_older_segments_in_the_flushed_view() {
    let (schema, text) = text_schema();
    let index = Index::create_in_ram(schema);
    let mut writer = writer_of(&index);
    let reader = manual_reader(&index);

    // one committed segment, one flushed segment
    writer
        .add_document(doc!(text => "alpha committed"))
        .unwrap();
    writer
        .add_document(doc!(text => "gamma committed"))
        .unwrap();
    writer.commit().unwrap();
    writer.add_document(doc!(text => "alpha flushed")).unwrap();
    writer.flush().unwrap();

    // a delete with no flush after it: applied to both older segments
    writer.delete_term(Term::from_field_text(text, "alpha"));
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 0);
    assert_eq!(count(&reader, text, "gamma"), 1);
    assert_eq!(reader.searcher().num_docs(), 1);

    // the new version, flushed after the delete, is kept
    writer.add_document(doc!(text => "alpha new")).unwrap();
    writer.flush().unwrap();
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1);
    assert_eq!(count(&reader, text, "new"), 1);
    assert_eq!(count(&reader, text, "committed"), 1);

    // in memory only: the committed state still holds the deleted document
    reader.reload().unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1);
    assert_eq!(count(&reader, text, "committed"), 2);

    // a second view gives the same answer (the writer's own state was not advanced)
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1);
    assert_eq!(count(&reader, text, "new"), 1);

    // and the commit agrees with the view
    writer.commit().unwrap();
    reader.reload().unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1);
    assert_eq!(count(&reader, text, "new"), 1);
    assert_eq!(count(&reader, text, "committed"), 1);
    assert_eq!(reader.searcher().num_docs(), 2);
}

#[test]
fn a_rolled_back_delete_does_not_stick() {
    let (schema, text) = text_schema();
    let index = Index::create_in_ram(schema);
    let mut writer = writer_of(&index);
    let reader = manual_reader(&index);

    writer.add_document(doc!(text => "alpha")).unwrap();
    writer.commit().unwrap();
    writer.delete_term(Term::from_field_text(text, "alpha"));
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 0);

    writer.rollback().unwrap();
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1);
}

#[test]
fn rollback_drops_the_flushed_documents() {
    let (schema, text) = text_schema();
    let index = Index::create_in_ram(schema);
    let mut writer = writer_of(&index);
    let reader = manual_reader(&index);

    writer.add_document(doc!(text => "alpha")).unwrap();
    writer.commit().unwrap();
    writer.add_document(doc!(text => "alpha")).unwrap();
    writer.flush().unwrap();
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 2);

    writer.rollback().unwrap();
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1);
    reader.reload().unwrap();
    assert_eq!(count(&reader, text, "alpha"), 1);

    // the writer goes on from the commit
    writer.add_document(doc!(text => "alpha")).unwrap();
    writer.flush().unwrap();
    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(count(&reader, text, "alpha"), 2);
    writer.commit().unwrap();
    reader.reload().unwrap();
    assert_eq!(count(&reader, text, "alpha"), 2);
}

#[test]
fn a_merge_of_uncommitted_segments_keeps_the_flushed_view() {
    let (schema, text) = text_schema();
    let index = Index::create_in_ram(schema);
    let mut writer = writer_of(&index);
    let reader = manual_reader(&index);

    for _ in 0..3 {
        writer.add_document(doc!(text => "alpha")).unwrap();
        writer.flush().unwrap();
    }
    reader.reload_from_writer(&writer).unwrap();
    let before = reader.searcher();
    let ids = segment_ids(&reader);
    assert_eq!(ids.len(), 3);

    writer.merge(&ids).wait().unwrap();
    writer.garbage_collect_files().wait().unwrap();

    // a searcher taken before the merge still reads its three segments
    assert_eq!(before.num_docs(), 3);
    assert_eq!(
        before
            .search(
                &TermQuery::new(
                    Term::from_field_text(text, "alpha"),
                    IndexRecordOption::Basic
                ),
                &Count
            )
            .unwrap(),
        3
    );

    reader.reload_from_writer(&writer).unwrap();
    assert_eq!(segment_ids(&reader).len(), 1);
    assert_eq!(count(&reader, text, "alpha"), 3);
    // still nothing published
    assert!(index.searchable_segment_ids().unwrap().is_empty());

    writer.commit().unwrap();
    reader.reload().unwrap();
    assert_eq!(segment_ids(&reader).len(), 1);
    assert_eq!(count(&reader, text, "alpha"), 3);
}

#[test]
fn a_sorted_index_flushes_sorted_segments() {
    let mut schema_builder = Schema::builder();
    let text = schema_builder.add_text_field("text", TEXT);
    let position = schema_builder.add_u64_field("position", FAST);
    let index = Index::builder()
        .schema(schema_builder.build())
        .settings(IndexSettings {
            sort_by_field: Some(IndexSortByField {
                field: "position".to_string(),
                order: Order::Asc,
            }),
            ..Default::default()
        })
        .create_in_ram()
        .unwrap();
    let mut writer = writer_of(&index);
    let reader = manual_reader(&index);

    for value in [3u64, 1, 2] {
        writer
            .add_document(doc!(text => "alpha", position => value))
            .unwrap();
    }
    writer.flush().unwrap();
    reader.reload_from_writer(&writer).unwrap();

    let searcher = reader.searcher();
    assert_eq!(searcher.segment_readers().len(), 1);
    let column = searcher
        .segment_reader(0)
        .fast_fields()
        .u64("position")
        .unwrap();
    let values: Vec<u64> = (0..3).map(|doc| column.first(doc).unwrap()).collect();
    assert_eq!(values, vec![1, 2, 3]);
    assert_eq!(count(&reader, text, "alpha"), 3);
}

#[cfg(feature = "mmap")]
mod on_disk {
    use super::*;

    #[test]
    fn a_dropped_writer_leaves_only_the_commit() {
        let (schema, text) = text_schema();
        let dir = tempfile::tempdir().unwrap();
        {
            let index = Index::create_in_dir(dir.path(), schema).unwrap();
            let mut writer = writer_of(&index);
            let reader = manual_reader(&index);
            writer.add_document(doc!(text => "alpha")).unwrap();
            writer.commit().unwrap();
            writer.add_document(doc!(text => "alpha")).unwrap();
            writer.flush().unwrap();
            reader.reload_from_writer(&writer).unwrap();
            assert_eq!(count(&reader, text, "alpha"), 2);
            // no commit: the same state a crash leaves on disk
        }
        let index = Index::open_in_dir(dir.path()).unwrap();
        let reader = manual_reader(&index);
        assert_eq!(count(&reader, text, "alpha"), 1);

        // a new writer sees only the commit, cleans up, and goes on
        let mut writer = writer_of(&index);
        reader.reload_from_writer(&writer).unwrap();
        assert_eq!(count(&reader, text, "alpha"), 1);
        writer.garbage_collect_files().wait().unwrap();
        writer.add_document(doc!(text => "alpha")).unwrap();
        writer.commit().unwrap();
        reader.reload().unwrap();
        assert_eq!(count(&reader, text, "alpha"), 2);
    }

    #[test]
    fn a_flushed_searcher_survives_a_commit_and_a_merge() {
        let (schema, text) = text_schema();
        let dir = tempfile::tempdir().unwrap();
        let index = Index::create_in_dir(dir.path(), schema).unwrap();
        let mut writer = writer_of(&index);
        let reader = manual_reader(&index);

        for _ in 0..3 {
            writer.add_document(doc!(text => "alpha")).unwrap();
            writer.flush().unwrap();
        }
        reader.reload_from_writer(&writer).unwrap();
        let before = reader.searcher();
        let ids = segment_ids(&reader);
        assert_eq!(ids.len(), 3);

        writer.commit().unwrap();
        writer.merge(&ids).wait().unwrap();
        writer.garbage_collect_files().wait().unwrap();

        let query = TermQuery::new(
            Term::from_field_text(text, "alpha"),
            IndexRecordOption::Basic,
        );
        assert_eq!(before.search(&query, &Count).unwrap(), 3);

        reader.reload().unwrap();
        assert_eq!(segment_ids(&reader).len(), 1);
        assert_eq!(count(&reader, text, "alpha"), 3);
    }
}
