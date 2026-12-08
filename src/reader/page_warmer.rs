//! Warming a memory-mapped index's files into the OS page cache.
//!
//! A `MmapDirectory` reads nothing up front: the first query that touches a
//! page of a file waits on the disk for it (a page fault). [`PageWarmer`] is
//! a [`Warmer`] that reads every page of chosen segment files right after the
//! reader opens or reloads, on a background thread, so the first query finds
//! them in memory. It runs no query and changes nothing.

use std::collections::HashSet;
use std::sync::Mutex;
use std::thread;

use super::Warmer;
use crate::directory::Directory;
use crate::index::{SegmentComponent, SegmentId};
use crate::{Searcher, SearcherGeneration};

/// Size of the step between two reads: one byte per page faults every page in
/// (pages larger than this are read more than once, which costs nothing).
const PAGE: usize = 4096;

/// A [`Warmer`] that reads every page of the chosen segment files of each new
/// searcher generation, on a background thread. A segment is read once: a
/// reload warms only the segments it has not seen (nothing when none is new).
///
/// ```rust,ignore
/// let warmer: Arc<dyn Warmer> = Arc::new(PageWarmer::new(PageWarmer::dictionary_components()));
/// let reader = index.reader_builder().warmers(vec![Arc::downgrade(&warmer)]).try_into()?;
/// ```
///
/// Keep the `Arc` alive as long as the reader: the reader only holds a weak
/// reference.
pub struct PageWarmer {
    components: Vec<SegmentComponent>,
    /// Segments already warmed (or being warmed), pruned to the live ones.
    seen: Mutex<HashSet<SegmentId>>,
}

impl PageWarmer {
    /// A warmer of the given segment components. A file a segment does not have
    /// (positions on a field without them, a custom component) is skipped.
    pub fn new(components: Vec<SegmentComponent>) -> PageWarmer {
        PageWarmer {
            components,
            seen: Mutex::default(),
        }
    }

    /// The files nearly every query reads and that are small next to the
    /// postings: term dictionaries, fast fields and field norms.
    pub fn dictionary_components() -> Vec<SegmentComponent> {
        vec![
            SegmentComponent::Terms,
            SegmentComponent::FastFields,
            SegmentComponent::FieldNorms,
        ]
    }

    /// The components this warmer reads.
    pub fn components(&self) -> &[SegmentComponent] {
        &self.components
    }
}

impl Warmer for PageWarmer {
    fn warm(&self, searcher: &Searcher) -> crate::Result<()> {
        let new: Vec<usize> = {
            let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
            (searcher.segment_readers().iter().enumerate())
                .filter(|(_, segment)| seen.insert(segment.segment_id()))
                .map(|(ord, _)| ord)
                .collect()
        };
        if new.is_empty() {
            return Ok(());
        }
        // a reload waits for its warmers: the reading goes to its own thread,
        // which holds the searcher (and so its files) until it is done; a
        // thread that cannot start only leaves the files cold
        let searcher = searcher.clone();
        let components = self.components.clone();
        let _ = thread::Builder::new()
            .name("tantivy-page-warmer".to_string())
            .spawn(move || {
                for ord in new {
                    warm_segment(&searcher, ord, &components);
                }
            });
        Ok(())
    }

    fn garbage_collect(&self, live_generations: &[&SearcherGeneration]) {
        let live: HashSet<SegmentId> = live_generations
            .iter()
            .flat_map(|generation| generation.segments().keys().copied())
            .collect();
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        seen.retain(|id| live.contains(id));
    }
}

/// Reads every page of the given components of every segment of `searcher`,
/// on the calling thread. Returns the number of bytes covered. A file that
/// does not exist or cannot be read is skipped.
pub fn warm_pages(searcher: &Searcher, components: &[SegmentComponent]) -> u64 {
    (0..searcher.segment_readers().len())
        .map(|ord| warm_segment(searcher, ord, components))
        .sum()
}

/// [`warm_pages`] for the segment of ordinal `ord`.
fn warm_segment(searcher: &Searcher, ord: usize, components: &[SegmentComponent]) -> u64 {
    let index = searcher.index();
    let directory = index.directory();
    let segment = searcher.segment_reader(ord as u32);
    let meta = index.new_segment_meta(segment.segment_id(), segment.max_doc());
    let mut total = 0;
    for component in components {
        let path = meta.relative_path(component.clone());
        let Ok(file) = directory.open_read(&path) else {
            continue;
        };
        let Ok(bytes) = file.read_bytes() else {
            continue;
        };
        total += touch_pages(bytes.as_slice());
    }
    total
}

/// Reads one byte of every page of `bytes`. Returns its length.
fn touch_pages(bytes: &[u8]) -> u64 {
    let mut sum = 0u8;
    for page in bytes.chunks(PAGE) {
        sum = sum.wrapping_add(page[0]);
    }
    std::hint::black_box(sum);
    bytes.len() as u64
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::schema::{Schema, FAST, TEXT};
    use crate::{Index, IndexWriter, ReloadPolicy};

    fn sample() -> (tempfile::TempDir, Index) {
        let dir = tempfile::tempdir().unwrap();
        let mut schema = Schema::builder();
        let text = schema.add_text_field("text", TEXT);
        let num = schema.add_u64_field("num", FAST);
        let index = Index::create_in_dir(dir.path(), schema.build()).unwrap();
        let mut writer: IndexWriter = index.writer_for_tests().unwrap();
        for i in 0..100u64 {
            writer
                .add_document(doc!(text => "alpha beta", num => i))
                .unwrap();
        }
        writer.commit().unwrap();
        (dir, index)
    }

    #[test]
    fn warm_pages_reads_the_chosen_files() {
        let (_dir, index) = sample();
        let searcher = index.reader().unwrap().searcher();
        let small = warm_pages(&searcher, &PageWarmer::dictionary_components());
        let all = warm_pages(
            &searcher,
            &[
                SegmentComponent::Terms,
                SegmentComponent::FastFields,
                SegmentComponent::FieldNorms,
                SegmentComponent::Postings,
                SegmentComponent::Positions,
                SegmentComponent::Custom("missing".to_string()),
            ],
        );
        assert!(small > 0 && all > small, "{small} {all}");
    }

    #[test]
    fn a_reader_with_a_page_warmer_searches_as_before() {
        let (_dir, index) = sample();
        let warmer: Arc<dyn Warmer> =
            Arc::new(PageWarmer::new(PageWarmer::dictionary_components()));
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .warmers(vec![Arc::downgrade(&warmer)])
            .try_into()
            .unwrap();
        reader.reload().unwrap();
        let text = index.schema().get_field("text").unwrap();
        let query = crate::query::TermQuery::new(
            crate::Term::from_field_text(text, "beta"),
            crate::schema::IndexRecordOption::Basic,
        );
        let count = reader
            .searcher()
            .search(&query, &crate::collector::Count)
            .unwrap();
        assert_eq!(count, 100);
    }

    #[test]
    fn a_segment_is_warmed_once() {
        let (_dir, index) = sample();
        let searcher = index.reader().unwrap().searcher();
        let warmer = PageWarmer::new(PageWarmer::dictionary_components());
        warmer.warm(&searcher).unwrap();
        let seen = warmer.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), searcher.segment_readers().len());
        warmer.warm(&searcher).unwrap();
        assert_eq!(*warmer.seen.lock().unwrap(), seen);
        warmer.garbage_collect(&[]);
        assert!(warmer.seen.lock().unwrap().is_empty());
    }
}
