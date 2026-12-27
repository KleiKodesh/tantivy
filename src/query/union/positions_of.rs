//! The positions of several terms in docs that are known, read a batch of docs at a time.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rayon::prelude::*;

use super::term_lists::{gallop, on_a_pool, ListBuffers, ListPlace, LongList, PostingsRead};
use super::TermLists;
use crate::DocId;

/// Lists read one after the other by one thread. (The crate's tests: a few.)
static PART_LISTS: AtomicUsize = AtomicUsize::new(if cfg!(test) { 4 } else { 64 });

/// From so many docs times lists on, a batch is read in parts on the current rayon pool: a list
/// takes some hundred nanoseconds, more with many docs.
static PARALLEL_FROM: AtomicUsize = AtomicUsize::new(if cfg!(test) { 2 } else { 1 << 17 });

/// The merged positions of several terms ([`TermLists`]) in docs that are known: found by other,
/// rarer words. A [`DocUnion`](super::DocUnion) reads what its lists have from one doc asked to the
/// next; a union of thousands of terms has postings in most docs, and for few docs far apart nearly
/// all of that is read for nothing. Here the docs are given a batch at a time
/// ([`read`](Self::read)). Each list is gone through once a batch, side by side with the docs: only
/// its blocks that may hold one of them are decoded, the frequencies only of a block that does, and
/// the positions in the list's order, so that a block of them is decoded once.
pub struct PositionsOf {
    lists: Arc<TermLists>,
    /// Where the next batch goes on in each longer list, and in the short lists' postings.
    places: Box<[ListPlace]>,
    short_at: usize,
    /// The last batch's positions, one doc after the other, and where each doc's end.
    positions: Vec<u32>,
    ends: Vec<usize>,
    postings: PostingsRead,
    part: usize,
}

/// What the lists of one part have in a batch.
#[derive(Default)]
struct Part {
    /// The docs found, by their place in the batch, one list after the other, and how many
    /// positions each has.
    docs: Vec<(u32, u32)>,
    positions: Vec<u32>,
    postings: u64,
}

impl PositionsOf {
    /// Over `lists`, opened with positions ([`TermLists::open_places`] is enough).
    pub fn new(lists: Arc<TermLists>) -> PositionsOf {
        PositionsOf {
            places: lists.long.iter().map(ListPlace::first_of).collect(),
            lists,
            short_at: 0,
            positions: Vec::new(),
            ends: Vec::new(),
            postings: PostingsRead::default(),
            part: PART_LISTS.load(Ordering::Relaxed).max(1),
        }
    }

    /// Whether a batch of so many docs is read in parts by a thread of a rayon pool. (One of no
    /// pool reads it alone.)
    pub fn reads_in_parts(&self, docs: usize) -> bool {
        let lists = self.places.len();
        lists > self.part && docs.saturating_mul(lists) >= PARALLEL_FROM.load(Ordering::Relaxed)
    }

    /// Reads the positions of `docs`, in ascending order and after those of the batch before.
    /// False, and there are none, when `is_cancelled` said so (asked before each list, on any
    /// thread).
    pub fn read(&mut self, docs: &[DocId], is_cancelled: &(dyn Fn() -> bool + Sync)) -> bool {
        self.positions.clear();
        self.ends.clear();
        let is_split = self.reads_in_parts(docs.len()) && on_a_pool();
        let read = |(places, lists): (&mut [ListPlace], &[LongList])| {
            let mut part = Part::default();
            let mut buffers = ListBuffers::default();
            for (place, list) in places.iter_mut().zip(lists) {
                if is_cancelled() {
                    return None;
                }
                buffers.start_list();
                list.read_positions_of(place, docs, &mut buffers, |doc, positions| {
                    let before = part.positions.len();
                    positions.append_to(&mut part.positions);
                    let count = part.positions.len() - before;
                    part.docs.push((doc as u32, count as u32));
                });
            }
            part.postings = buffers.postings + part.docs.len() as u64;
            Some(part)
        };
        let lists = &self.lists.long;
        let parts: Option<Vec<Part>> = if is_split {
            let places = self.places.par_chunks_mut(self.part);
            places.zip(lists.par_chunks(self.part)).map(read).collect()
        } else {
            let places = self.places.chunks_mut(self.part);
            places.zip(lists.chunks(self.part)).map(read).collect()
        };
        let Some(mut parts) = parts else {
            return false;
        };
        parts.push(self.read_short(docs));
        self.postings.0 += parts.iter().map(|part| part.postings).sum::<u64>();
        self.join(docs.len(), &parts);
        true
    }

    /// The short lists' postings of `docs`.
    fn read_short(&mut self, docs: &[DocId]) -> Part {
        let mut part = Part::default();
        let Some(terms) = &self.lists.short_terms else {
            return part;
        };
        let doc_of = |posting: &u64| (posting >> 32) as DocId;
        let mut at = 0;
        while let Some(&doc) = docs.get(at) {
            self.short_at = gallop(&terms.by_doc, self.short_at, |posting| {
                doc_of(posting) < doc
            });
            let Some(posting) = terms.by_doc.get(self.short_at) else {
                break;
            };
            if doc_of(posting) > doc {
                at = gallop(docs, at, |&doc| doc < doc_of(posting));
                continue;
            }
            let (positions, _) = terms.occurrences(*posting as u32);
            part.docs.push((at as u32, positions.len() as u32));
            part.positions.extend_from_slice(positions);
            self.short_at += 1;
        }
        part
    }

    /// Puts the positions of `parts` in doc order, each doc's sorted and each once.
    fn join(&mut self, docs: usize, parts: &[Part]) {
        // where each doc's positions go: first how many there are
        let mut places = vec![0usize; docs];
        for &(doc, count) in parts.iter().flat_map(|part| &part.docs) {
            places[doc as usize] += count as usize;
        }
        let mut start = 0;
        for place in &mut places {
            start += std::mem::replace(place, start);
        }
        self.positions.resize(start, 0);
        for part in parts {
            let mut left = &part.positions[..];
            for &(doc, count) in &part.docs {
                let (own, others) = left.split_at(count as usize);
                let place = &mut places[doc as usize];
                self.positions[*place..][..own.len()].copy_from_slice(own);
                *place += own.len();
                left = others;
            }
        }
        // (a place is now where its doc's positions end)
        let (mut start, mut kept) = (0, 0);
        for end in places {
            self.positions[start..end].sort_unstable();
            let first = kept;
            for at in start..end {
                let position = self.positions[at];
                // (one term too can stand twice at a position: two tokens there)
                if kept == first || self.positions[kept - 1] != position {
                    self.positions[kept] = position;
                    kept += 1;
                }
            }
            self.ends.push(kept);
            start = end;
        }
        self.positions.truncate(kept);
    }

    /// The positions of the terms in the `at`-th doc of the last batch (sorted, each once): none
    /// when no term is in it.
    pub fn positions(&self, at: usize) -> &[u32] {
        let Some(&end) = self.ends.get(at) else {
            return &[];
        };
        let start = at.checked_sub(1).map_or(0, |before| self.ends[before]);
        &self.positions[start..end]
    }

    /// Tests only (process-wide): from how many docs times lists on a batch is read in parts, and of
    /// how many lists a part is. The positions do not depend on them.
    #[doc(hidden)]
    pub fn set_parts_for_tests(from: usize, lists: usize) {
        PARALLEL_FROM.store(from, Ordering::Relaxed);
        PART_LISTS.store(lists, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;
    use crate::schema::{Schema, TEXT};
    use crate::{Index, IndexWriter};

    const DOCS: u32 = 3000;

    /// Words in one doc of 2, 5, 40 and 300, so lists of many blocks and of less than one, and one
    /// of exactly two blocks.
    fn words_of(rng: &mut StdRng, doc: u32) -> Vec<String> {
        let mut words = Vec::new();
        for word in 0..60 {
            let one_in = [2, 5, 40, 300][word % 4];
            for _ in 0..2 {
                if rng.random_ratio(1, one_in) {
                    words.push(format!("w{word}"));
                }
            }
        }
        if (500..756).contains(&doc) {
            words.push("two".to_string());
        }
        for at in (1..words.len()).rev() {
            words.swap(at, rng.random_range(0..=at));
        }
        words
    }

    #[test]
    fn same_as_the_texts_on_a_pool_and_off_it() -> crate::Result<()> {
        let mut rng = StdRng::seed_from_u64(5);
        let mut schema = Schema::builder();
        let field = schema.add_text_field("text", TEXT);
        let index = Index::create_in_ram(schema.build());
        let mut writer: IndexWriter = index.writer_for_tests()?;
        let texts: Vec<Vec<String>> = (0..DOCS).map(|doc| words_of(&mut rng, doc)).collect();
        for words in &texts {
            writer.add_document(doc!(field => words.join(" ")))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let inverted = searcher.segment_reader(0).inverted_index(field)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for round in 0..40 {
            let every = [1, 3, 60][round % 3];
            let mut words: Vec<String> = (0..60).map(|word| format!("w{word}")).collect();
            words.push("two".to_string());
            words.retain(|_| rng.random_ratio(1, [1, 2, 10][round / 3 % 3]));
            let mut infos = Vec::new();
            for word in &words {
                infos.extend(inverted.terms().get(word)?);
            }
            let first = rng.random_range(0..DOCS);
            let end = rng.random_range(first..DOCS) + 1;
            let lists = Arc::new(TermLists::open_places(&inverted, &infos, DOCS, first..end)?);
            let docs: Vec<DocId> = (first..end)
                .filter(|_| rng.random_ratio(1, every))
                .collect();
            let size = rng.random_range(1..400);
            let read = || -> Vec<Vec<u32>> {
                let mut places = PositionsOf::new(lists.clone());
                let mut found = Vec::new();
                for batch in docs.chunks(size) {
                    assert!(places.read(batch, &|| false));
                    found.extend((0..batch.len()).map(|at| places.positions(at).to_vec()));
                }
                found
            };
            let mut want = Vec::new();
            for &doc in &docs {
                let at_words = texts[doc as usize].iter().enumerate();
                let held = at_words.filter(|(_, word)| words.contains(word));
                want.push(held.map(|(at, _)| at as u32).collect::<Vec<_>>());
            }
            assert_eq!(read(), want, "round {round}");
            assert_eq!(pool.install(read), want, "round {round}, on a pool");
        }
        Ok(())
    }

    #[test]
    fn a_list_is_decoded_once_a_batch_and_a_cancel_ends_it() -> crate::Result<()> {
        let mut schema = Schema::builder();
        let field = schema.add_text_field("text", TEXT);
        let index = Index::create_in_ram(schema.build());
        let mut writer: IndexWriter = index.writer_for_tests()?;
        for doc in 0..DOCS {
            let odd = if doc % 2 == 1 { "odd" } else { "even" };
            writer.add_document(doc!(field => format!("all {odd}")))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let inverted = searcher.segment_reader(0).inverted_index(field)?;
        let mut infos = Vec::new();
        for word in ["all", "odd"] {
            infos.extend(inverted.terms().get(word)?);
        }
        let lists = Arc::new(TermLists::open_places(&inverted, &infos, DOCS, 0..DOCS)?);
        // even docs of one block of "all"; "odd" is asked in one block and has none of them
        let docs: Vec<DocId> = (0..64).map(|doc| 2 * doc).collect();
        let mut places = PositionsOf::new(lists.clone());
        assert!(places.read(&docs, &|| false));
        assert_eq!(places.postings.0, 2 * 128 + 64);
        assert!((0..64).all(|at| places.positions(at) == [0]));
        // a batch in no block between the last one's and its own
        assert!(places.read(&[2562], &|| false));
        assert_eq!(places.postings.0, 2 * 128 + 64 + 2 * 128 + 1);
        let mut places = PositionsOf::new(lists);
        assert!(!places.read(&docs, &|| true));
        assert!(places.positions(0).is_empty());
        assert_eq!(places.postings.0, 0);
        Ok(())
    }
}
