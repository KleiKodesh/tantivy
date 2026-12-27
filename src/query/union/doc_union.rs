//! The docs of several terms in one segment, asked in ascending order.

use std::cell::RefCell;
use std::sync::Arc;

use super::term_lists::DecodedDocs;
use super::term_lists::{
    count_postings_read, gallop, summed_docs, BlockBuffers, BlockPlace, LongList, PositionReader,
    ShortTerms,
};
use super::TermLists;
use crate::docset::{DocSet, TERMINATED};
use crate::index::SegmentReader;
use crate::postings::compression::COMPRESSION_BLOCK_SIZE;
use crate::postings::Postings;
use crate::schema::{Field, IndexRecordOption};
use crate::DocId;

/// The union of several terms' postings ([`TermLists`]): its docs, asked in ascending order, and
/// for the current doc the terms' summed frequencies and merged positions (sorted, each once).
///
/// A broad union holds thousands of terms, and a search has many unions open at once (one per
/// word, on every thread). So a cursor holds a few numbers per longer list and nothing for the
/// others, and a bounded number of decoded blocks whatever the number of terms.
///
/// - Docs are filled into one bit each, a window at a time: one bit test per doc however many
///   terms there are. A window is read only when a second doc of it is asked (or was of the window
///   before), so a union that is asked for few docs reads one block per list that has a doc on the
///   way.
/// - Which terms hold a doc is asked only for some of the docs (those every word of a phrase
///   holds). It is read by a second set of places in the lists ([`TermsReader`]), made by the
///   first such doc.
pub struct DocUnion {
    lists: Arc<TermLists>,
    /// Each longer list's first doc not passed, and the block it is in. (The longer lists are
    /// those a cursor reads the docs of: `lists.long[lists.long_decoded..]`.)
    next: Box<[DocId]>,
    places: Box<[BlockPlace]>,
    /// The first of the decoded docs not passed, and its place.
    next_decoded: DocId,
    decoded_at: usize,
    buffers: BlockBuffers,
    /// Docs in one window (a power of two, at least 64).
    window: u32,
    /// The window's docs, one bit each, relative to `start`. Made by the first window read.
    words: Vec<u64>,
    /// `doc`'s window is read into `words`: every list has passed it.
    loaded: bool,
    /// A second doc of the window was asked: a jump reads the window it goes to at once.
    dense: bool,
    start: DocId,
    /// The word of `words` being read and its bits not yet returned.
    word: usize,
    bits: u64,
    doc: DocId,
    /// In a cell because [`Postings::term_freq`] moves the places too.
    terms: RefCell<Option<Box<TermsReader>>>,
}

/// Bounds of a union's window ([`balanced_window`]): at least a few blocks of a term found in
/// most docs, at most 32 KB of bits (each open union has its own).
const MIN_WINDOW: u32 = 1 << 10;
pub(super) const MAX_WINDOW: u32 = 1 << 18;

/// The least docs in one window of a union most docs of which are asked ([`DocUnion::scanning`]).
const SCAN_WINDOW: u32 = 1 << 16;

/// Docs in one window of a union: enough that a longer list has one block in it on average, so
/// passing over the lists costs no more than reading their blocks, and a jump reads about one
/// block of each list.
fn balanced_window(long: &[LongList], max_doc: DocId) -> u32 {
    window_of(long.len(), summed_docs(long), max_doc)
}

/// [`balanced_window`] of `lists` lists of `docs` docs in all.
fn window_of(lists: usize, docs: u64, max_doc: DocId) -> u32 {
    if docs == 0 {
        return MIN_WINDOW;
    }
    let window =
        (COMPRESSION_BLOCK_SIZE as u64 * lists as u64).saturating_mul(u64::from(max_doc)) / docs;
    (window.clamp(u64::from(MIN_WINDOW), u64::from(MAX_WINDOW)) as u32).next_power_of_two()
}

fn decoded_docs(lists: &TermLists) -> &DecodedDocs {
    let decoded = lists.decoded.as_ref();
    decoded.expect("lists opened for their positions alone have no docs to ask for")
}

impl DocUnion {
    /// The union of `lists`, on its first doc.
    pub fn new(lists: Arc<TermLists>) -> DocUnion {
        let window = balanced_window(&lists.long[lists.long_decoded..], lists.max_doc);
        DocUnion::with_window(lists, window)
    }

    /// The union of `lists` for a reader of most docs: windows as wide as decode the fewest blocks
    /// twice, at least [`SCAN_WINDOW`].
    pub fn scanning(lists: Arc<TermLists>) -> DocUnion {
        let window = balanced_window(&lists.long[lists.long_decoded..], lists.max_doc);
        DocUnion::with_window(lists, window.max(SCAN_WINDOW))
    }

    /// The union of `terms` in `segment`; None when no term is in it. (Several unions of the same
    /// terms share one [`TermLists`]: [`DocUnion::new`].)
    pub fn open<S: AsRef<str>>(
        segment: &SegmentReader,
        field: Field,
        terms: &[S],
        option: IndexRecordOption,
    ) -> crate::Result<Option<DocUnion>> {
        let lists = TermLists::of_terms(segment, field, terms, option)?;
        Ok(lists.map(|lists| DocUnion::new(Arc::new(lists))))
    }

    /// [`new`](Self::new) with windows of `window` docs (a power of two, at least 64).
    fn with_window(lists: Arc<TermLists>, window: u32) -> DocUnion {
        debug_assert!(window.is_power_of_two() && window >= 64);
        let long = &lists.long[lists.long_decoded..];
        let mut decoded_at = 0;
        let mut union = DocUnion {
            next: long.iter().map(|list| list.first_doc).collect(),
            places: long.iter().map(|list| list.first_place).collect(),
            next_decoded: decoded_docs(&lists).next(&mut decoded_at, 0),
            decoded_at,
            buffers: BlockBuffers::new(long.len(), false),
            window,
            words: Vec::new(),
            loaded: false,
            dense: false,
            start: 0,
            word: 0,
            bits: 0,
            doc: 0,
            terms: RefCell::new(None),
            lists,
        };
        union.doc = union.next_listed();
        union
    }

    /// The summed doc counts of the terms.
    pub fn docs(&self) -> u32 {
        self.lists.docs.min(u64::from(u32::MAX)) as u32
    }

    /// True when a term holds `doc` (docs asked in ascending order).
    pub fn holds(&mut self, doc: DocId) -> bool {
        self.seek(doc) == doc
    }

    /// The least doc no list has passed.
    fn next_listed(&self) -> DocId {
        self.next
            .iter()
            .copied()
            .fold(self.next_decoded, DocId::min)
    }

    fn pass_decoded(&mut self, target: DocId) {
        if self.next_decoded < target {
            self.next_decoded = decoded_docs(&self.lists).next(&mut self.decoded_at, target);
        }
    }

    /// Moves on to the first doc at or after `target`, a doc after the window that is read:
    /// nothing in between is read.
    fn pass_to(&mut self, target: DocId) -> DocId {
        if target >= self.lists.end {
            self.loaded = false;
            self.doc = TERMINATED;
            return TERMINATED;
        }
        let read_window = self.loaded && self.dense && self.next.iter().any(|&next| next < target);
        self.loaded = false;
        self.pass_decoded(target);
        if read_window {
            // the block a list has at `target` is decoded once, for its next doc and the window
            self.read_window(target);
            self.dense = false;
            if let Some(doc) = self.first_in_window(target) {
                self.loaded = true;
                self.doc = doc;
                return doc;
            }
        } else {
            let long = &self.lists.long[self.lists.long_decoded..];
            for (at, next) in self.next.iter_mut().enumerate() {
                if *next < target {
                    *next = long[at].seek(at, &mut self.places[at], target, &mut self.buffers);
                }
            }
        }
        self.doc = match self.next_listed() {
            doc if doc < self.lists.end => doc,
            _ => TERMINATED,
        };
        self.doc
    }

    /// Reads the window of `from`, from that doc on, and moves every list past it.
    fn read_window(&mut self, from: DocId) {
        self.start = from & !(self.window - 1);
        let (start, end) = (self.start, self.window_end());
        self.words.clear();
        self.words.resize((self.window / 64) as usize, 0);
        let words = &mut self.words;
        let mut set = |docs: &[DocId]| {
            for &doc in docs {
                let at = doc - start;
                words[(at / 64) as usize] |= 1u64 << (at % 64);
            }
        };
        let long = &self.lists.long[self.lists.long_decoded..];
        for (at, next) in self.next.iter_mut().enumerate() {
            if *next < end {
                let (place, from) = (&mut self.places[at], from.max(*next));
                *next = long[at].read_docs(at, place, from, end, &mut self.buffers, &mut set);
            }
        }
        if self.next_decoded < end {
            decoded_docs(&self.lists).add_to(start, &mut self.words);
            self.pass_decoded(end);
        }
    }

    fn window_end(&self) -> DocId {
        (self.start + self.window).min(self.lists.end)
    }

    /// The first doc at or after `target` in the window that is read.
    fn first_in_window(&mut self, target: DocId) -> Option<DocId> {
        let at = target - self.start;
        self.word = (at / 64) as usize;
        self.bits = match self.words.get(self.word) {
            Some(&word) => word & (!0u64 << (at % 64)),
            None => 0,
        };
        self.next_bit()
    }

    /// The doc of the next bit of the window.
    #[inline]
    fn next_bit(&mut self) -> Option<DocId> {
        while self.bits == 0 {
            self.word += 1;
            self.bits = *self.words.get(self.word)?;
        }
        let bit = self.bits.trailing_zeros();
        self.bits &= self.bits - 1;
        Some(self.start + self.word as u32 * 64 + bit)
    }

    /// Moves on to `next`, a doc of the window that is read; None: the first doc after the window.
    #[inline]
    fn move_to(&mut self, next: Option<DocId>) -> DocId {
        match next {
            Some(doc) => {
                self.doc = doc;
                doc
            }
            None => self.pass_to(self.window_end()),
        }
    }

    /// Reads the window of the current doc.
    fn load(&mut self) {
        self.read_window(self.doc);
        self.loaded = true;
    }

    /// The terms at the current doc, one of the union's.
    fn with_terms<T>(&self, read: impl FnOnce(&mut TermsReader, &TermLists) -> T) -> T {
        let mut terms = self.terms.borrow_mut();
        let terms = terms.get_or_insert_with(|| Box::new(TermsReader::new(&self.lists)));
        terms.seek(&self.lists, self.doc);
        read(terms, &self.lists)
    }
}

impl DocSet for DocUnion {
    #[inline]
    fn advance(&mut self) -> DocId {
        if self.doc == TERMINATED {
            return TERMINATED;
        }
        self.dense = true;
        let next = if self.loaded {
            self.next_bit()
        } else {
            self.load();
            self.first_in_window(self.doc + 1)
        };
        self.move_to(next)
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.doc >= target {
            return self.doc;
        }
        if target >= self.lists.end {
            self.doc = TERMINATED;
            return TERMINATED;
        }
        if target & !(self.window - 1) != self.doc & !(self.window - 1) {
            return self.pass_to(target);
        }
        if !self.loaded {
            self.load();
        }
        self.dense = true;
        let next = self.first_in_window(target);
        self.move_to(next)
    }

    fn doc(&self) -> DocId {
        self.doc
    }

    fn size_hint(&self) -> u32 {
        self.docs().min(self.lists.max_doc)
    }

    fn reads_to_first(&self) -> bool {
        false
    }
}

impl Postings for DocUnion {
    /// The summed frequencies of the terms at the current doc (0 after the last; 1 when docs alone
    /// were asked).
    fn term_freq(&self) -> u32 {
        if self.doc == TERMINATED {
            return 0;
        }
        if self.lists.option == IndexRecordOption::Basic {
            return 1;
        }
        self.with_terms(|terms, lists| terms.term_freq(lists))
    }

    /// `output` is taken to be empty (the positions are sorted in it).
    fn append_positions_with_offset(&mut self, offset: u32, output: &mut Vec<u32>) {
        if self.doc == TERMINATED || self.lists.option == IndexRecordOption::Basic {
            return;
        }
        self.with_terms(|terms, lists| terms.append_positions(lists, offset, output));
    }
}

/// The merged positions of several terms ([`TermLists`]) in docs that are known: found by other,
/// rarer words. A [`DocUnion`] reads what its lists have from one doc asked to the next; a union of
/// thousands of terms has postings in most docs, and for few docs far apart nearly all of that is
/// read for nothing. Here the docs are given a batch at a time ([`read`](Self::read)), and each list
/// is gone through once a batch, only its blocks that may hold one of them decoded.
pub struct PositionsOf {
    lists: Arc<TermLists>,
    terms: TermsReader,
}

impl PositionsOf {
    /// Over `lists`, opened with positions ([`TermLists::open_places`] is enough).
    pub fn new(lists: Arc<TermLists>) -> PositionsOf {
        PositionsOf {
            terms: TermsReader::new(&lists),
            lists,
        }
    }

    /// Reads the terms of `docs`, in ascending order and after those of the batch before.
    pub fn read(&mut self, docs: &[DocId]) {
        self.terms.read_of(&self.lists, docs);
    }

    /// The positions of the terms in `doc` (sorted, each once) into `output`, none when no term is
    /// in it. `doc`: of the last batch, asked in ascending order.
    pub fn positions(&mut self, doc: DocId, output: &mut Vec<u32>) {
        output.clear();
        debug_assert!(doc < self.terms.end);
        self.terms.seek(&self.lists, doc);
        self.terms.append_positions(&self.lists, 0, output);
    }
}

/// A posting of a longer list.
struct ListedDoc {
    doc: DocId,
    /// The list.
    list: u32,
    /// The number of the list's positions from [`TermsReader::positions_before`] to the doc's.
    positions_before: u32,
    freq: u32,
}

/// The postings a [`TermsReader`] reads at a time, on average: this many per list (at least
/// [`MAX_LISTED`] in all) when the docs asked are near one another, so a list's block is decoded
/// by a few reads and not by each. Listing a posting costs a small part of decoding a block, so
/// more is read ahead than asked rather than decoded again.
const LISTED_PER_LIST: u64 = 16;
const MAX_LISTED: u64 = 256;
/// When they are farther apart: a few more postings cost less than passing over the lists again.
const MIN_LISTED: u64 = 128;

/// Which terms hold a doc, asked in ascending order: the postings of the longer lists read a span
/// of docs at a time and put in doc order, so only a few lists keep a decoded block. (The
/// short lists' are in doc order, once for all cursors.)
struct TermsReader {
    /// Each longer list's first doc not read, and the block it is in.
    next: Box<[DocId]>,
    places: Box<[BlockPlace]>,
    buffers: BlockBuffers,
    /// Of each longer list, the number of positions before the first of its postings read.
    positions_before: Box<[u64]>,
    positions: PositionReader,
    /// The postings read, in doc order: those of the docs in `start..end`.
    listed: Vec<ListedDoc>,
    start: DocId,
    end: DocId,
    /// The doc asked last.
    doc: DocId,
    /// The first of the postings read at or after it.
    at: usize,
    /// The same for the short lists' postings.
    short_at: usize,
    /// Docs read at a time: the docs asked far apart, and near one another.
    min_span: u32,
    max_span: u32,
    /// The room for the postings of `max_span` docs.
    room: usize,
}

impl TermsReader {
    fn new(lists: &TermLists) -> TermsReader {
        let docs = summed_docs(&lists.long);
        let span = |postings: u64| {
            let docs = postings.saturating_mul(u64::from(lists.max_doc)) / docs.max(1);
            docs.clamp(1, u64::from(lists.max_doc.max(1))) as u32
        };
        let most = MAX_LISTED.max(LISTED_PER_LIST * lists.long.len() as u64);
        TermsReader {
            next: lists.long.iter().map(|list| list.first_doc).collect(),
            places: lists.long.iter().map(|list| list.first_place).collect(),
            buffers: BlockBuffers::new(lists.long.len(), true),
            positions_before: vec![0; lists.long.len()].into_boxed_slice(),
            positions: PositionReader::new(lists),
            listed: Vec::new(),
            start: 0,
            end: 0,
            doc: 0,
            at: 0,
            short_at: 0,
            min_span: span(MIN_LISTED),
            max_span: span(most),
            room: (most + most / 4).min(docs) as usize,
        }
    }

    /// Moves on to `doc`.
    fn seek(&mut self, lists: &TermLists, doc: DocId) {
        self.doc = doc;
        if let Some(terms) = &lists.short_terms {
            let behind = |posting: &u64| ((posting >> 32) as DocId) < doc;
            self.short_at = gallop(&terms.by_doc, self.short_at, behind);
        }
        if doc < self.end {
            self.at = gallop(&self.listed, self.at, |listed| listed.doc < doc);
            return;
        }
        let near = doc - self.start < self.max_span;
        let span = if near { self.max_span } else { self.min_span };
        self.start = doc;
        self.end = doc.saturating_add(span).min(lists.end);
        self.at = 0;
        self.listed.clear();
        if near {
            self.listed.reserve_exact(self.room);
        }
        let end = self.end;
        for (at, next) in self.next.iter_mut().enumerate() {
            if *next < end {
                let listed = &mut self.listed;
                let first = &mut self.positions_before[at];
                let read = listed.len();
                *next = lists.long[at].read_postings(
                    at,
                    &mut self.places[at],
                    doc.max(*next),
                    end,
                    &mut self.buffers,
                    |doc, positions_before, freq| {
                        if listed.len() == read {
                            *first = positions_before;
                        }
                        listed.push(ListedDoc {
                            doc,
                            list: at as u32,
                            positions_before: u32::try_from(positions_before - *first)
                                .expect("fewer positions than fit in 32 bits in a few docs"),
                            freq,
                        })
                    },
                );
            }
        }
        self.sort_listed();
    }

    /// Puts what was listed, one list after the other, in doc order.
    fn sort_listed(&mut self) {
        count_postings_read(self.listed.len() as u64);
        if self.next.len() > 1 {
            self.listed.sort_unstable_by_key(|listed| listed.doc);
        }
    }

    /// Reads the longer lists' postings of `docs` (in order, after those read before) alone: they
    /// are asked next.
    fn read_of(&mut self, lists: &TermLists, docs: &[DocId]) {
        let (Some(&first), Some(&last)) = (docs.first(), docs.last()) else {
            return;
        };
        debug_assert!(first >= self.end);
        (self.start, self.end) = (first, last + 1);
        self.at = 0;
        self.listed.clear();
        for (at, next) in self.next.iter_mut().enumerate() {
            if *next > last {
                continue;
            }
            let listed = &mut self.listed;
            let before = &mut self.positions_before[at];
            let read = listed.len();
            let left = &docs[docs.partition_point(|&doc| doc < *next)..];
            *next = lists.long[at].read_postings_of(
                at,
                &mut self.places[at],
                left,
                &mut self.buffers,
                |doc, positions_before, freq| {
                    if listed.len() == read {
                        *before = positions_before;
                    }
                    listed.push(ListedDoc {
                        doc,
                        list: at as u32,
                        positions_before: u32::try_from(positions_before - *before)
                            .expect("fewer positions than fit in 32 bits in a few docs"),
                        freq,
                    })
                },
            );
        }
        self.sort_listed();
    }

    /// The longer lists' postings at the doc asked.
    fn listed(&self) -> impl Iterator<Item = &ListedDoc> {
        let at_doc = |listed: &&ListedDoc| listed.doc == self.doc;
        self.listed[self.at..].iter().take_while(at_doc)
    }

    /// The short lists' postings at the doc asked, by their numbers.
    fn short<'a>(&self, terms: &'a ShortTerms) -> impl Iterator<Item = u32> + 'a {
        let doc = u64::from(self.doc);
        terms.by_doc[self.short_at..]
            .iter()
            .take_while(move |&&posting| posting >> 32 == doc)
            .map(|&posting| posting as u32)
    }

    fn term_freq(&self, lists: &TermLists) -> u32 {
        let long: u32 = self.listed().map(|listed| listed.freq).sum();
        let short: u32 = lists.short_terms.as_ref().map_or(0, |terms| {
            self.short(terms)
                .map(|posting| terms.occurrences(posting).1)
                .sum()
        });
        long + short
    }

    fn append_positions(&mut self, lists: &TermLists, offset: u32, output: &mut Vec<u32>) {
        let mut sources = 0;
        for listed in &self.listed[self.at..] {
            if listed.doc != self.doc {
                break;
            }
            let ListedDoc {
                list,
                positions_before,
                freq,
                ..
            } = *listed;
            let before = self.positions_before[list as usize] + u64::from(positions_before);
            self.positions
                .append(lists, list, before, freq, offset, output);
            sources += 1;
        }
        if let Some(terms) = &lists.short_terms {
            for posting in self.short(terms) {
                let (positions, _) = terms.occurrences(posting);
                output.extend(positions.iter().map(|position| position + offset));
                sources += 1;
            }
        }
        if sources > 1 {
            output.sort_unstable();
        }
        // one term too: it can stand twice at a position (two tokens there)
        output.dedup();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::{gallop, window_of, DocUnion, PositionsOf, TermLists, MAX_WINDOW, MIN_WINDOW};
    use crate::collector::Count;
    use crate::directory::failing_directory::FailingDirectory;
    use crate::docset::{DocSet, TERMINATED};
    use crate::index::InvertedIndexReader;
    use crate::postings::{Postings, TermInfo};
    use crate::query::union::SimpleUnion;
    use crate::query::RegexPhraseQuery;
    use crate::schema::{
        Field, IndexRecordOption, Schema, TextFieldIndexing, TextOptions, STRING, TEXT,
    };
    use crate::{DocId, Index, IndexSettings, IndexWriter, TantivyError, Term};

    const DOCS: u32 = 6000;

    /// Terms `t0`, `t1`, ... in a share of the docs each: two in many docs,
    /// some in hundreds, the rest in a few; `t2` in exactly one block of docs,
    /// `t3` in one doc fewer, `last` in the last doc only.
    fn build(
        terms: usize,
        rng: &mut StdRng,
        option: IndexRecordOption,
    ) -> crate::Result<(Index, Field)> {
        let mut schema_builder = Schema::builder();
        let indexing = TextFieldIndexing::default().set_index_option(option);
        let options = TextOptions::default().set_indexing_options(indexing);
        let text = schema_builder.add_text_field("text", options);
        let index = Index::create_in_ram(schema_builder.build());
        let mut writer: IndexWriter = index.writer_for_tests()?;
        for doc in 0..DOCS {
            let mut words = Vec::new();
            for term in 0..terms {
                let times = match term {
                    0 => usize::from(rng.random_ratio(1, 2)) * 2,
                    1 => usize::from(rng.random_ratio(1, 10)),
                    2 => usize::from((1000..1128).contains(&doc)),
                    3 => usize::from(doc % 40 == 7 && doc / 40 < 127),
                    4..12 => usize::from(rng.random_ratio(1, 20)),
                    _ => usize::from(rng.random_ratio(1, 300)) * 2,
                };
                words.extend(std::iter::repeat_n(format!("t{term}"), times));
            }
            if doc == DOCS - 1 {
                words.push("last".to_string());
            }
            for i in (1..words.len()).rev() {
                words.swap(i, rng.random_range(0..=i));
            }
            writer.add_document(doc!(text => words.join(" ")))?;
        }
        writer.commit()?;
        Ok((index, text))
    }

    fn infos(inverted: &InvertedIndexReader, field: Field, terms: &[String]) -> Vec<TermInfo> {
        terms
            .iter()
            .filter_map(|term| {
                inverted
                    .get_term_info(&Term::from_field_text(field, term))
                    .unwrap()
            })
            .collect()
    }

    const ALL: IndexRecordOption = IndexRecordOption::WithFreqsAndPositions;

    fn lists(
        inverted: &InvertedIndexReader,
        infos: &[TermInfo],
        option: IndexRecordOption,
        max_doc: DocId,
    ) -> std::io::Result<Arc<TermLists>> {
        TermLists::open(inverted, infos, option, max_doc).map(Arc::new)
    }

    /// The same docs, frequencies and positions as every term's own postings
    /// asked on every doc, under random advances and seeks, whatever the
    /// field is indexed with and the lists are asked with.
    #[test]
    fn same_as_each_terms_postings() -> crate::Result<()> {
        use IndexRecordOption::{Basic, WithFreqs};
        for (indexed, asked) in [
            (ALL, ALL),
            (ALL, WithFreqs),
            (WithFreqs, ALL),
            (WithFreqs, WithFreqs),
            (Basic, WithFreqs),
        ] {
            same_as_each_terms_postings_with(indexed, asked)?;
        }
        Ok(())
    }

    fn same_as_each_terms_postings_with(
        indexed: IndexRecordOption,
        asked: IndexRecordOption,
    ) -> crate::Result<()> {
        let mut rng = StdRng::seed_from_u64(51);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let (index, field) = build(80, &mut rng, indexed)?;
        let searcher = index.reader()?.searcher();
        let segment = searcher.segment_reader(0);
        let inverted: Arc<InvertedIndexReader> = segment.inverted_index(field)?;
        let name = |i: usize| format!("t{i}");
        let mut slots: Vec<Vec<String>> = vec![
            vec![name(0)],
            vec![name(2)],
            vec![name(3)],
            vec!["last".to_string()],
            (0..80).map(name).collect(),
            (12..80).map(name).collect(),
            vec![name(20), name(0), name(3), name(2), "last".to_string()],
        ];
        for _ in 0..20 {
            let count = rng.random_range(1..20);
            slots.push((0..count).map(|_| name(rng.random_range(0..80))).collect());
        }
        for (s, terms) in slots.iter().enumerate() {
            let infos = infos(&inverted, field, terms);
            // shared by every union below, as by the ranges of a parallel scan; read in parts on
            // a pool, or by this thread
            let open = || lists(&inverted, &infos, asked, DOCS);
            let lists = if s % 2 == 0 {
                pool.install(open)?
            } else {
                open()?
            };
            for round in 0..12 {
                let mut want = SimpleUnion::build(
                    infos
                        .iter()
                        .map(|info| inverted.read_postings_from_terminfo(info, asked).unwrap())
                        .collect(),
                );
                let mut got = match round % 3 {
                    0 => DocUnion::new(lists.clone()),
                    1 => DocUnion::with_window(lists.clone(), 64),
                    _ => DocUnion::with_window(lists.clone(), 1 << 16),
                };
                let far = [3, 60, 900, 4000][round % 4];
                loop {
                    let doc = want.doc();
                    assert_eq!(got.doc(), doc, "slot {s} round {round}");
                    if rng.random_ratio(1, 3) {
                        assert_eq!(
                            got.term_freq(),
                            if doc == TERMINATED {
                                0
                            } else {
                                want.term_freq()
                            }
                        );
                    }
                    if doc == TERMINATED {
                        break;
                    }
                    if rng.random_ratio(2, 3) {
                        let (mut a, mut b) = (Vec::new(), Vec::new());
                        want.positions_with_offset(5, &mut a);
                        got.positions_with_offset(5, &mut b);
                        assert_eq!(b, a, "slot {s} round {round} doc {doc}");
                    }
                    if rng.random_ratio(1, 2) {
                        assert_eq!(got.advance(), want.advance());
                    } else {
                        let target = doc + rng.random_range(0..far);
                        assert_eq!(got.seek(target), want.seek(target));
                    }
                }
                assert_eq!(got.advance(), TERMINATED);
            }
        }
        Ok(())
    }

    /// Lists opened for some docs give the whole union's docs, frequencies and positions there and
    /// no other doc; the positions asked for known docs, a batch at a time, are the union's too.
    #[test]
    fn a_part_of_the_docs_and_known_docs() -> crate::Result<()> {
        let mut rng = StdRng::seed_from_u64(7);
        let (index, field) = build(80, &mut rng, ALL)?;
        let searcher = index.reader()?.searcher();
        let inverted = searcher.segment_reader(0).inverted_index(field)?;
        for round in 0..60 {
            let count = [1, 5, 80][round % 3];
            let mut terms: Vec<String> = (0..80).map(|i| format!("t{i}")).collect();
            for i in 0..count {
                terms.swap(i, rng.random_range(i..80));
            }
            let infos = infos(&inverted, field, &terms[..count]);
            let start = rng.random_range(0..DOCS);
            let end = start + rng.random_range(0..DOCS - start) + 1;
            let mut whole = DocUnion::new(lists(&inverted, &infos, ALL, DOCS)?);
            for option in [ALL, IndexRecordOption::Basic] {
                let part =
                    TermLists::open_within(&inverted, &infos, option, DOCS, start..end).unwrap();
                let mut part = DocUnion::new(Arc::new(part));
                let mut docs = DocUnion::new(lists(&inverted, &infos, option, DOCS)?);
                docs.seek(start);
                while docs.doc() < end {
                    assert_eq!(part.doc(), docs.doc(), "round {round}");
                    assert_eq!(part.term_freq(), docs.term_freq());
                    if option == ALL && rng.random_ratio(1, 2) {
                        let (mut a, mut b) = (Vec::new(), Vec::new());
                        docs.positions(&mut a);
                        part.positions(&mut b);
                        assert_eq!(b, a, "round {round} doc {}", docs.doc());
                    }
                    let target = docs.doc() + rng.random_range(1..200);
                    docs.seek(target);
                    part.seek(target);
                }
                assert_eq!(part.doc(), TERMINATED, "round {round}");
            }
            let places = TermLists::open_places(&inverted, &infos, DOCS, start..end)?;
            let mut places = PositionsOf::new(Arc::new(places));
            let every = [1, 40, 700][round / 3 % 3];
            let mut docs: Vec<DocId> = (start..end)
                .filter(|_| rng.random_ratio(1, every))
                .collect();
            docs.dedup();
            for batch in docs.chunks(rng.random_range(1..300)) {
                places.read(batch);
                for &doc in batch {
                    let (mut a, mut b) = (Vec::new(), vec![1]);
                    if whole.holds(doc) {
                        whole.positions(&mut a);
                    }
                    places.positions(doc, &mut b);
                    assert_eq!(b, a, "round {round} doc {doc}");
                }
            }
        }
        Ok(())
    }

    /// `infos`' union against each term's own postings, asked at every `step`-th doc.
    fn same_at_every(inverted: &InvertedIndexReader, infos: &[TermInfo], asked: IndexRecordOption) {
        let max_doc = 2000;
        for step in [1, 3, 50, 700] {
            let postings =
                |info: &TermInfo| inverted.read_postings_from_terminfo(info, asked).unwrap();
            let mut want = SimpleUnion::build(infos.iter().map(postings).collect());
            let mut got = DocUnion::new(lists(inverted, infos, asked, max_doc).unwrap());
            while want.doc() != TERMINATED {
                assert_eq!(got.doc(), want.doc(), "step {step}");
                assert_eq!(got.term_freq(), want.term_freq(), "doc {}", want.doc());
                if asked.has_positions() {
                    let (mut a, mut b) = (Vec::new(), Vec::new());
                    want.positions(&mut a);
                    got.positions(&mut b);
                    assert_eq!(b, a, "step {step} doc {}", want.doc());
                }
                let target = want.doc() + step;
                want.seek(target);
                got.seek(target);
            }
            assert_eq!(got.doc(), TERMINATED);
        }
    }

    /// Positions of lists of several blocks, whose docs' positions start anywhere in a block of
    /// positions and reach over the next, one doc's over many.
    #[test]
    fn positions_across_blocks() -> crate::Result<()> {
        let mut schema_builder = Schema::builder();
        let text = schema_builder.add_text_field("text", TEXT);
        let index = Index::create_in_ram(schema_builder.build());
        let mut writer: IndexWriter = index.writer_for_tests()?;
        for doc in 0..2000usize {
            let often = if doc == 333 { 3001 } else { 1 + doc * 7 % 11 };
            let mut words = vec!["often"; often];
            if doc % 5 == 0 {
                words.extend(vec!["some"; 1 + doc % 9]);
            }
            for at in (0..words.len()).step_by(3) {
                words.insert(at, "between");
            }
            writer.add_document(doc!(text => words.join(" ")))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let inverted = searcher.segment_reader(0).inverted_index(text)?;
        for terms in [vec!["often"], vec!["some"], vec!["often", "some"]] {
            let terms: Vec<String> = terms.into_iter().map(String::from).collect();
            same_at_every(&inverted, &infos(&inverted, text, &terms), ALL);
        }
        Ok(())
    }

    /// A number in a JSON field indexed with frequencies: its list of several blocks is written
    /// without them, and counts once per doc.
    #[test]
    fn a_list_written_without_frequencies() -> crate::Result<()> {
        let mut schema_builder = Schema::builder();
        let json = schema_builder.add_json_field("json", TEXT);
        let index = Index::create_in_ram(schema_builder.build());
        let mut writer: IndexWriter = index.writer_for_tests()?;
        for doc in 0..2000i64 {
            let value = serde_json::json!({ "n": if doc % 3 == 0 { 7 } else { 1000 + doc % 7 } });
            writer.add_document(doc!(json => value))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let inverted = searcher.segment_reader(0).inverted_index(json)?;
        let info = |number: i64| {
            let mut term = Term::from_field_json_path(json, "n", false);
            term.append_type_and_fast_value(number);
            inverted.get_term_info(&term).unwrap().unwrap()
        };
        // decoded when opened or by the cursor, and both
        assert!(info(7).doc_freq > 512 && (128..512).contains(&info(1001).doc_freq));
        for infos in [vec![info(7)], vec![info(1001)], vec![info(7), info(1001)]] {
            same_at_every(&inverted, &infos, IndexRecordOption::WithFreqs);
        }
        Ok(())
    }

    /// Walking the docs decodes no term's positions, and a doc's positions
    /// decode those of the terms that hold it only.
    #[test]
    fn decodes_the_positions_asked_for_only() -> crate::Result<()> {
        let mut rng = StdRng::seed_from_u64(7);
        let (index, field) = build(80, &mut rng, ALL)?;
        let searcher = index.reader()?.searcher();
        let segment = searcher.segment_reader(0);
        let inverted = segment.inverted_index(field)?;
        let terms: Vec<String> = (12..80).map(|i| format!("t{i}")).collect();
        let infos = infos(&inverted, field, &terms);
        let mut union = DocUnion::new(lists(&inverted, &infos, ALL, DOCS)?);
        while union.doc() < DOCS / 2 {
            union.advance();
        }
        assert!(union.terms.borrow().is_none());
        let decoded = |union: &DocUnion| {
            let terms = union.lists.short_terms.as_ref().unwrap();
            terms.decoded_lists()
        };
        assert_eq!(decoded(&union), 0);
        let doc = union.doc();
        let holding = infos
            .iter()
            .filter(|info| {
                let mut postings = inverted
                    .read_postings_from_terminfo(info, IndexRecordOption::Basic)
                    .unwrap();
                postings.doc() == doc || (postings.doc() < doc && postings.seek(doc) == doc)
            })
            .count();
        union.positions(&mut Vec::new());
        assert!(holding > 0);
        assert_eq!(decoded(&union), holding);
        Ok(())
    }

    /// A read that fails is the error of the scorer's opening, with its I/O
    /// kind; an open scorer reads nothing, so it goes on.
    #[test]
    fn a_failed_read_is_an_error() -> crate::Result<()> {
        use std::io::ErrorKind;
        let mut schema_builder = Schema::builder();
        let text = schema_builder.add_text_field("text", TEXT);
        let directory = FailingDirectory::default();
        let index = Index::create(
            directory.clone(),
            schema_builder.build(),
            IndexSettings::default(),
        )?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        for doc in 0..300 {
            writer
                .add_document(doc!(text => if doc % 100 == 0 { "aa bb rare" } else { "aa bb" }))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let inverted = searcher.segment_reader(0).inverted_index(text)?;
        let infos = infos(&inverted, text, &["aa".to_string(), "rare".to_string()]);
        let mut open = DocUnion::new(lists(&inverted, &infos, ALL, 300)?);
        let query = RegexPhraseQuery::new(text, vec!["a.*".into(), "b.*".into()]);
        assert_eq!(searcher.search(&query, &Count)?, 300);

        *directory.reads.lock().unwrap() = Some(ErrorKind::PermissionDenied);
        let error = lists(&inverted, &infos, ALL, 300).err();
        assert_eq!(error.map(|e| e.kind()), Some(ErrorKind::PermissionDenied));
        match searcher.search(&query, &Count) {
            Err(TantivyError::IoError(e)) => assert_eq!(e.kind(), ErrorKind::PermissionDenied),
            other => panic!("{other:?}"),
        }
        let mut positions = Vec::new();
        open.positions(&mut positions);
        assert_eq!(positions, [0, 2]);
        assert_eq!(open.seek(299), 299);
        open.positions(&mut positions);
        assert_eq!(positions, [0]);
        Ok(())
    }

    #[test]
    fn window_holds_about_a_block_of_each_list() {
        let max_doc = 6_000_000;
        // a word in a third of the docs; only short lists
        assert_eq!(window_of(1, 2_000_000, max_doc), MIN_WINDOW);
        assert_eq!(window_of(0, 0, max_doc), MIN_WINDOW);
        // 6,000 docs each: one block per 128,000 docs
        assert_eq!(window_of(100, 600_000, max_doc), 1 << 17);
        assert_eq!(window_of(5000, 5000 * 128, max_doc), MAX_WINDOW);
    }

    #[test]
    fn gallop_finds_the_first_not_behind() {
        let items: Vec<u32> = (0..100).map(|i| i * 2).collect();
        for from in [0, 1, 7, 50, 99, 100] {
            for target in 0..205 {
                let want = (from..100).find(|&i| items[i] >= target).unwrap_or(100);
                assert_eq!(gallop(&items, from, |&item| item < target), want);
            }
        }
    }

    /// The same docs as a bitset over the segment, with advance and with seeks
    /// across and inside windows; lists of every kind: long (several blocks),
    /// short (under one block) spread over windows, one block exactly, a
    /// single doc at the end.
    #[test]
    fn same_docs_as_a_bitset() -> crate::Result<()> {
        const WINDOW: u32 = 1 << 16;
        let mut schema = Schema::builder();
        let field = schema.add_text_field("t", STRING);
        let index = Index::create_in_ram(schema.build());
        let max_doc: u32 = 3 * WINDOW + 777;
        let term = |doc: u32| -> &'static str {
            if (2 * WINDOW..2 * WINDOW + 2 * 128).contains(&doc) && doc % 2 == 1 {
                "e"
            } else if doc % 7 == 0 {
                "a"
            } else if doc % 13 == 0 || (doc > WINDOW && doc < WINDOW + 50) {
                "b"
            } else if doc == max_doc - 1 {
                "c"
            } else if doc % 2003 == 5 {
                "d"
            } else {
                "z"
            }
        };
        let mut writer: IndexWriter = index.writer_for_tests()?;
        for doc in 0..max_doc {
            writer.add_document(doc!(field => term(doc)))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let inverted = searcher.segment_reader(0).inverted_index(field)?;
        let named = |names: &[&str]| {
            let names: Vec<String> = names.iter().map(|name| name.to_string()).collect();
            infos(&inverted, field, &names)
        };
        let all = named(&["a", "b", "c", "d", "e"]);
        assert!(all[0].doc_freq > 128 && all[1].doc_freq > 128 && all[4].doc_freq == 128);
        assert!(all[2].doc_freq < 128 && all[3].doc_freq < 128);
        for (infos, holds) in [
            (all, ["a", "b", "c", "d", "e"].as_slice()),
            // only short lists
            (named(&["c", "d"]), ["c", "d"].as_slice()),
        ] {
            let lists = lists(&inverted, &infos, IndexRecordOption::Basic, max_doc)?;
            // the lists a cursor reads itself, few enough to keep their blocks: each decoded once
            let blocks: usize = lists
                .long
                .iter()
                .map(|list| list.doc_freq as usize / 128 + 1)
                .sum();
            let want: Vec<DocId> = (0..max_doc).filter(|&d| holds.contains(&term(d))).collect();
            for window in [64, 1024, WINDOW, MAX_WINDOW] {
                let rest = |union: &mut DocUnion| -> Vec<DocId> {
                    std::iter::from_fn(|| Some(union.advance()).filter(|&doc| doc != TERMINATED))
                        .collect()
                };
                let mut union = DocUnion::with_window(lists.clone(), window);
                assert_eq!(union.doc(), want[0]);
                assert_eq!(rest(&mut union), want[1..]);
                assert!(union.buffers.decoded <= blocks);
                for target in [
                    0,
                    5,
                    6,
                    100,
                    2008,
                    WINDOW - 1,
                    WINDOW,
                    WINDOW + 3,
                    2 * WINDOW + 1,
                    2 * WINDOW + 300,
                    max_doc - 2,
                    max_doc - 1,
                    max_doc,
                ] {
                    let mut union = DocUnion::with_window(lists.clone(), window);
                    union.seek(target / 2);
                    let from = want.partition_point(|&doc| doc < target);
                    let first = want.get(from).copied().unwrap_or(TERMINATED);
                    assert_eq!(union.seek(target), first, "seek {target}");
                    let after = &want[(from + 1).min(want.len())..];
                    assert_eq!(rest(&mut union), after, "after seek {target}");
                    assert!(union.buffers.decoded <= blocks);
                }
            }
        }
        Ok(())
    }
}
