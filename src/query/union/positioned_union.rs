//! One slot of a span or regex phrase query: any of its terms, as one
//! positioned posting list, read as far as it is asked.

use std::cell::{OnceCell, RefCell};
use std::io;
use std::sync::Arc;

use super::DocUnion;
use crate::docset::{DocSet, TERMINATED};
use crate::index::{InvertedIndexReader, UndecodedPostings};
use crate::postings::compression::COMPRESSION_BLOCK_SIZE;
use crate::postings::{Postings, SegmentPostings, TermInfo};
use crate::query::automaton_weight::{is_short_list, WindowedTermUnion};
use crate::DocId;

/// Bounds of a slot's window ([`slot_window`]): at least a few blocks of a
/// term found in most docs, at most a bitset that stays in the CPU's cache.
const MIN_WINDOW: u32 = 1 << 10;
const MAX_WINDOW: u32 = 1 << 20;

/// The union of several terms' postings with positions (frequencies summed,
/// positions merged: sorted, deduplicated).
///
/// - Docs come from a [`WindowedTermUnion`]: one bit test per doc however many
///   terms there are, and only the windows asked for are read. (A heap alone
///   would sift on nearly every doc of a slot whose terms are common.)
/// - Which terms hold a doc, and their positions, is asked only for the docs
///   every slot holds. It comes from a second set of cursors, a [`DocUnion`]
///   opened by the first such doc: only the terms behind it move.
/// - A term in fewer docs than one block has its docs kept from the first read
///   (a broad slot holds thousands of such terms, and an open
///   [`SegmentPostings`] takes 1,840 bytes); its positions are decoded when a
///   doc of it is asked.
/// - A scorer has no way to return an error, so every term's bytes are read when
///   the union opens ([`UndecodedPostings`], 72 bytes a term) and only decoded
///   later.
pub(crate) struct PositionedTermUnion {
    docs: WindowedTermUnion,
    /// In a cell because [`Postings::term_freq`] moves the cursors too.
    terms: RefCell<Terms>,
}

enum Terms {
    /// No doc's positions asked yet.
    Unopened(UnopenedTerms),
    Open(DocUnion<SlotTerm>),
}

struct UnopenedTerms {
    lists: Vec<UndecodedPostings>,
    /// The docs of the short lists, one list after the other in the order of
    /// `lists`.
    short_docs: Arc<[DocId]>,
}

/// Docs in one window of a slot: enough that a longer list has one block in it
/// on average, so passing over the lists costs no more than reading their
/// blocks, and a jump reads about one block of each list.
fn slot_window(infos: &[TermInfo], max_doc: DocId) -> u32 {
    let (lists, docs) = infos
        .iter()
        .filter(|info| !is_short_list(info.doc_freq))
        .fold((0u64, 0u64), |(lists, docs), info| {
            (lists + 1, docs + u64::from(info.doc_freq))
        });
    if docs == 0 {
        return MIN_WINDOW;
    }
    let window = (COMPRESSION_BLOCK_SIZE as u64 * lists).saturating_mul(u64::from(max_doc)) / docs;
    (window.clamp(u64::from(MIN_WINDOW), u64::from(MAX_WINDOW)) as u32).next_power_of_two()
}

impl PositionedTermUnion {
    /// The union of the terms of `infos` (terms of `inverted`, indexed with
    /// positions).
    pub(crate) fn open(
        inverted: &Arc<InvertedIndexReader>,
        infos: &[TermInfo],
        max_doc: DocId,
    ) -> io::Result<PositionedTermUnion> {
        Self::open_with_window(inverted, infos, max_doc, slot_window(infos, max_doc))
    }

    fn open_with_window(
        inverted: &Arc<InvertedIndexReader>,
        infos: &[TermInfo],
        max_doc: DocId,
        window: u32,
    ) -> io::Result<PositionedTermUnion> {
        let (docs, short_docs) =
            WindowedTermUnion::open_with_short_docs(inverted, infos, max_doc, window)?;
        let lists = infos
            .iter()
            .map(|info| inverted.read_undecoded(info))
            .collect::<io::Result<_>>()?;
        Ok(PositionedTermUnion {
            docs,
            terms: RefCell::new(Terms::Unopened(UnopenedTerms {
                lists,
                short_docs: short_docs.concat().into(),
            })),
        })
    }
}

impl UnopenedTerms {
    /// The terms' cursors, each on its first doc at or after `doc`.
    fn open(&self, doc: DocId) -> DocUnion<SlotTerm> {
        let mut terms = Vec::with_capacity(self.lists.len());
        let mut start = 0;
        for list in &self.lists {
            let mut term = if is_short_list(list.doc_freq()) {
                let end = start + list.doc_freq();
                let term = SlotTerm::Short(ShortTerm {
                    list: list.clone(),
                    docs: self.short_docs.clone(),
                    start,
                    at: start,
                    end,
                    positions: OnceCell::new(),
                });
                start = end;
                term
            } else {
                SlotTerm::Long(Box::new(decode(list)))
            };
            if term.doc() < doc && term.seek(doc) == TERMINATED {
                continue;
            }
            terms.push(term);
        }
        DocUnion::new(terms).expect("a doc of the union is in one of its terms")
    }
}

/// The term's postings with positions. Nothing is read here; damaged bytes
/// panic, as they do in every list's decoder.
fn decode(list: &UndecodedPostings) -> SegmentPostings {
    list.decode().expect("a matched term's positions are damaged")
}

impl Terms {
    /// The terms' cursors with their union on `doc`, a doc of the slot.
    fn at(&mut self, doc: DocId) -> &mut DocUnion<SlotTerm> {
        if let Terms::Unopened(terms) = self {
            *self = Terms::Open(terms.open(doc));
        }
        let Terms::Open(union) = self else {
            unreachable!("opened above");
        };
        let at = union.seek(doc);
        debug_assert_eq!(at, doc);
        union
    }
}

impl DocSet for PositionedTermUnion {
    fn advance(&mut self) -> DocId {
        self.docs.advance()
    }

    fn seek(&mut self, target: DocId) -> DocId {
        self.docs.seek(target)
    }

    fn doc(&self) -> DocId {
        self.docs.doc()
    }

    fn size_hint(&self) -> u32 {
        self.docs.size_hint()
    }
}

impl Postings for PositionedTermUnion {
    fn term_freq(&self) -> u32 {
        match self.docs.doc() {
            TERMINATED => 0,
            doc => self.terms.borrow_mut().at(doc).term_freq(),
        }
    }

    /// `output` is taken to be empty (the positions are sorted in it).
    fn append_positions_with_offset(&mut self, offset: u32, output: &mut Vec<u32>) {
        let doc = self.docs.doc();
        if doc != TERMINATED {
            let terms = self.terms.get_mut().at(doc);
            terms.positions_with_offset(offset, output);
        }
    }
}

/// One term's cursor.
enum SlotTerm {
    /// A term in fewer docs than one block.
    Short(ShortTerm),
    Long(Box<SegmentPostings>),
}

struct ShortTerm {
    list: UndecodedPostings,
    /// The term's docs are `docs[start..end]`, the current one `docs[at]`.
    docs: Arc<[DocId]>,
    start: u32,
    at: u32,
    end: u32,
    /// Decoded when a doc of the term is first asked.
    positions: OnceCell<ShortPositions>,
}

/// The positions of a short term, doc after doc.
struct ShortPositions {
    /// Where each doc's positions start, and the end of the last one's.
    starts: Box<[u32]>,
    positions: Box<[u32]>,
}

impl ShortTerm {
    fn doc(&self) -> DocId {
        if self.at < self.end {
            self.docs[self.at as usize]
        } else {
            TERMINATED
        }
    }

    /// The positions of the current doc.
    fn positions(&self) -> &[u32] {
        let all = self.positions.get_or_init(|| {
            let mut postings = decode(&self.list);
            let mut starts = Vec::with_capacity((self.end - self.start) as usize + 1);
            let mut positions = Vec::with_capacity((self.end - self.start) as usize);
            while postings.doc() != TERMINATED {
                starts.push(positions.len() as u32);
                postings.append_positions_with_offset(0, &mut positions);
                postings.advance();
            }
            starts.push(positions.len() as u32);
            ShortPositions {
                starts: starts.into_boxed_slice(),
                positions: positions.into_boxed_slice(),
            }
        });
        let i = (self.at - self.start) as usize;
        &all.positions[all.starts[i] as usize..all.starts[i + 1] as usize]
    }
}

impl DocSet for SlotTerm {
    fn advance(&mut self) -> DocId {
        match self {
            SlotTerm::Short(term) => {
                term.at = (term.at + 1).min(term.end);
                term.doc()
            }
            SlotTerm::Long(postings) => postings.advance(),
        }
    }

    fn seek(&mut self, target: DocId) -> DocId {
        match self {
            SlotTerm::Short(term) => {
                let left = &term.docs[term.at as usize..term.end as usize];
                term.at += left.partition_point(|&doc| doc < target) as u32;
                term.doc()
            }
            SlotTerm::Long(postings) => postings.seek(target),
        }
    }

    fn doc(&self) -> DocId {
        match self {
            SlotTerm::Short(term) => term.doc(),
            SlotTerm::Long(postings) => postings.doc(),
        }
    }

    fn size_hint(&self) -> u32 {
        match self {
            SlotTerm::Short(term) => term.end - term.start,
            SlotTerm::Long(postings) => postings.size_hint(),
        }
    }
}

impl Postings for SlotTerm {
    fn term_freq(&self) -> u32 {
        match self {
            SlotTerm::Short(term) => term.positions().len() as u32,
            SlotTerm::Long(postings) => postings.term_freq(),
        }
    }

    fn append_positions_with_offset(&mut self, offset: u32, output: &mut Vec<u32>) {
        match self {
            SlotTerm::Short(term) => {
                output.extend(term.positions().iter().map(|position| position + offset))
            }
            SlotTerm::Long(postings) => postings.append_positions_with_offset(offset, output),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::{slot_window, PositionedTermUnion, SlotTerm, Terms, MAX_WINDOW, MIN_WINDOW};
    use crate::collector::Count;
    use crate::directory::failing_directory::FailingDirectory;
    use crate::docset::{DocSet, TERMINATED};
    use crate::index::InvertedIndexReader;
    use crate::postings::{Postings, TermInfo};
    use crate::query::{RegexPhraseQuery, SimpleUnion};
    use crate::schema::{Field, IndexRecordOption, Schema, TEXT};
    use crate::{Index, IndexSettings, IndexWriter, TantivyError, Term};

    const DOCS: u32 = 6000;

    /// Terms `t0`, `t1`, ... in a share of the docs each: two in many docs,
    /// some in hundreds, the rest in a few; `t2` in exactly one block of docs,
    /// `t3` in one doc fewer, `last` in the last doc only.
    fn build(terms: usize, rng: &mut StdRng) -> crate::Result<(Index, Field)> {
        let mut schema_builder = Schema::builder();
        let text = schema_builder.add_text_field("text", TEXT);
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

    /// The same docs, frequencies and positions as every term's own postings
    /// asked on every doc, under random advances and seeks.
    #[test]
    fn same_as_each_terms_postings() -> crate::Result<()> {
        let mut rng = StdRng::seed_from_u64(51);
        let (index, field) = build(80, &mut rng)?;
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
            for round in 0..12 {
                let mut want = SimpleUnion::build(
                    infos
                        .iter()
                        .map(|info| {
                            inverted
                                .read_postings_from_terminfo(
                                    info,
                                    IndexRecordOption::WithFreqsAndPositions,
                                )
                                .unwrap()
                        })
                        .collect(),
                );
                let mut got = match round % 3 {
                    0 => PositionedTermUnion::open(&inverted, &infos, DOCS)?,
                    1 => PositionedTermUnion::open_with_window(&inverted, &infos, DOCS, 64)?,
                    _ => PositionedTermUnion::open_with_window(&inverted, &infos, DOCS, 1 << 16)?,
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

    /// Walking the docs decodes no term's positions, and a doc's positions
    /// decode those of the terms that hold it only.
    #[test]
    fn decodes_the_positions_asked_for_only() -> crate::Result<()> {
        let mut rng = StdRng::seed_from_u64(7);
        let (index, field) = build(80, &mut rng)?;
        let searcher = index.reader()?.searcher();
        let segment = searcher.segment_reader(0);
        let inverted = segment.inverted_index(field)?;
        let terms: Vec<String> = (12..80).map(|i| format!("t{i}")).collect();
        let infos = infos(&inverted, field, &terms);
        let mut union = PositionedTermUnion::open(&inverted, &infos, DOCS)?;
        while union.doc() < DOCS / 2 {
            union.advance();
        }
        assert!(matches!(&*union.terms.borrow(), Terms::Unopened(_)));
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
        let Terms::Open(open) = union.terms.get_mut() else {
            panic!("opened by the positions of a doc");
        };
        let read = open
            .postings()
            .iter()
            .filter(|term| matches!(term, SlotTerm::Short(t) if t.positions.get().is_some()))
            .count();
        assert!(holding > 0);
        assert_eq!(read, holding);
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
            writer.add_document(doc!(text => if doc % 100 == 0 { "aa bb rare" } else { "aa bb" }))?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let inverted = searcher.segment_reader(0).inverted_index(text)?;
        let infos = infos(&inverted, text, &["aa".to_string(), "rare".to_string()]);
        let mut open = PositionedTermUnion::open(&inverted, &infos, 300)?;
        let query = RegexPhraseQuery::new(text, vec!["a.*".into(), "b.*".into()]);
        assert_eq!(searcher.search(&query, &Count)?, 300);

        *directory.reads.lock().unwrap() = Some(ErrorKind::PermissionDenied);
        let error = PositionedTermUnion::open(&inverted, &infos, 300).err();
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
        let info = |doc_freq| TermInfo {
            doc_freq,
            postings_range: 0..0,
            positions_range: 0..0,
        };
        let max_doc = 6_000_000;
        // a word in a third of the docs; only short lists
        assert_eq!(slot_window(&[info(2_000_000)], max_doc), MIN_WINDOW);
        assert_eq!(slot_window(&vec![info(127); 5000], max_doc), MIN_WINDOW);
        // 6,000 docs each: one block per 128,000 docs
        assert_eq!(slot_window(&vec![info(6000); 100], max_doc), 1 << 17);
        assert_eq!(slot_window(&vec![info(128); 5000], max_doc), MAX_WINDOW);
    }
}
