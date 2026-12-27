//! The posting lists of several terms in one segment, opened once for every cursor that reads
//! their union.

use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

use common::{BinarySerializable, VInt};
use rayon::prelude::*;

use super::doc_union::MAX_WINDOW;
use crate::directory::OwnedBytes;
use crate::docset::{DocSet, TERMINATED};
use crate::index::{InvertedIndexReader, SegmentReader, UndecodedPostings};
use crate::postings::compression::{
    compressed_block_size, BlockDecoder, VIntDecoder, COMPRESSION_BLOCK_SIZE,
};
use crate::postings::{
    decode_block, read_skip_entry, read_skip_entry_last_doc, skip_entry_len,
    split_into_skips_and_postings, written_option, BlockInfo, Postings, TermInfo,
};
use crate::schema::{Field, IndexRecordOption, Term};
use crate::DocId;

/// From this many blocks on (or lists that are only opened), lists are read in parts on the current
/// rayon pool. (The crate's tests split from 2 on.)
const PARALLEL_READS: usize = if cfg!(test) { 2 } else { 2048 };

/// From this many postings on, they are put in doc order on the current rayon pool.
const PARALLEL_SORT: usize = if cfg!(test) { 2 } else { 1 << 15 };

/// Lists in fewer docs are decoded when they are opened (32 blocks; a big segment: more, see
/// [`decoded_below`]).
const DECODED_BELOW: u32 = if cfg!(test) { 512 } else { 32 * 128 };

/// Lists in fewer docs than this are decoded when they are opened: a cursor would decode a sparser
/// list's block again for every window ([`MAX_WINDOW`]) it reaches over.
fn decoded_below(max_doc: DocId) -> u32 {
    let one_block_a_window = COMPRESSION_BLOCK_SIZE as u32 * (max_doc / MAX_WINDOW);
    DECODED_BELOW.max(one_block_a_window)
}

/// How often lists were opened in this process ([`TermLists::opened`]).
static OPENED: AtomicUsize = AtomicUsize::new(0);

/// See [`TermLists::postings_read`].
static POSTINGS_READ: AtomicU64 = AtomicU64::new(0);

/// The postings one reader read, added to what [`TermLists::postings_read`] tells when it is
/// dropped: threads that read at once do not meet at the shared count for every block.
#[derive(Default)]
pub(super) struct PostingsRead(pub(super) u64);

impl Drop for PostingsRead {
    fn drop(&mut self) {
        POSTINGS_READ.fetch_add(self.0, Ordering::Relaxed);
    }
}

/// The posting lists of several terms in one segment, read when they are opened and shared by
/// every [`DocUnion`](super::DocUnion) over them, on any thread.
///
/// A search reads one segment on several threads, each with its own cursors. What does not depend
/// on the cursor is here, once:
///
/// - The docs of the lists of few blocks (most terms of a broad expansion) are decoded when they
///   are opened, each block once, into one set of docs.
/// - Which of the lists shorter than one block holds a doc is decoded with them, its positions when
///   they are first asked.
/// - Of a longer list its bytes are here (nothing is copied on a memory-mapped index). A cursor
///   holds only its place in the list ([`BlockPlace`]): decode buffers belong to the union, not to
///   the list.
///
/// Whatever can fail to read fails when the lists are opened.
pub struct TermLists {
    pub(super) max_doc: DocId,
    /// Only docs before this one are in the union ([`TermLists::open_within`]).
    pub(super) end: DocId,
    /// The summed doc counts of the terms.
    pub(super) docs: u64,
    /// The option the lists were asked with.
    pub(super) option: IndexRecordOption,
    /// The doc count of the most frequent term.
    largest: u32,
    /// The lists of one block or more a cursor reads itself, the sparsest first.
    pub(super) long: Box<[LongList]>,
    /// The docs of the first so many of `long` are in `decoded`: cursors read them only for the
    /// terms of a doc.
    pub(super) long_decoded: usize,
    /// The docs of every list not in `long[long_decoded..]`. None: opened for the positions alone
    /// ([`TermLists::open_places`]).
    pub(super) decoded: Option<DecodedDocs>,
    /// The lists shorter than one block by term. None when docs alone were asked.
    pub(super) short_terms: Option<ShortTerms>,
}

impl TermLists {
    /// The lists of the terms of `infos` (terms of `inverted`, a segment of `max_doc` docs).
    pub fn open(
        inverted: &InvertedIndexReader,
        infos: &[TermInfo],
        option: IndexRecordOption,
        max_doc: DocId,
    ) -> io::Result<TermLists> {
        Self::open_within(inverted, infos, option, max_doc, 0..max_doc)
    }

    /// As [`open`](Self::open), for a reader of `docs` alone: the union has no other doc. Of each
    /// list only the blocks there are read (its skip data says which), and a list without a doc
    /// there is left out, so thousands of terms cost what they have in those docs, not in the
    /// segment. (The doc counts stay those of the whole lists.)
    pub fn open_within(
        inverted: &InvertedIndexReader,
        infos: &[TermInfo],
        option: IndexRecordOption,
        max_doc: DocId,
        docs: Range<DocId>,
    ) -> io::Result<TermLists> {
        Self::open_lists(inverted, infos, option, max_doc, docs, true)
    }

    /// As [`open_within`](Self::open_within), with positions, for a
    /// [`PositionsOf`](super::PositionsOf) alone: which docs the union has is not read.
    pub fn open_places(
        inverted: &InvertedIndexReader,
        infos: &[TermInfo],
        max_doc: DocId,
        docs: Range<DocId>,
    ) -> io::Result<TermLists> {
        let option = IndexRecordOption::WithFreqsAndPositions;
        Self::open_lists(inverted, infos, option, max_doc, docs, false)
    }

    fn open_lists(
        inverted: &InvertedIndexReader,
        infos: &[TermInfo],
        option: IndexRecordOption,
        max_doc: DocId,
        docs: Range<DocId>,
        with_docs: bool,
    ) -> io::Result<TermLists> {
        OPENED.fetch_add(1, Ordering::Relaxed);
        let docs = docs.start..docs.end.min(max_doc);
        let is_whole = docs.start == 0 && docs.end == max_doc;
        let decoded_below = decoded_below(max_doc);
        let (mut decoded, mut long): (Vec<&TermInfo>, Vec<&TermInfo>) =
            infos.iter().partition(|info| info.doc_freq < decoded_below);
        long.sort_by_key(|info| info.doc_freq);
        // The lists of `infos` a cursor reads. `at_doc`: each on its first doc, those without one in
        // `docs` left out.
        let open = |infos: &[&TermInfo], at_doc: bool| -> io::Result<Vec<LongList>> {
            let lists = in_parts(infos, infos.len(), |part| {
                let mut read = PostingsRead::default();
                let mut lists = Vec::with_capacity(part.len());
                for info in part {
                    let mut list = LongList::open(inverted.read_undecoded(info, option)?)?;
                    if at_doc {
                        list.read_first_doc(docs.start, &mut read);
                    }
                    if list.first_doc < docs.end {
                        lists.push(list);
                    }
                }
                Ok(lists)
            })?;
            Ok(lists.into_iter().flatten().collect())
        };
        let mut middling: Vec<LongList> = Vec::new();
        let mut short_docs = Vec::new();
        let mut short_terms = None;
        if option != IndexRecordOption::Basic {
            let (mut short, mut others): (Vec<&TermInfo>, Vec<&TermInfo>) = decoded
                .into_iter()
                .partition(|info| (info.doc_freq as usize) < COMPRESSION_BLOCK_SIZE);
            let whole = 0..max_doc;
            short_docs = in_parts(&short, blocks(&short), |part| {
                read_docs(inverted, part, &whole)
            })?
            .concat();
            if !is_whole {
                drop_outside(&mut short, &mut short_docs, &docs);
            }
            short_terms = Some(ShortTerms::open(
                inverted,
                &short,
                &short_docs,
                option,
                &docs,
            )?);
            short_docs.retain(|doc| docs.contains(doc));
            others.sort_by_key(|info| info.doc_freq);
            // (reading their docs tells the first of each: no block is decoded for that alone)
            middling = open(&others, !with_docs && !is_whole)?;
            decoded = others;
        }
        let decoded = match with_docs {
            true => {
                let (decoded, firsts) =
                    DecodedDocs::read(inverted, short_docs, &decoded, max_doc, &docs)?;
                for (list, first) in middling.iter_mut().zip(firsts) {
                    list.first_doc = first;
                    list.seek_first_place(docs.start);
                }
                middling.retain(|list| list.first_doc < docs.end);
                Some(decoded)
            }
            false => None,
        };
        let long_decoded = middling.len();
        let lists = middling.into_iter().chain(open(&long, true)?);
        Ok(TermLists {
            max_doc,
            end: docs.end,
            docs: infos.iter().map(|info| u64::from(info.doc_freq)).sum(),
            option,
            largest: infos.iter().map(|info| info.doc_freq).max().unwrap_or(0),
            long: lists.collect(),
            long_decoded,
            decoded,
            short_terms,
        })
    }

    /// The lists of `terms` in `segment`. None when no term is in it.
    pub fn of_terms<S: AsRef<str>>(
        segment: &SegmentReader,
        field: Field,
        terms: &[S],
        option: IndexRecordOption,
    ) -> crate::Result<Option<TermLists>> {
        Self::of_terms_within(segment, field, terms, option, 0..segment.max_doc())
    }

    /// As [`of_terms`](Self::of_terms), for a reader of `docs` alone
    /// ([`open_within`](Self::open_within)).
    pub fn of_terms_within<S: AsRef<str>>(
        segment: &SegmentReader,
        field: Field,
        terms: &[S],
        option: IndexRecordOption,
        docs: Range<DocId>,
    ) -> crate::Result<Option<TermLists>> {
        let inverted = segment.inverted_index(field)?;
        let mut infos = Vec::with_capacity(terms.len());
        for term in terms {
            infos.extend(inverted.get_term_info(&Term::from_field_text(field, term.as_ref()))?);
        }
        if infos.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self::open_within(
            &inverted,
            &infos,
            option,
            segment.max_doc(),
            docs,
        )?))
    }

    /// How often lists were opened in this process, for tests: a search opens a word's once per
    /// segment.
    #[doc(hidden)]
    pub fn opened() -> usize {
        OPENED.load(Ordering::Relaxed)
    }

    /// The postings (term and doc) read so far in this process, for tests: every one of a block
    /// each time the block is decoded, and once more each one put in doc order to tell a doc's
    /// terms. A reader's are added when it is dropped. Not counted: a list shorter than one block
    /// that is decoded again for its positions.
    #[doc(hidden)]
    pub fn postings_read() -> u64 {
        POSTINGS_READ.load(Ordering::Relaxed)
    }

    /// The summed doc counts of the terms.
    pub fn docs(&self) -> u64 {
        self.docs
    }

    /// Whether they were opened with [`open_places`](Self::open_places).
    pub fn is_places_alone(&self) -> bool {
        self.decoded.is_none()
    }

    /// The lists of one block or more: what telling the terms of a doc passes over.
    pub fn long_lists(&self) -> usize {
        self.long.len()
    }

    /// The doc count of the most frequent of the terms.
    pub fn largest_doc_freq(&self) -> u32 {
        self.largest
    }
}

/// The summed doc counts of `lists`.
pub(super) fn summed_docs(lists: &[LongList]) -> u64 {
    lists.iter().map(|list| u64::from(list.doc_freq)).sum()
}

/// The first index from `from` on whose item is not `behind` (the items that are come first):
/// a few steps when it is near.
pub(super) fn gallop<T>(items: &[T], from: usize, behind: impl Fn(&T) -> bool) -> usize {
    let mut low = from;
    let mut step = 1;
    while low + step <= items.len() && behind(&items[low + step - 1]) {
        low += step;
        step *= 2;
    }
    let high = (low + step).min(items.len());
    low + items[low..high].partition_point(behind)
}

/// The blocks of `infos`.
fn blocks(infos: &[&TermInfo]) -> usize {
    infos
        .iter()
        .map(|info| info.doc_freq as usize / COMPRESSION_BLOCK_SIZE + 1)
        .sum()
}

/// Whether `reads` reads are split on the current rayon pool. A thread of no pool reads them
/// itself (asking rayon for its threads there would start the global pool).
fn split(reads: usize) -> bool {
    reads >= PARALLEL_READS && on_a_pool()
}

pub(super) fn on_a_pool() -> bool {
    rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
}

/// `read` over `infos` (`reads` reads in all), many in parts ([`split`]). The parts come in order.
fn in_parts<T: Send>(
    infos: &[&TermInfo],
    reads: usize,
    read: impl Fn(&[&TermInfo]) -> io::Result<Vec<T>> + Sync + Send,
) -> io::Result<Vec<Vec<T>>> {
    if split(reads) && infos.len() > 1 {
        infos
            .par_chunks(infos.len().div_ceil(rayon::current_num_threads() * 4))
            .map(read)
            .collect()
    } else {
        Ok(vec![read(infos)?])
    }
}

/// Drops the lists of `infos` without a doc in `within` and their docs (`docs`: the docs of
/// `infos`, one list after the other).
fn drop_outside(infos: &mut Vec<&TermInfo>, docs: &mut Vec<DocId>, within: &Range<DocId>) {
    let (mut from, mut kept) = (0, 0);
    infos.retain(|info| {
        let list = from..from + info.doc_freq as usize;
        from = list.end;
        let is_kept = docs[list.clone()].iter().any(|doc| within.contains(doc));
        if is_kept {
            let to = kept;
            kept += list.len();
            docs.copy_within(list, to);
        }
        is_kept
    });
    docs.truncate(kept);
}

/// Calls `each` with the docs in `within` of every block of `infos`, one list after the other, read
/// with one reused reader. Blocks before `within` are passed over by the skip data. Returns each
/// list's first doc there (TERMINATED: none).
fn read_blocks_of(
    inverted: &InvertedIndexReader,
    infos: &[&TermInfo],
    within: &Range<DocId>,
    mut each: impl FnMut(&[DocId]),
) -> io::Result<Vec<DocId>> {
    let mut firsts = Vec::with_capacity(infos.len());
    let Some((first, others)) = infos.split_first() else {
        return Ok(firsts);
    };
    let mut reader = inverted.read_block_postings_from_terminfo(first, IndexRecordOption::Basic)?;
    let mut others = others.iter();
    let mut postings = PostingsRead::default();
    loop {
        let mut first_doc = TERMINATED;
        let mut from = match within.start {
            0 => 0,
            start => reader.seek(start),
        };
        while let Some(block) = reader.docs().get(from..).filter(|block| !block.is_empty()) {
            postings.0 += block.len() as u64;
            from = 0;
            let is_last = block[block.len() - 1] >= within.end;
            let inside = match is_last {
                true => &block[..block.partition_point(|&doc| doc < within.end)],
                false => block,
            };
            first_doc = first_doc.min(inside.first().copied().unwrap_or(TERMINATED));
            each(inside);
            if is_last {
                break;
            }
            reader.advance();
        }
        firsts.push(first_doc);
        let Some(info) = others.next() else {
            return Ok(firsts);
        };
        inverted.reset_block_postings_from_terminfo(info, &mut reader)?;
    }
}

/// The docs in `within` of `infos`, one list after the other.
fn read_docs(
    inverted: &InvertedIndexReader,
    infos: &[&TermInfo],
    within: &Range<DocId>,
) -> io::Result<Vec<DocId>> {
    let mut docs = Vec::new();
    read_blocks_of(inverted, infos, within, |block| {
        docs.extend_from_slice(block)
    })?;
    Ok(docs)
}

/// The docs in a [`Chunk`] of [`DecodedDocs`].
const CHUNK_DOCS: u32 = 1 << 16;
/// The words of a chunk held as bits.
const CHUNK_WORDS: usize = CHUNK_DOCS as usize / 64;
/// A chunk of more docs is held as bits: 8 KB, no more than its docs would take.
const FEW_DOCS: usize = 4096;

/// The docs of several lists, each once. The segment's docs are cut in chunks, each held in the
/// smaller of two forms: a search holds these docs once per word, so they take 2 bytes a doc, and at
/// most one bit per doc of the segment.
pub(super) struct DecodedDocs {
    chunks: Box<[Chunk]>,
    /// The docs of the chunks that hold few, in order, as they stand in their chunk.
    few: Box<[u16]>,
    /// The docs of the others, one bit each.
    bits: Box<[u64]>,
}

/// Where a chunk's docs are.
struct Chunk {
    docs: u32,
    /// Its first doc in `few`, or its first word in `bits`.
    start: u32,
}

impl Chunk {
    fn is_few(&self) -> bool {
        self.docs as usize <= FEW_DOCS
    }
}

impl DecodedDocs {
    /// `known` docs and those in `within` of the lists of `infos`; and each list's first doc there
    /// (TERMINATED: none).
    fn read(
        inverted: &InvertedIndexReader,
        mut known: Vec<DocId>,
        infos: &[&TermInfo],
        max_doc: DocId,
        within: &Range<DocId>,
    ) -> io::Result<(DecodedDocs, Vec<DocId>)> {
        let listed: u64 = infos.iter().map(|info| u64::from(info.doc_freq)).sum();
        let reads = blocks(infos);
        if known.len() as u64 + listed <= u64::from(max_doc) / 128 {
            let parts = in_parts(infos, reads, |part| {
                let mut docs = Vec::new();
                let each = |block: &[DocId]| docs.extend_from_slice(block);
                let firsts = read_blocks_of(inverted, part, within, each)?;
                Ok(vec![(docs, firsts)])
            })?;
            let mut firsts = Vec::with_capacity(infos.len());
            for (docs, first) in parts.into_iter().flatten() {
                known.extend(docs);
                firsts.extend(first);
            }
            known.sort_unstable();
            known.dedup();
            return Ok((DecodedDocs::of_sorted(&known, max_doc), firsts));
        }
        // Many docs need no sorting in a bit per doc of the segment, held until they are cut in
        // chunks.
        let words: Vec<AtomicU64> = std::iter::repeat_with(|| AtomicU64::new(0))
            .take((max_doc as usize).div_ceil(64))
            .collect();
        let shared = split(reads);
        let set = |docs: &[DocId]| {
            for &doc in docs.iter().filter(|&&doc| doc < max_doc) {
                let (word, bit) = (&words[(doc / 64) as usize], 1u64 << (doc % 64));
                if shared {
                    word.fetch_or(bit, Ordering::Relaxed);
                } else {
                    word.store(word.load(Ordering::Relaxed) | bit, Ordering::Relaxed);
                }
            }
        };
        set(&known);
        let firsts = in_parts(infos, reads, |part| {
            read_blocks_of(inverted, part, within, &set)
        })?;
        Ok((DecodedDocs::of_bits(&words), firsts.concat()))
    }

    /// `docs` in order, each once.
    fn of_sorted(docs: &[DocId], max_doc: DocId) -> DecodedDocs {
        let mut chunks = Vec::with_capacity(max_doc.div_ceil(CHUNK_DOCS) as usize);
        let (mut few, mut bits) = (Vec::with_capacity(docs.len()), Vec::new());
        let mut rest = &docs[..docs.partition_point(|&doc| doc < max_doc)];
        for chunk in 0..max_doc.div_ceil(CHUNK_DOCS) {
            let (docs, after) =
                rest.split_at(rest.partition_point(|doc| doc / CHUNK_DOCS == chunk));
            rest = after;
            let start = if docs.len() <= FEW_DOCS {
                few.extend(docs.iter().map(|&doc| doc as u16));
                few.len() - docs.len()
            } else {
                let start = bits.len();
                bits.resize(start + CHUNK_WORDS, 0);
                for &doc in docs {
                    let at = (doc % CHUNK_DOCS) as usize;
                    bits[start + at / 64] |= 1u64 << (at % 64);
                }
                start
            };
            chunks.push(Chunk {
                docs: docs.len() as u32,
                start: start as u32,
            });
        }
        DecodedDocs {
            chunks: chunks.into_boxed_slice(),
            few: few.into_boxed_slice(),
            bits: bits.into_boxed_slice(),
        }
    }

    /// The docs whose bits are set in `words`.
    fn of_bits(words: &[AtomicU64]) -> DecodedDocs {
        let mut chunks = Vec::with_capacity(words.len().div_ceil(CHUNK_WORDS));
        let (mut few, mut bits) = (Vec::new(), Vec::new());
        for words in words.chunks(CHUNK_WORDS) {
            let words = words.iter().map(|word| word.load(Ordering::Relaxed));
            let docs = words.clone().map(u64::count_ones).sum::<u32>();
            let start = if docs as usize <= FEW_DOCS {
                let start = few.len();
                for (at, mut word) in words.enumerate() {
                    while word != 0 {
                        few.push((at as u32 * 64 + word.trailing_zeros()) as u16);
                        word &= word - 1;
                    }
                }
                start
            } else {
                let start = bits.len();
                bits.extend(words);
                bits.resize(start + CHUNK_WORDS, 0);
                start
            };
            chunks.push(Chunk {
                docs,
                start: start as u32,
            });
        }
        DecodedDocs {
            chunks: chunks.into_boxed_slice(),
            few: few.into_boxed_slice(),
            bits: bits.into_boxed_slice(),
        }
    }

    fn few(&self, chunk: &Chunk) -> &[u16] {
        &self.few[chunk.start as usize..][..chunk.docs as usize]
    }

    fn bits(&self, chunk: &Chunk) -> &[u64] {
        &self.bits[chunk.start as usize..][..CHUNK_WORDS]
    }

    /// The first doc at or after `target`. `at` is a cursor's place in `few`, moved on.
    pub(super) fn next(&self, at: &mut usize, target: DocId) -> DocId {
        let first = (target / CHUNK_DOCS) as usize;
        for (number, chunk) in self.chunks.iter().enumerate().skip(first) {
            if chunk.docs == 0 {
                continue;
            }
            let from = if number == first {
                target % CHUNK_DOCS
            } else {
                0
            };
            let found = if chunk.is_few() {
                let docs = self.few(chunk);
                let start = chunk.start as usize;
                let near = at.saturating_sub(start).min(docs.len());
                let next = gallop(docs, near, |&doc| u32::from(doc) < from);
                *at = start + next;
                docs.get(next).map(|&doc| u32::from(doc))
            } else {
                let words = self.bits(chunk);
                let word = (from / 64) as usize;
                let bits = words[word] & (!0u64 << (from % 64));
                std::iter::once((word, bits))
                    .chain((word + 1..CHUNK_WORDS).map(|word| (word, words[word])))
                    .find(|&(_, bits)| bits != 0)
                    .map(|(word, bits)| word as u32 * 64 + bits.trailing_zeros())
            };
            if let Some(doc) = found {
                return number as u32 * CHUNK_DOCS + doc;
            }
        }
        TERMINATED
    }

    /// Adds the docs that stand in `window` to it, one bit each from doc `start` on (a multiple of
    /// 64).
    pub(super) fn add_to(&self, start: DocId, window: &mut [u64]) {
        let first_word = (start / 64) as usize;
        let end_word = first_word + window.len();
        let chunks = first_word / CHUNK_WORDS..end_word.div_ceil(CHUNK_WORDS);
        for number in chunks {
            let Some(chunk) = self.chunks.get(number) else {
                return;
            };
            // the words of the window in this chunk, counted from the chunk's first
            let before = number * CHUNK_WORDS;
            let from = first_word.max(before) - before;
            let to = end_word.min(before + CHUNK_WORDS) - before;
            let window = &mut window[before + from - first_word..before + to - first_word];
            if chunk.is_few() {
                let docs = self.few(chunk);
                let first = docs.partition_point(|&doc| (doc as usize) < from * 64);
                for &doc in &docs[first..] {
                    let Some(word) = window.get_mut(doc as usize / 64 - from) else {
                        break;
                    };
                    *word |= 1u64 << (doc % 64);
                }
            } else {
                for (word, docs) in window.iter_mut().zip(&self.bits(chunk)[from..to]) {
                    *word |= docs;
                }
            }
        }
    }
}

/// The short lists by term.
///
/// A posting is named by its number: the lists one after the other, each in doc order.
pub(super) struct ShortTerms {
    lists: Box<[ShortList]>,
    /// The number of each list's first posting, and one past the last list's.
    starts: Box<[u32]>,
    /// The postings of the docs asked for ([`TermLists::open_within`]) in doc order: the doc in the high half, the posting's number in the low half.
    pub(super) by_doc: Box<[u64]>,
}

struct ShortList {
    list: UndecodedPostings,
    /// Where each doc's positions end (the frequencies added up), after them the positions of all
    /// docs. Decoded when a doc of the list is first asked.
    occurrences: OnceLock<Box<[u32]>>,
}

impl ShortTerms {
    fn open(
        inverted: &InvertedIndexReader,
        infos: &[&TermInfo],
        docs: &[DocId],
        option: IndexRecordOption,
        within: &Range<DocId>,
    ) -> io::Result<ShortTerms> {
        let mut starts = Vec::with_capacity(infos.len() + 1);
        let mut start = 0;
        for info in infos {
            starts.push(start);
            start += info.doc_freq;
        }
        starts.push(start);
        debug_assert_eq!(start as usize, docs.len());
        let lists = infos
            .iter()
            .map(|info| {
                Ok(ShortList {
                    list: inverted.read_undecoded(info, option)?,
                    occurrences: OnceLock::new(),
                })
            })
            .collect::<io::Result<_>>()?;
        let mut by_doc: Box<[u64]> = (0u64..)
            .zip(docs)
            .filter(|(_, doc)| within.contains(doc))
            .map(|(posting, &doc)| (u64::from(doc) << 32) | posting)
            .collect();
        if by_doc.len() >= PARALLEL_SORT && on_a_pool() {
            by_doc.par_sort_unstable();
        } else {
            by_doc.sort_unstable();
        }
        Ok(ShortTerms {
            lists,
            starts: starts.into_boxed_slice(),
            by_doc,
        })
    }

    /// The positions of `posting` in its doc, and its frequency.
    pub(super) fn occurrences(&self, posting: u32) -> (&[u32], u32) {
        let term = self.starts.partition_point(|&start| start <= posting) - 1;
        let docs = (self.starts[term + 1] - self.starts[term]) as usize;
        let at = (posting - self.starts[term]) as usize;
        let ShortList { list, occurrences } = &self.lists[term];
        let occurrences = occurrences.get_or_init(|| {
            // Nothing is read here; damaged bytes panic, as they do in every list's decoder.
            let mut postings = list.decode().expect("a term's postings are damaged");
            let mut ends = Vec::with_capacity(docs);
            let mut positions = Vec::new();
            let mut end = 0;
            while postings.doc() != TERMINATED {
                end += postings.term_freq();
                ends.push(end);
                postings.append_positions_with_offset(0, &mut positions);
                postings.advance();
            }
            ends.append(&mut positions);
            ends.into_boxed_slice()
        });
        let (ends, positions) = occurrences.split_at(docs);
        let start = if at == 0 { 0 } else { ends[at - 1] };
        let end = ends[at];
        // no positions: not asked, or not in the index
        let positions = positions
            .get(start as usize..end as usize)
            .unwrap_or_default();
        (positions, end - start)
    }

    #[cfg(test)]
    pub(super) fn decoded_lists(&self) -> usize {
        self.lists
            .iter()
            .filter(|list| list.occurrences.get().is_some())
            .count()
    }
}

/// A list of at least one full block, its bytes read.
pub(super) struct LongList {
    /// One entry of `entry_len` bytes per full block.
    skips: OwnedBytes,
    entry_len: usize,
    /// The blocks: the full ones, then the rest of the docs.
    blocks: OwnedBytes,
    positions: OwnedBytes,
    /// What the list was written with.
    written: IndexRecordOption,
    pub(super) doc_freq: u32,
    /// Its first doc (of those asked for, [`TermLists::open_within`]), or 0 when that was not read.
    pub(super) first_doc: DocId,
    /// The block that doc is in.
    pub(super) first_place: BlockPlace,
}

/// A cursor's place in a [`LongList`]: a block of it.
#[derive(Clone, Copy, Default)]
pub(super) struct BlockPlace {
    /// The number of positions in the blocks before it.
    positions_before: u64,
    /// Where it starts in `blocks`.
    byte_offset: u32,
    block: u32,
}

/// Lists of a cursor that keep the block they are in decoded.
const KEPT_BLOCKS: usize = if cfg!(test) { 2 } else { 32 };

/// A cursor's decode buffers, whatever the number of its lists: one block for each of the first
/// [`KEPT_BLOCKS`] lists (the sparsest, whose blocks reach over most docs: they would be decoded
/// again most often), and one for all others in turn.
pub(super) struct BlockBuffers {
    lists: usize,
    with_freqs: bool,
    /// The list and the block each buffer holds. Made with the buffers by the first block read.
    held: Vec<(u32, u32)>,
    docs: Vec<BlockDecoder>,
    freqs: Vec<BlockDecoder>,
    /// The postings of the blocks decoded, and those the cursor put in doc order.
    pub(super) postings: PostingsRead,
    /// The blocks decoded.
    #[cfg(test)]
    pub(super) decoded: usize,
}

impl BlockBuffers {
    /// For a cursor over `lists` lists, that reads the docs' frequencies if `with_freqs`.
    pub(super) fn new(lists: usize, with_freqs: bool) -> BlockBuffers {
        BlockBuffers {
            lists,
            with_freqs,
            held: Vec::new(),
            docs: Vec::new(),
            freqs: Vec::new(),
            postings: PostingsRead::default(),
            #[cfg(test)]
            decoded: 0,
        }
    }

    /// The docs and frequencies (none in a list without) of the block at `place` of `list`, the
    /// cursor's list number `at`.
    fn block(&mut self, at: usize, list: &LongList, place: &BlockPlace) -> (&BlockDecoder, &[u32]) {
        if self.held.is_empty() {
            let count = self.lists.min(KEPT_BLOCKS + 1);
            self.held = vec![(u32::MAX, u32::MAX); count];
            self.docs = vec![BlockDecoder::default(); count];
            if self.with_freqs {
                self.freqs = vec![BlockDecoder::default(); count];
            }
        }
        let slot = at.min(KEPT_BLOCKS);
        let has_freqs = self.with_freqs && list.written != IndexRecordOption::Basic;
        let block = (at as u32, place.block);
        if self.held[slot] != block {
            let freqs = self.freqs.get_mut(slot).filter(|_| has_freqs);
            list.decode(place, &mut self.docs[slot], freqs);
            self.held[slot] = block;
            self.postings.0 += self.docs[slot].output_len as u64;
            #[cfg(test)]
            {
                self.decoded += 1;
            }
        }
        let docs = &self.docs[slot];
        let freqs: &[u32] = if has_freqs {
            &self.freqs[slot].output_array()[..docs.output_len]
        } else {
            &[]
        };
        (docs, freqs)
    }
}

impl LongList {
    fn open(list: UndecodedPostings) -> io::Result<LongList> {
        let (skips, blocks) = split_into_skips_and_postings(list.doc_freq, list.postings)?;
        let skips = skips.expect("a list of a full block has skip data");
        let written = written_option(list.doc_freq, skips.len(), list.record_option);
        Ok(LongList {
            entry_len: skip_entry_len(written),
            skips,
            blocks,
            positions: list.positions,
            written,
            doc_freq: list.doc_freq,
            first_doc: 0,
            first_place: BlockPlace::default(),
        })
    }

    /// The first doc at or after `from`.
    fn read_first_doc(&mut self, from: DocId, read: &mut PostingsRead) {
        self.seek_first_place(from);
        let mut docs = BlockDecoder::default();
        self.decode(&self.first_place, &mut docs, None);
        read.0 += docs.output_len as u64;
        // (the last block is padded with TERMINATED)
        self.first_doc = docs.output(docs.seek_within_block(from));
    }

    /// The block the first doc at or after `from` is in, told by the skip data.
    fn seek_first_place(&mut self, from: DocId) {
        let mut place = BlockPlace::default();
        self.seek_block(&mut place, from);
        self.first_place = place;
    }

    fn full_blocks(&self) -> u32 {
        self.doc_freq / COMPRESSION_BLOCK_SIZE as u32
    }

    #[inline]
    fn entry(&self, block: u32) -> &[u8] {
        &self.skips.as_slice()[block as usize * self.entry_len..]
    }

    /// The last doc of `block`. TERMINATED after the full blocks.
    #[inline]
    fn last_doc(&self, block: u32) -> DocId {
        if block < self.full_blocks() {
            read_skip_entry_last_doc(self.entry(block))
        } else {
            TERMINATED
        }
    }

    /// Decodes the block at `place` (no docs once the list is spent).
    fn decode(
        &self,
        place: &BlockPlace,
        docs: &mut BlockDecoder,
        mut freqs: Option<&mut BlockDecoder>,
    ) {
        let block = place.block;
        let doc_before = match block {
            0 => 0,
            _ => self.last_doc(block - 1),
        };
        let info = if block < self.full_blocks() {
            read_skip_entry(self.entry(block), self.written).1
        } else {
            if let Some(freqs) = freqs.as_mut() {
                // (a list without frequencies in its last block leaves the buffer as it is)
                **freqs = BlockDecoder::with_val(1);
                freqs.output_len = COMPRESSION_BLOCK_SIZE;
            }
            BlockInfo::VInt {
                num_docs: self.doc_freq % COMPRESSION_BLOCK_SIZE as u32,
            }
        };
        let data: &[u8] = match info {
            BlockInfo::VInt { num_docs: 0 } => &[],
            _ => &self.blocks.as_slice()[place.byte_offset as usize..],
        };
        decode_block(info, data, doc_before, docs, freqs);
    }

    /// Moves `place` past its block, one of the full ones.
    #[inline]
    fn pass_block(&self, place: &mut BlockPlace) {
        let (_, info) = read_skip_entry(self.entry(place.block), self.written);
        if let BlockInfo::BitPacked {
            doc_num_bits,
            tf_num_bits,
            tf_sum,
            ..
        } = info
        {
            place.byte_offset += compressed_block_size(doc_num_bits + tf_num_bits) as u32;
            place.positions_before += u64::from(tf_sum);
        }
        place.block += 1;
    }

    /// Moves `place` on to the block that may hold `target`. No block is decoded.
    fn seek_block(&self, place: &mut BlockPlace, target: DocId) {
        while self.last_doc(place.block) < target {
            self.pass_block(place);
        }
    }

    /// Moves `place` on to the first doc at or after `target` and returns it. (`at`, here and
    /// below: the list's number among the cursor's.)
    pub(super) fn seek(
        &self,
        at: usize,
        place: &mut BlockPlace,
        target: DocId,
        buffers: &mut BlockBuffers,
    ) -> DocId {
        self.seek_block(place, target);
        let (docs, _) = buffers.block(at, self, place);
        // (the last block is padded with TERMINATED)
        docs.output(docs.seek_within_block(target))
    }

    /// Calls `each` with the docs in `from..end`, a part of a block at a time, and moves `place`
    /// on to the first doc after them, which is returned.
    pub(super) fn read_docs(
        &self,
        at: usize,
        place: &mut BlockPlace,
        from: DocId,
        end: DocId,
        buffers: &mut BlockBuffers,
        mut each: impl FnMut(&[DocId]),
    ) -> DocId {
        self.read_blocks(place, from, |list, place| {
            let (docs, _) = buffers.block(at, list, place);
            let (first, last) = list.part(place, from, end, docs);
            let docs = docs.output_array();
            each(&docs[first..last]);
            docs.get(last).copied()
        })
    }

    /// Calls `each` with every doc in `from..end`, the number of the list's positions before its own, and
    /// its frequency (1 in a list without), and moves `place` on to the first doc after them,
    /// which is returned.
    pub(super) fn read_postings(
        &self,
        at: usize,
        place: &mut BlockPlace,
        from: DocId,
        end: DocId,
        buffers: &mut BlockBuffers,
        mut each: impl FnMut(DocId, u64, u32),
    ) -> DocId {
        self.read_blocks(place, from, |list, place| {
            let (docs, freqs) = buffers.block(at, list, place);
            let (first, last) = list.part(place, from, end, docs);
            let docs = docs.output_array();
            if list.written != IndexRecordOption::Basic {
                // (a list written without positions has none to count: its blocks do not say how
                // many occurrences are before them)
                let count = |freq: &u32| match list.written {
                    IndexRecordOption::WithFreqsAndPositions => u64::from(*freq),
                    _ => 0,
                };
                let mut position =
                    place.positions_before + freqs[..first].iter().map(count).sum::<u64>();
                for (&doc, freq) in docs[first..last].iter().zip(&freqs[first..last]) {
                    each(doc, position, *freq);
                    position += count(freq);
                }
            } else {
                docs[first..last].iter().for_each(|&doc| each(doc, 0, 1));
            }
            docs.get(last).copied()
        })
    }

    /// Calls `found` with the place in `docs` (in order, after those asked before) of each doc the
    /// list holds and its positions there, and moves `place` on past `docs`. The list's blocks and
    /// `docs` are gone through side by side. Only the blocks that may hold one of `docs` are
    /// decoded, and the frequencies of those that do. Nothing is found in a list written without
    /// positions.
    pub(super) fn read_positions_of(
        &self,
        place: &mut ListPlace,
        docs: &[DocId],
        buffers: &mut ListBuffers,
        mut found: impl FnMut(usize, DocPositions),
    ) {
        if self.written != IndexRecordOption::WithFreqsAndPositions {
            return;
        }
        let ListBuffers {
            docs: block,
            freqs,
            positions,
            postings,
        } = buffers;
        let ListPlace {
            next,
            block: place,
            positions: positions_place,
        } = place;
        let mut at = docs.partition_point(|&doc| doc < *next);
        while let Some(&first) = docs.get(at) {
            self.seek_block(place, first);
            let last = self.last_doc(place.block);
            // (the last block: both at once)
            let mut has_freqs = place.block >= self.full_blocks();
            self.decode(place, block, has_freqs.then_some(&mut *freqs));
            *postings += block.output_len as u64;
            let block = block.output_array();
            let (mut in_block, mut counted) = (0, 0);
            let mut before = place.positions_before;
            while let Some(&doc) = docs.get(at).filter(|&&doc| doc <= last) {
                in_block = gallop(block, in_block, |&listed| listed < doc);
                // (the last block is padded with TERMINATED)
                let listed = block.get(in_block).copied().unwrap_or(TERMINATED);
                *next = listed;
                if listed == TERMINATED {
                    return;
                }
                if listed > doc {
                    at = gallop(docs, at, |&doc| doc < listed);
                    continue;
                }
                if !has_freqs {
                    self.decode_freqs(place, freqs);
                    has_freqs = true;
                }
                let freqs = freqs.output_array();
                let passed = freqs[counted..in_block].iter();
                before += passed.map(|&freq| u64::from(freq)).sum::<u64>();
                counted = in_block;
                found(
                    at,
                    DocPositions {
                        list: self,
                        place: &mut *positions_place,
                        buffers: &mut *positions,
                        before,
                        freq: freqs[in_block],
                    },
                );
                at += 1;
                in_block += 1;
                *next = block.get(in_block).copied().unwrap_or(doc + 1);
            }
        }
    }

    /// Decodes the frequencies of the block at `place`, one of the full ones.
    fn decode_freqs(&self, place: &BlockPlace, freqs: &mut BlockDecoder) {
        let (_, info) = read_skip_entry(self.entry(place.block), self.written);
        if let BlockInfo::BitPacked {
            doc_num_bits,
            strict_delta_encoded,
            tf_num_bits,
            ..
        } = info
        {
            let start = place.byte_offset as usize + compressed_block_size(doc_num_bits);
            let data = &self.blocks.as_slice()[start..];
            freqs.uncompress_block_unsorted(data, tf_num_bits, strict_delta_encoded);
        }
    }

    /// The docs in `from..end` of the decoded block at `place`: the first, and one past the last.
    fn part(
        &self,
        place: &BlockPlace,
        from: DocId,
        end: DocId,
        docs: &BlockDecoder,
    ) -> (usize, usize) {
        let first = docs.seek_within_block(from);
        let last = if self.last_doc(place.block) < end {
            docs.output_len
        } else {
            docs.seek_within_block(end)
        };
        (first, last)
    }

    /// `read` on each block that may hold docs in `from..end`. It returns the block's first doc
    /// after them, if any. The first of the list is returned.
    fn read_blocks(
        &self,
        place: &mut BlockPlace,
        from: DocId,
        mut read: impl FnMut(&LongList, &BlockPlace) -> Option<DocId>,
    ) -> DocId {
        self.seek_block(place, from);
        loop {
            if let Some(next) = read(self, place) {
                return next;
            }
            if place.block >= self.full_blocks() {
                return TERMINATED;
            }
            self.pass_block(place);
        }
    }
}

/// Where [`PositionsOf`](super::PositionsOf) is in a list.
pub(super) struct ListPlace {
    /// None of the list's docs not read yet is before this one.
    next: DocId,
    block: BlockPlace,
    positions: PositionPlace,
}

impl ListPlace {
    /// At its first doc.
    pub(super) fn first_of(list: &LongList) -> ListPlace {
        ListPlace {
            next: list.first_doc,
            block: list.first_place,
            positions: PositionPlace::default(),
        }
    }
}

/// Decode buffers for lists read one after the other ([`LongList::read_positions_of`]).
pub(super) struct ListBuffers {
    docs: BlockDecoder,
    freqs: BlockDecoder,
    positions: PositionBuffers,
    /// The postings of the blocks decoded.
    pub(super) postings: u64,
}

impl Default for ListBuffers {
    fn default() -> ListBuffers {
        ListBuffers {
            docs: BlockDecoder::default(),
            freqs: BlockDecoder::default(),
            positions: PositionBuffers::new(1),
            postings: 0,
        }
    }
}

impl ListBuffers {
    /// Before each list: what is held is another's.
    pub(super) fn start_list(&mut self) {
        self.positions.forget();
    }
}

/// The positions of a doc of a list.
pub(super) struct DocPositions<'a> {
    list: &'a LongList,
    place: &'a mut PositionPlace,
    buffers: &'a mut PositionBuffers,
    before: u64,
    freq: u32,
}

impl DocPositions<'_> {
    pub(super) fn append_to(self, output: &mut Vec<u32>) {
        let DocPositions {
            list,
            place,
            buffers,
            before,
            freq,
        } = self;
        buffers.append(list, 0, place, before, freq, 0, output);
    }
}

/// A block of a list's positions, and where it starts: the last one read.
#[derive(Clone, Copy, Default)]
struct PositionPlace {
    block: u32,
    byte_offset: u32,
}

/// Decoded blocks of positions a [`PositionReader`] holds.
const POSITION_BLOCKS: usize = 8;

/// Reads positions of the long lists. Whatever their number, it holds [`POSITION_BLOCKS`] decoded
/// blocks: a doc after the last one asked is often in the same block, for the few lists that hold
/// most of the docs.
pub(super) struct PositionReader {
    /// Per list.
    places: Box<[PositionPlace]>,
    buffers: PositionBuffers,
}

impl PositionReader {
    pub(super) fn new(lists: &TermLists) -> PositionReader {
        PositionReader {
            places: vec![PositionPlace::default(); lists.long.len()].into_boxed_slice(),
            buffers: PositionBuffers::new(POSITION_BLOCKS),
        }
    }

    /// Appends to `output` the positions of a doc of list `at`, each plus `offset`: its `freq`
    /// ones after the list's first `before` ([`LongList::read_postings`]).
    pub(super) fn append(
        &mut self,
        lists: &TermLists,
        at: u32,
        before: u64,
        freq: u32,
        offset: u32,
        output: &mut Vec<u32>,
    ) {
        let list = &lists.long[at as usize];
        let place = &mut self.places[at as usize];
        self.buffers
            .append(list, at, place, before, freq, offset, output);
    }
}

/// Decoded blocks of positions.
struct PositionBuffers {
    /// The list and the block each buffer holds.
    held: Box<[(u32, u32)]>,
    buffers: Box<[BlockDecoder]>,
    /// The buffer that is filled next.
    turn: usize,
}

impl PositionBuffers {
    fn new(blocks: usize) -> PositionBuffers {
        PositionBuffers {
            held: vec![(u32::MAX, u32::MAX); blocks].into_boxed_slice(),
            buffers: vec![BlockDecoder::default(); blocks].into_boxed_slice(),
            turn: 0,
        }
    }

    fn forget(&mut self) {
        self.held.fill((u32::MAX, u32::MAX));
    }

    /// See [`PositionReader::append`]. `at`: the number of `list`.
    #[allow(clippy::too_many_arguments)]
    fn append(
        &mut self,
        list: &LongList,
        at: u32,
        place: &mut PositionPlace,
        before: u64,
        freq: u32,
        offset: u32,
        output: &mut Vec<u32>,
    ) {
        let mut bytes = list.positions.as_slice();
        if bytes.is_empty() {
            return; // no positions: not asked, or not in the index
        }
        let widths_len = VInt::deserialize(&mut bytes)
            .expect("a term's positions are damaged")
            .0 as usize;
        let (widths, positions) = bytes.split_at(widths_len);
        let mut block = (before / COMPRESSION_BLOCK_SIZE as u64) as u32;
        let mut first = (before % COMPRESSION_BLOCK_SIZE as u64) as usize;
        let mut left = freq as usize;
        let mut position = offset;
        while left > 0 {
            let part = left.min(COMPRESSION_BLOCK_SIZE - first);
            let decoded = self
                .block(at, place, block, widths, positions)
                .output_array();
            output.extend(decoded[first..first + part].iter().map(|&delta| {
                position += delta;
                position
            }));
            left -= part;
            first = 0;
            block += 1;
        }
    }

    /// Block `block` of the positions of list `at`, decoded.
    fn block(
        &mut self,
        at: u32,
        place: &mut PositionPlace,
        block: u32,
        widths: &[u8],
        positions: &[u8],
    ) -> &BlockDecoder {
        if let Some(held) = self.held.iter().position(|&held| held == (at, block)) {
            return &self.buffers[held];
        }
        if place.block > block {
            *place = PositionPlace::default(); // a doc asked again
        }
        let passed = &widths[place.block as usize..block as usize];
        let bits: usize = passed.iter().map(|&width| usize::from(width)).sum();
        place.block = block;
        place.byte_offset += (bits * COMPRESSION_BLOCK_SIZE / 8) as u32;
        let data = &positions[place.byte_offset as usize..];
        let turn = self.turn;
        self.turn = (turn + 1) % self.buffers.len();
        self.held[turn] = (at, block);
        let buffer = &mut self.buffers[turn];
        match widths.get(block as usize) {
            Some(&width) => {
                buffer.uncompress_block_unsorted(data, width, false);
            }
            None => buffer.uncompress_vint_unsorted_until_end(data),
        }
        buffer
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;

    /// Built either way, the docs are those given, for every reader; few of them take 2 bytes each,
    /// whatever the size of the segment.
    #[test]
    fn decoded_docs_in_chunks() {
        let mut rng = StdRng::seed_from_u64(75);
        let max_doc = 5 * CHUNK_DOCS + 1000;
        // chunks of few docs, exactly the most a list of them holds, one more, all, and none
        let mut docs: Vec<DocId> = (0..300).map(|_| rng.random_range(0..CHUNK_DOCS)).collect();
        docs.extend((0..FEW_DOCS as u32).map(|at| CHUNK_DOCS + at * 16));
        docs.extend((0..=FEW_DOCS as u32).map(|at| 2 * CHUNK_DOCS + at * 15));
        docs.extend(3 * CHUNK_DOCS..4 * CHUNK_DOCS);
        docs.extend([5 * CHUNK_DOCS, max_doc - 1]);
        docs.sort_unstable();
        docs.dedup();
        let words: Vec<AtomicU64> = (0..max_doc.div_ceil(64))
            .map(|_| AtomicU64::new(0))
            .collect();
        for &doc in &docs {
            words[(doc / 64) as usize].fetch_or(1 << (doc % 64), Ordering::Relaxed);
        }
        for decoded in [
            DecodedDocs::of_sorted(&docs, max_doc),
            DecodedDocs::of_bits(&words),
        ] {
            assert_eq!(decoded.bits.len(), 2 * CHUNK_WORDS);
            assert!(decoded.few.len() <= 300 + FEW_DOCS + 2);
            let after = |target: DocId| {
                let at = docs.partition_point(|&doc| doc < target);
                docs.get(at).copied().unwrap_or(TERMINATED)
            };
            for step in [1, 7, 900, 40_000, CHUNK_DOCS] {
                let (mut at, mut target) = (0, 0);
                while target < max_doc + 100 {
                    let next = decoded.next(&mut at, target);
                    assert_eq!(next, after(target), "step {step} target {target}");
                    if next == TERMINATED {
                        break;
                    }
                    target = next + step;
                }
            }
            for window in [1usize << 10, 1 << 16, 1 << 18] {
                for start in (0..max_doc).step_by(window) {
                    let mut got = vec![0u64; window / 64];
                    decoded.add_to(start, &mut got);
                    let mut want = vec![0u64; window / 64];
                    let first = docs.partition_point(|&doc| doc < start);
                    for doc in docs[first..].iter().map(|doc| (doc - start) as usize) {
                        if doc >= window {
                            break;
                        }
                        want[doc / 64] |= 1 << (doc % 64);
                    }
                    assert_eq!(got, want, "window {window} from {start}");
                }
            }
        }
        // a rare word in a big segment
        let rare = DecodedDocs::of_sorted(&[5, 7_000_000], 8_000_000);
        assert_eq!((rare.few.len(), rare.bits.len()), (2, 0));
    }
}
