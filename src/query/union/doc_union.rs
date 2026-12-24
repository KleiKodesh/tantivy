//! The docs of several postings asked in ascending order: only the postings
//! behind the asked doc move.

use std::cmp::Reverse;
use std::collections::binary_heap::{BinaryHeap, PeekMut};
use std::io;

use crate::docset::{DocSet, TERMINATED};
use crate::index::InvertedIndexReader;
use crate::postings::{Postings, SegmentPostings};
use crate::schema::{Field, IndexRecordOption, Term};
use crate::DocId;

/// The union of several postings, asked for docs in ascending order: only the
/// postings behind the asked doc move (a min-heap by current doc), so a doc
/// costs the terms that hold it, not every term
/// ([`SimpleUnion`](super::SimpleUnion) asks each one, and a slot can hold
/// thousands).
pub struct DocUnion<P = SegmentPostings> {
    postings: Vec<P>,
    /// The postings holding the most docs ([`HEAVY_SHARE`]): asked directly,
    /// outside the heap. A common word's own spelling holds most of the
    /// union's docs and moves on nearly every doc; in the heap each move is
    /// a sift through every level, here it is one compare.
    heavy: Vec<u32>,
    /// The other postings, a min-heap by current doc: only those behind the
    /// asked doc move (rare spellings sit deep in it, untouched).
    heap: BinaryHeap<Reverse<(DocId, u32)>>,
    /// The current doc (the least of every posting's).
    cur: DocId,
    /// The summed doc counts of the terms (an upper bound of the docs).
    docs: u32,
    /// The heap's postings on the current doc ([`DocUnion::positions`]'s scratch).
    at: Vec<u32>,
}

/// Moves `p` (behind `target`) to its first doc at or after `target`: one
/// step first (a common spelling's next doc is most often the one asked:
/// the next doc of the block, no skip-list walk), a seek only past it.
fn step<P: DocSet>(p: &mut P, target: DocId) -> DocId {
    let d = p.advance();
    if d < target {
        p.seek(target)
    } else {
        d
    }
}

/// A posting holding at least this share of the union's summed docs (in
/// eighths: at most eight such) is asked outside the heap.
const HEAVY_SHARE: u64 = 8;

impl DocUnion<SegmentPostings> {
    /// The union of `terms` in this segment; None when no term is in it.
    pub fn open<S: AsRef<str>>(
        inverted: &InvertedIndexReader,
        field: Field,
        terms: &[S],
        option: IndexRecordOption,
    ) -> io::Result<Option<DocUnion>> {
        let mut postings = Vec::new();
        for t in terms {
            if let Some(p) =
                inverted.read_postings(&Term::from_field_text(field, t.as_ref()), option)?
            {
                postings.push(p);
            }
        }
        Ok(DocUnion::new(postings))
    }
}

impl<P: Postings> DocUnion<P> {
    /// The union of these postings, on the least of their current docs; None
    /// when there are none.
    pub fn new(postings: Vec<P>) -> Option<DocUnion<P>> {
        if postings.is_empty() {
            return None;
        }
        let docs = postings
            .iter()
            .map(|p| p.size_hint())
            .fold(0u32, u32::saturating_add);
        let total: u64 = postings.iter().map(|p| u64::from(p.size_hint())).sum();
        let mut heavy = Vec::new();
        let mut heap = BinaryHeap::with_capacity(postings.len());
        for (i, p) in postings.iter().enumerate() {
            if p.doc() == TERMINATED {
                continue;
            }
            if u64::from(p.size_hint()) * HEAVY_SHARE >= total {
                heavy.push(i as u32);
            } else {
                heap.push(Reverse((p.doc(), i as u32)));
            }
        }
        let mut union = DocUnion {
            postings,
            heavy,
            heap,
            cur: 0,
            docs,
            at: Vec::new(),
        };
        union.cur = union.least();
        Some(union)
    }

    #[cfg(test)]
    pub(crate) fn postings(&self) -> &[P] {
        &self.postings
    }

    /// The least current doc of every posting.
    fn least(&self) -> DocId {
        let mut d = self.heap.peek().map_or(TERMINATED, |r| r.0 .0);
        for &i in &self.heavy {
            d = d.min(self.postings[i as usize].doc());
        }
        d
    }

    /// The summed doc counts of the terms.
    pub fn docs(&self) -> u32 {
        self.docs
    }

    /// The current doc (TERMINATED: none left).
    pub fn doc(&self) -> DocId {
        self.cur
    }

    /// The first doc at or after `target` a term holds: every posting
    /// behind it moved there or past it (the heap's top moved in place).
    pub fn seek(&mut self, target: DocId) -> DocId {
        if self.cur >= target {
            return self.cur;
        }
        let mut least = TERMINATED;
        for &i in &self.heavy {
            let p = &mut self.postings[i as usize];
            let d = if p.doc() < target {
                step(p, target)
            } else {
                p.doc()
            };
            least = least.min(d);
        }
        while let Some(mut top) = self.heap.peek_mut() {
            let Reverse((at, i)) = *top;
            if at >= target {
                least = least.min(at);
                break;
            }
            let next = step(&mut self.postings[i as usize], target);
            if next == TERMINATED {
                PeekMut::pop(top);
            } else {
                *top = Reverse((next, i));
            }
        }
        self.cur = least;
        least
    }

    /// The doc after the current one.
    pub fn advance(&mut self) -> DocId {
        let d = self.cur;
        if d == TERMINATED {
            return d;
        }
        self.seek(d + 1)
    }

    /// True when a term holds `doc` (docs asked in ascending order).
    pub fn holds(&mut self, doc: DocId) -> bool {
        self.seek(doc) == doc
    }

    /// Appends the positions of every term at the current doc to `out`,
    /// sorted and deduplicated (postings opened with positions; `out` is
    /// taken to be empty).
    pub fn positions(&mut self, out: &mut Vec<u32>) {
        self.positions_with_offset(0, out);
    }

    /// [`positions`](Self::positions), each plus `offset`.
    pub(crate) fn positions_with_offset(&mut self, offset: u32, out: &mut Vec<u32>) {
        let sources = self.at_current(|p| p.append_positions_with_offset(offset, out));
        if sources > 1 {
            out.sort_unstable();
        }
        // one term too: it can stand twice at a position (two tokens there)
        out.dedup();
    }

    /// The summed frequencies of the terms at the current doc.
    pub(crate) fn term_freq(&mut self) -> u32 {
        let mut freq = 0;
        self.at_current(|p| freq += p.term_freq());
        freq
    }

    /// Calls `each` with every posting that holds the current doc; returns
    /// how many do.
    fn at_current(&mut self, mut each: impl FnMut(&mut P)) -> usize {
        let d = self.cur;
        if d == TERMINATED {
            return 0;
        }
        let mut sources = 0;
        for &i in &self.heavy {
            let p = &mut self.postings[i as usize];
            if p.doc() == d {
                each(p);
                sources += 1;
            }
        }
        // the heap's postings on `d` are its top ones: taken off and put
        // back (not a walk over every term's entry)
        if self.heap.peek().is_some_and(|r| r.0 .0 == d) {
            self.at.clear();
            while let Some(&Reverse((top, i))) = self.heap.peek() {
                if top != d {
                    break;
                }
                self.heap.pop();
                self.at.push(i);
            }
            for &i in &self.at {
                each(&mut self.postings[i as usize]);
                self.heap.push(Reverse((d, i)));
            }
            sources += self.at.len();
        }
        sources
    }
}
