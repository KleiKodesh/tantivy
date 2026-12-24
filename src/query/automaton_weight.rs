use std::collections::hash_map::Entry;
use std::collections::BTreeSet;
use std::fmt;
use std::io;
use std::sync::{Arc, Mutex, OnceLock};

use tantivy_fst::Automaton;

use super::phrase_prefix_query::prefix_end;
use crate::index::{InvertedIndexReader, SegmentId, SegmentReader};
use crate::postings::compression::COMPRESSION_BLOCK_SIZE;
use crate::postings::BlockSegmentPostings;
use crate::postings::TermInfo;
use crate::query::{ConstScorer, Explanation, Scorer, Weight};
use crate::schema::{Field, IndexRecordOption};
use crate::termdict::{TermDictionary, TermStreamer, WithoutKeys, ZeroWidthChars};
use crate::{DocId, DocSet, Score, TantivyError, TERMINATED};

/// Collects the terms an [`AutomatonWeight`] matched in the term dictionary
/// while a search runs.
///
/// The automaton-guided walk over the term dictionary already produces the
/// bytes of every matching term; by default they are discarded
/// (`without_keys`). Attach a sink to the query (e.g.
/// [`FuzzyTermQuery::set_matched_terms_sink`](crate::query::FuzzyTermQuery::set_matched_terms_sink))
/// and the same walk stores them here instead — only the matching terms, at
/// the cost of one copy per matched term at scorer-construction time. The
/// per-document scoring loop is unaffected, and queries without a sink run
/// exactly the previous code path.
///
/// Terms are deduplicated across segments (and across repeated scorer
/// constructions, e.g. `explain`). Cloning shares the same underlying store.
#[derive(Clone, Default)]
pub struct MatchedTermsSink {
    matched: Arc<Mutex<BTreeSet<Vec<u8>>>>,
    // Set when an expansion cap left out matching terms (see `is_truncated`).
    truncated: Arc<std::sync::atomic::AtomicBool>,
}

impl MatchedTermsSink {
    /// Creates an empty sink.
    pub fn new() -> MatchedTermsSink {
        MatchedTermsSink::default()
    }

    /// Drains the collected terms as raw term-dictionary bytes
    /// (for `str` fields this is the term's UTF-8 text), sorted and
    /// deduplicated.
    pub fn take_bytes(&self) -> Vec<Vec<u8>> {
        let mut guard = self.lock();
        std::mem::take(&mut *guard).into_iter().collect()
    }

    /// Drains the collected terms as strings. Terms that are not valid UTF-8
    /// are skipped.
    pub fn take_strings(&self) -> Vec<String> {
        let mut guard = self.lock();
        std::mem::take(&mut *guard)
            .into_iter()
            .filter_map(|bytes| String::from_utf8(bytes).ok())
            .collect()
    }

    /// Number of distinct terms collected so far.
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Returns true if no term has been collected.
    pub fn is_empty(&self) -> bool {
        self.lock().is_empty()
    }

    /// True when a capped expansion reporting into this sink left out at
    /// least one matching term (in any segment). See
    /// [`AutomatonWeight::set_max_expansions`]. Not reset by `take_*`.
    pub fn is_truncated(&self) -> bool {
        self.truncated.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Records that an expansion feeding this sink was truncated (for
    /// callers that cap an expansion themselves and report it here).
    pub fn mark_truncated(&self) {
        self.truncated
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeSet<Vec<u8>>> {
        self.matched
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl fmt::Debug for MatchedTermsSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MatchedTermsSink({} terms)", self.len())
    }
}

/// Ranks a matched term for expansion capping: lower is better (e.g. the
/// edit distance of a fuzzy match). See [`AutomatonWeight::set_max_expansions`].
pub type ExpansionRank = Arc<dyn Fn(&[u8]) -> u32 + Send + Sync>;

/// The documents a capped expansion counts terms in (see
/// [`AutomatonWeight::set_term_scope`]): for a segment, its doc ranges
/// (inclusive, sorted, not overlapping), or None for the whole segment.
#[derive(Clone)]
pub struct TermScope(
    #[allow(clippy::type_complexity)]
    pub Arc<dyn Fn(&SegmentReader) -> crate::Result<Option<Vec<(DocId, DocId)>>> + Send + Sync>,
);

impl fmt::Debug for TermScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TermScope")
    }
}

/// True when the postings of `info` (a term of `inverted`) hold a document
/// inside one of `ranges` (inclusive, sorted): the first doc at or after each
/// range's start is read by seeking.
pub fn term_in_doc_ranges(
    inverted: &InvertedIndexReader,
    info: &TermInfo,
    ranges: &[(DocId, DocId)],
) -> io::Result<bool> {
    if ranges.is_empty() {
        return Ok(false);
    }
    let mut postings = inverted.read_postings_from_terminfo(info, IndexRecordOption::Basic)?;
    for &(lo, hi) in ranges {
        let mut doc = postings.doc();
        if doc < lo {
            doc = postings.seek(lo);
        }
        if doc == TERMINATED {
            return Ok(false);
        }
        if doc <= hi {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Per walked dictionary: the doc ranges its terms must reach (None: any doc).
type Scopes = Vec<Option<Vec<(DocId, DocId)>>>;

/// Whether a term read from dictionary `at` reaches its scope.
fn in_scope(
    scopes: Option<&Scopes>,
    indexes: &[&InvertedIndexReader],
    at: u32,
    info: &TermInfo,
) -> io::Result<bool> {
    match scopes.and_then(|s| s.get(at as usize)).and_then(Option::as_ref) {
        Some(ranges) => term_in_doc_ranges(indexes[at as usize], info, ranges),
        None => Ok(true),
    }
}

/// A weight struct for Fuzzy Term and Regex Queries
pub struct AutomatonWeight<A> {
    field: Field,
    automaton: Arc<A>,
    // For JSON fields, the term dictionary include terms from all paths.
    // We apply additional filtering based on the given JSON path, when searching within the term
    // dictionary. This prevents terms from unrelated paths from matching the search criteria.
    json_path_bytes: Option<Box<[u8]>>,
    // When set, the terms matched by the automaton walk are copied into this
    // sink as `scorer()` streams them. `None` keeps the key-less fast path.
    matched_terms_sink: Option<MatchedTermsSink>,
    // When set, at most this many matched terms are used per segment; the
    // rest are dropped by rank (see `matched_terms`). `None` = unlimited.
    max_expansions: Option<usize>,
    // Primary sort key for capping; `None` ranks every term 0.
    expansion_rank: Option<ExpansionRank>,
    // Characters that do not count towards a term's length when capping.
    zero_width: ZeroWidthChars,
    // Terms that always keep a slot under the cap (when they match).
    pinned_terms: Vec<Vec<u8>>,
    // When set, the cap is one cap over all these segments.
    cap_segments: Option<Vec<SegmentReader>>,
    // When set, a capped expansion keeps (and counts toward the cap) only
    // the terms with a document in the scope.
    term_scope: Option<TermScope>,
    // The expansion over `cap_segments`, computed by the first scorer.
    global_terms: OnceLock<Result<GlobalTerms, String>>,
    // Each segment's matched term infos, computed by its first scorer: the
    // other scorers of the same segment (a count or a parallel collection
    // builds one per doc range) take them from here instead of walking the
    // dictionary again (issue #55 items 27, 34). Lives as long as the
    // weight, i.e. one search; no state is kept across searches.
    // Cleared by every setter (a changed weight walks again).
    segment_terms: Mutex<Vec<(SegmentId, Arc<SegmentTerms>)>>,
}

/// One segment's walk (see `AutomatonWeight::segment_terms`): its term
/// infos, the keys for the sink (sorted; None without a sink) and whether
/// the cap left out a matching term.
struct SegmentTerms {
    infos: Vec<TermInfo>,
    keys: Option<Vec<Vec<u8>>>,
    truncated: bool,
}

/// The capped expansion over several segments.
struct GlobalTerms {
    terms: Vec<KeptTerm>,
    truncated: bool,
}

/// A kept term and, when the walk read it, its term info in each
/// dictionary holding it (`(index of the dictionary, info)`): the scorers
/// look it up again only when the walk did not read it (a pinned term).
type KeptTerm = (Vec<u8>, Option<Vec<(u32, TermInfo)>>);

impl<A> AutomatonWeight<A>
where
    A: Automaton + Send + Sync + 'static,
    A::State: Clone,
{
    /// Create a new AutomationWeight
    pub fn new<IntoArcA: Into<Arc<A>>>(field: Field, automaton: IntoArcA) -> AutomatonWeight<A> {
        AutomatonWeight {
            field,
            automaton: automaton.into(),
            json_path_bytes: None,
            matched_terms_sink: None,
            max_expansions: None,
            expansion_rank: None,
            zero_width: ZeroWidthChars::NONE,
            pinned_terms: Vec::new(),
            cap_segments: None,
            term_scope: None,
            global_terms: OnceLock::new(),
            segment_terms: Mutex::new(Vec::new()),
        }
    }

    /// Create a new AutomationWeight for a json path
    pub fn new_for_json_path<IntoArcA: Into<Arc<A>>>(
        field: Field,
        automaton: IntoArcA,
        json_path_bytes: &[u8],
    ) -> AutomatonWeight<A> {
        AutomatonWeight {
            field,
            automaton: automaton.into(),
            json_path_bytes: Some(json_path_bytes.to_vec().into_boxed_slice()),
            matched_terms_sink: None,
            max_expansions: None,
            expansion_rank: None,
            zero_width: ZeroWidthChars::NONE,
            pinned_terms: Vec::new(),
            cap_segments: None,
            term_scope: None,
            global_terms: OnceLock::new(),
            segment_terms: Mutex::new(Vec::new()),
        }
    }

    /// Copies every term the automaton matches into `sink` whenever a scorer
    /// is built (once per segment). See [`MatchedTermsSink`].
    pub fn set_matched_terms_sink(&mut self, sink: MatchedTermsSink) {
        self.segment_terms.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        self.matched_terms_sink = Some(sink);
    }

    /// Caps the expansion: when the automaton matches more than `cap` terms
    /// in a segment's dictionary, only the best `cap` of that segment are
    /// used (and reported to the sink). Without a cap, every match is used,
    /// exactly as before.
    ///
    /// Which terms are "best": the lowest [rank](Self::set_expansion_rank)
    /// first, then the shortest (in characters, see
    /// [`set_zero_width_chars`](Self::set_zero_width_chars)), then the
    /// highest document count, then byte order.
    ///
    /// Without a rank (and outside JSON paths) the cap is applied INSIDE the
    /// dictionary walk: the dictionary is walked shortest first, level by
    /// level, and the walk stops once the cap is reached, so the long tail of
    /// a broad pattern is never visited. With a rank (or in a JSON path) the
    /// whole expansion is walked once and sorted by rank (the rank is not
    /// known before a term is seen); a dictionary of 200,000 terms or more is
    /// walked in key ranges on the current rayon pool. Only the groups of
    /// zero-width variants whose place decides the cut have their documents
    /// read (to count each document once); the others are placed by bounds.
    ///
    /// The cap is per segment: an index with several segments may use up to
    /// `cap` terms in each, unless
    /// [`set_cap_across_segments`](Self::set_cap_across_segments) makes it
    /// one cap over all segments; that term set is computed once per weight
    /// (the first scorer computes it, outside any lock; scorers built at the
    /// same moment on other threads may compute it too, with the same result).
    ///
    /// When the cap leaves out a matching term, an attached
    /// [`MatchedTermsSink`] is marked truncated
    /// ([`MatchedTermsSink::is_truncated`]). Without a rank nothing extra is
    /// walked unless the cap is filled exactly at the end of a length level; then the walk
    /// searches depth first for one more match (stopping at the first; when
    /// none exists it may visit the rest of the matching subtree).
    pub fn set_max_expansions(&mut self, cap: usize) {
        self.segment_terms.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        self.max_expansions = Some(cap);
    }

    /// Makes the cap one cap over all of `segments` (normally
    /// [`Searcher::segment_readers`](crate::Searcher::segment_readers)): the
    /// segments are walked together, shortest level first, and a term's
    /// document count is summed over them, so the kept terms do not depend on
    /// how the index is split into segments. Computed once, by the first
    /// scorer. With one segment this is the per-segment cap and costs nothing.
    pub fn set_cap_across_segments(&mut self, segments: &[SegmentReader]) {
        self.segment_terms.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        self.cap_segments = (segments.len() > 1).then(|| segments.to_vec());
    }

    /// Terms that always keep a slot under the cap when the automaton matches
    /// them and the dictionary has them (e.g. the exact word typed), even when
    /// they would not rank among the best `cap`; the worst kept slot makes
    /// room.
    pub fn set_pinned_terms(&mut self, terms: Vec<Vec<u8>>) {
        self.segment_terms.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        self.pinned_terms = terms;
    }

    /// Under a cap ([`set_max_expansions`](Self::set_max_expansions)): only
    /// the matching terms with a document inside `scope` (e.g. the books a
    /// search is filtered to) are kept and counted toward the cap, so the cap
    /// and the truncation flag are those of the scope; the others are left
    /// out (they could give no hit there). Pinned terms too. Each term's
    /// postings are read to the scope's first ranges (a seek per range): for
    /// a narrow scope. Without a cap it does nothing.
    pub fn set_term_scope(&mut self, scope: TermScope) {
        self.segment_terms.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        self.term_scope = Some(scope);
    }

    /// The primary key the cap sorts by (e.g. a fuzzy match's edit distance).
    pub fn set_expansion_rank(&mut self, rank: ExpansionRank) {
        self.segment_terms.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        self.expansion_rank = Some(rank);
    }

    /// Characters that do not count towards a term's length when the cap
    /// prefers shorter terms, e.g. an intra-word apostrophe, quote or
    /// combining mark the tokenizer keeps. Under a cap, terms that differ only
    /// in them are one slot. See [`ZeroWidthChars`].
    pub fn set_zero_width_chars(&mut self, zero_width: ZeroWidthChars) {
        self.segment_terms.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        self.zero_width = zero_width;
    }

    fn uses_shortest_first_walk(&self) -> bool {
        self.expansion_rank.is_none() && self.json_path_bytes.is_none()
    }

    /// Every match as slots when there are fewer slots than `cap`, by a plain
    /// depth-first stream of each dictionary (no level frontier held); None
    /// as soon as the cap is reached (the shortest-first walk then decides
    /// which slots are kept). With fewer than `cap` slots every match is kept
    /// whatever the order, so the result is the shortest-first walk's set
    /// (and a pinned term then never pushes one out). A pattern whose
    /// matches are few but whose live prefixes cover most of the dictionary
    /// (e.g. a regex asking for 15 letters or more) is read here without the
    /// frontier of every level (issue #55 item 6).
    fn all_under_cap(
        &self,
        indexes: &[&InvertedIndexReader],
        dicts: &[&TermDictionary],
        cap: usize,
        scopes: Option<&Scopes>,
    ) -> io::Result<Option<Vec<StrippedGroup>>> {
        let mut forms: rustc_hash::FxHashSet<Vec<u8>> = rustc_hash::FxHashSet::default();
        let mut all = Vec::new();
        for (at, dict) in dicts.iter().enumerate() {
            let mut stream = self.automaton_stream_with_keys(dict)?;
            while stream.advance() {
                let info = stream.value();
                if !in_scope(scopes, indexes, at as u32, info)? {
                    continue;
                }
                let key = stream.key();
                let stripped = self.zero_width.strip(key);
                if !forms.contains(stripped.as_ref()) {
                    if forms.len() + 1 >= cap {
                        return Ok(None);
                    }
                    forms.insert(stripped.into_owned());
                }
                all.push((key.to_vec(), info.clone(), at as u32));
            }
        }
        Ok(Some(group_by_stripped(all, self.zero_width)))
    }

    /// Level-by-level walk of the dictionaries in lockstep (shortest level of
    /// any dictionary first); stops at `cap` slots. A slot is one
    /// zero-width-stripped form; its document count is summed over its terms
    /// and dictionaries. Ties on the last level go to the higher document
    /// count, then byte order. Also returns whether the cap left out a
    /// matching term.
    fn cap_shortest_first(
        &self,
        indexes: &[&InvertedIndexReader],
        cap: usize,
        check_more: bool,
        scopes: Option<&Scopes>,
    ) -> io::Result<(Vec<StrippedGroup>, bool)> {
        let dicts: Vec<&TermDictionary> = indexes.iter().map(|i| i.terms()).collect();
        let automaton: &A = &self.automaton;
        if let Some(all) = self.all_under_cap(indexes, &dicts, cap, scopes)? {
            return Ok((all, false));
        }
        let mut walks: Vec<_> = dicts
            .iter()
            .map(|dict| dict.search_shortest_first(automaton, self.zero_width))
            .collect();
        let mut pending = Vec::with_capacity(walks.len());
        for walk in walks.iter_mut() {
            pending.push(walk.next_level()?);
        }
        // A walk whose level was taken reads its next level only when the
        // loop needs it (issue #55 item 33): the level after the one that
        // fills the cap is never read (only searched for one more match
        // when the truncation flag is asked for).
        let mut stale = vec![false; walks.len()];
        macro_rules! refill {
            () => {
                for ((slot, walk), stale) in pending.iter_mut().zip(walks.iter_mut()).zip(stale.iter_mut()) {
                    if *stale {
                        *slot = walk.next_level()?;
                        *stale = false;
                    }
                }
            };
        }
        let mut kept: Vec<StrippedGroup> = Vec::new();
        let mut truncated = false;
        while kept.len() < cap {
            refill!();
            let Some(length) = pending.iter().flatten().map(|(len, _)| *len).min() else {
                break;
            };
            let mut level = Vec::new();
            for (at, (slot, stale)) in pending.iter_mut().zip(stale.iter_mut()).enumerate() {
                if slot.as_ref().is_some_and(|(len, _)| *len == length) {
                    let (_, terms) = slot.take().expect("checked above");
                    for (key, info) in terms {
                        if in_scope(scopes, indexes, at as u32, &info)? {
                            level.push((key, info, at as u32));
                        }
                    }
                    *stale = true;
                }
            }
            let mut groups = group_by_stripped(level, self.zero_width);
            let room = cap - kept.len();
            if groups.len() > room {
                truncated = true;
                // the cut is decided by doc counts: a group of several terms counts each doc once
                settle_cut(indexes, &mut groups, room, self.pinned_terms.len())?;
                groups.sort_unstable_by(|a, b| {
                    b.doc_freq
                        .cmp(&a.doc_freq)
                        .then_with(|| a.stripped.cmp(&b.stripped))
                });
                groups.truncate(room);
            }
            kept.extend(groups);
        }
        if !truncated && kept.len() >= cap && check_more {
            if scopes.is_some() {
                // one more matching term inside the scope (the levels left, in turn)
                'more: loop {
                    refill!();
                    let Some(length) = pending.iter().flatten().map(|(len, _)| *len).min() else {
                        break;
                    };
                    for (at, (slot, stale)) in pending.iter_mut().zip(stale.iter_mut()).enumerate() {
                        if slot.as_ref().is_some_and(|(len, _)| *len == length) {
                            let (_, terms) = slot.take().expect("checked above");
                            for (_, info) in terms {
                                if in_scope(scopes, indexes, at as u32, &info)? {
                                    truncated = true;
                                    break 'more;
                                }
                            }
                            *stale = true;
                        }
                    }
                }
            } else {
                // a level still held, or a walk with one more match (a
                // depth-first search from its frontier, its next level unread)
                truncated = pending.iter().any(Option::is_some);
                for walk in walks.iter_mut() {
                    truncated = truncated || walk.has_more()?;
                }
            }
        }
        Ok((kept, truncated))
    }

    /// Full walk of the dictionaries, then sort the slots (one per
    /// zero-width-stripped form) by (rank, shortest, most frequent, bytes)
    /// and keep `cap`. A slot's rank is its best member's, its document count
    /// the sum over its terms and dictionaries. Also returns whether the cap
    /// left out a matching term.
    fn cap_full_walk(
        &self,
        indexes: &[&InvertedIndexReader],
        cap: usize,
        scopes: Option<&Scopes>,
    ) -> io::Result<(Vec<StrippedGroup>, bool)> {
        let mut by_form: FormSlots = FormSlots::default();
        for (at, inverted) in indexes.iter().enumerate() {
            let scope = scopes.and_then(|s| s.get(at)).and_then(Option::as_deref);
            for part in self.full_walk_parts(inverted, at as u32, scope)? {
                for (form, (rank, chars, group)) in part {
                    match by_form.entry(form) {
                        Entry::Vacant(slot) => {
                            slot.insert((rank, chars, group));
                        }
                        Entry::Occupied(mut slot) => {
                            let slot = slot.get_mut();
                            slot.0 = slot.0.min(rank);
                            slot.2.merge(group);
                        }
                    }
                }
            }
        }
        let mut slots: Vec<(u32, usize, StrippedGroup)> = by_form.into_values().collect();
        // A slot's rank (its best term's) only orders a cut: read only when
        // the slots overflow the cap (issue #55 item 28). Within the cap
        // every slot is kept, whatever the order.
        if slots.len() > cap {
            if let Some(rank) = &self.expansion_rank {
                for slot in &mut slots {
                    slot.0 = slot.2.terms.iter().map(|t| rank(t)).min().unwrap_or(0);
                }
            }
        }
        if slots.len() > cap && cap > 0 {
            // The slots ranked (rank, length) like the last kept one are cut by their doc
            // counts: there a slot of several terms counts each doc once.
            slots.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
            let cut = (slots[cap - 1].0, slots[cap - 1].1);
            let first = slots.partition_point(|s| (s.0, s.1) < cut);
            let end = slots.partition_point(|s| (s.0, s.1) <= cut);
            let mut tied: Vec<StrippedGroup> = slots[first..end]
                .iter_mut()
                .map(|s| std::mem::replace(&mut s.2, StrippedGroup::new(Vec::new())))
                .collect();
            settle_cut(indexes, &mut tied, cap - first, self.pinned_terms.len())?;
            for (slot, group) in slots[first..end].iter_mut().zip(tied) {
                slot.2 = group;
            }
        }
        slots.sort_unstable_by(|a, b| {
            (a.0, a.1, std::cmp::Reverse(a.2.doc_freq), &a.2.stripped).cmp(&(
                b.0,
                b.1,
                std::cmp::Reverse(b.2.doc_freq),
                &b.2.stripped,
            ))
        });
        let truncated = slots.len() > cap;
        slots.truncate(cap);
        Ok((slots.into_iter().map(|s| s.2).collect(), truncated))
    }

    /// The kept terms of a capped expansion over `dicts` (several = one cap
    /// for all of them), pinned terms included, and whether the cap left out
    /// a matching term.
    fn capped_terms(
        &self,
        indexes: &[&InvertedIndexReader],
        cap: usize,
        scopes: Option<&Scopes>,
    ) -> io::Result<(Vec<KeptTerm>, bool)> {
        let dicts: Vec<&TermDictionary> = indexes.iter().map(|i| i.terms()).collect();
        let dicts = dicts.as_slice();
        let (mut slots, mut truncated) = if self.uses_shortest_first_walk() {
            let check_more = self.matched_terms_sink.is_some() || dicts.len() > 1;
            self.cap_shortest_first(indexes, cap, check_more, scopes)?
        } else {
            // A rank decides which terms a full cap leaves out: one full walk
            // (a shortest-first walk first, to spare the full one when the cap
            // does not overflow, walks every term too when it does not, and
            // twice the terms when it does)
            self.cap_full_walk(indexes, cap, scopes)?
        };
        // Pinned terms always keep a slot (taken from the worst kept slot).
        for pin in &self.pinned_terms {
            let form = self.zero_width.strip(pin);
            if slots.iter().any(|s| s.stripped.as_slice() == &*form) || !self.accepts(pin) {
                continue;
            }
            let mut present = false;
            for (at, dict) in dicts.iter().enumerate() {
                if present {
                    break;
                }
                if let Some(info) = dict.get(pin)? {
                    present = in_scope(scopes, indexes, at as u32, &info)?;
                }
            }
            if !present {
                continue;
            }
            if cap == 0 {
                break;
            }
            if slots.len() >= cap {
                slots.truncate(cap - 1);
                truncated = true;
            }
            let mut group = StrippedGroup::new(form.into_owned());
            let at = group.add(pin, 0);
            // not read by the walk: the scorers look it up
            group.infos[at] = None;
            slots.insert(0, group);
        }
        Ok((
            slots
                .into_iter()
                .flat_map(|s| s.terms.into_iter().zip(s.infos))
                .collect(),
            truncated,
        ))
    }

    /// Whether the automaton matches `term`.
    fn accepts(&self, term: &[u8]) -> bool {
        let automaton: &A = &self.automaton;
        let mut state = automaton.start();
        for &byte in term {
            if !automaton.can_match(&state) {
                return false;
            }
            state = automaton.accept(&state, byte);
        }
        automaton.is_match(&state)
    }

    /// The capped expansion over every segment set by
    /// [`set_cap_across_segments`](Self::set_cap_across_segments), computed
    /// once.
    fn global_terms(&self, segments: &[SegmentReader], cap: usize) -> io::Result<&GlobalTerms> {
        // Computed outside the lock, then stored: the walk may run rayon work
        // (`full_walk_parts`), and a thread blocked in a `OnceLock`
        // initializer may run a stolen job that asks the same lock (a
        // deadlock). Threads that find it empty at once each compute the
        // same terms; the first stored is kept. A caller that fans scorers
        // out builds one first so the walk runs once.
        if self.global_terms.get().is_none() {
            let computed = (|| -> Result<GlobalTerms, String> {
                let mut indexes = Vec::with_capacity(segments.len());
                for reader in segments {
                    indexes.push(
                        reader
                            .inverted_index(self.field)
                            .map_err(|err| err.to_string())?,
                    );
                }
                let refs: Vec<&InvertedIndexReader> = indexes.iter().map(|i| &**i).collect();
                let scopes = self.scopes_of(segments).map_err(|err| err.to_string())?;
                let (terms, truncated) = self
                    .capped_terms(&refs, cap, scopes.as_ref())
                    .map_err(|err| err.to_string())?;
                Ok(GlobalTerms { terms, truncated })
            })();
            let _ = self.global_terms.set(computed);
        }
        self.global_terms
            .get()
            .expect("stored above")
            .as_ref()
            .map_err(|err| io::Error::other(err.clone()))
    }

    /// Every term the automaton matches in `reader`'s dictionary
    /// (`inverted`), capped and reported to the sink as configured: walked
    /// by the segment's first scorer, the same infos for its other scorers.
    fn matched_terms(
        &self,
        reader: &SegmentReader,
        inverted: &InvertedIndexReader,
    ) -> io::Result<Vec<TermInfo>> {
        let id = reader.segment_id();
        let known = |terms: &[(SegmentId, Arc<SegmentTerms>)]| {
            terms.iter().find(|(s, _)| *s == id).map(|(_, t)| t.clone())
        };
        let lock = || self.segment_terms.lock().unwrap_or_else(|e| e.into_inner());
        let known_now = known(&lock());
        let walked = match known_now {
            Some(walked) => {
                // the sink may have been drained since: report the keys
                // again, inserting only the missing ones (no copy of the rest)
                if let (Some(sink), Some(keys)) = (&self.matched_terms_sink, &walked.keys) {
                    let mut set = sink.lock();
                    for key in keys {
                        if !set.contains(key) {
                            set.insert(key.clone());
                        }
                    }
                }
                walked
            }
            None => {
                // Walked outside the lock (the walk may run rayon work, and a
                // thread blocked on the lock could run a stolen job that asks
                // it: see `global_terms`); scorers built at the same moment
                // may each walk, with the same result, the first stored is
                // kept.
                let walked = Arc::new(self.walk_matched_terms(reader, inverted)?);
                if let (Some(sink), Some(keys)) = (&self.matched_terms_sink, &walked.keys) {
                    // one sorted batch, not one tree insert each
                    let mut batch: BTreeSet<Vec<u8>> = keys.iter().cloned().collect();
                    sink.lock().append(&mut batch);
                }
                let mut terms = lock();
                if known(&terms).is_none() {
                    terms.push((id, walked.clone()));
                }
                walked
            }
        };
        if walked.truncated {
            if let Some(sink) = &self.matched_terms_sink {
                sink.mark_truncated();
            }
        }
        Ok(walked.infos.clone())
    }

    /// [`matched_terms`](Self::matched_terms)'s walk of one segment.
    fn walk_matched_terms(
        &self,
        reader: &SegmentReader,
        inverted: &InvertedIndexReader,
    ) -> io::Result<SegmentTerms> {
        let term_dict = inverted.terms();
        let wants_keys = self.matched_terms_sink.is_some();
        if let Some(cap) = self.max_expansions {
            let local;
            // this dictionary's place among the walked ones (None: not walked)
            let (kept, truncated, at): (&[KeptTerm], bool, Option<u32>) = match &self.cap_segments {
                Some(segments) => {
                    let global = self.global_terms(segments, cap)?;
                    let at = segments
                        .iter()
                        .position(|s| s.segment_id() == reader.segment_id())
                        .map(|at| at as u32);
                    (&global.terms, global.truncated, at)
                }
                None => {
                    let scopes = self
                        .scopes_of(std::slice::from_ref(reader))
                        .map_err(io::Error::other)?;
                    local = self.capped_terms(&[inverted], cap, scopes.as_ref())?;
                    (&local.0, local.1, Some(0))
                }
            };
            let mut infos = Vec::with_capacity(kept.len());
            let mut keys: Option<Vec<Vec<u8>>> = wants_keys.then(|| Vec::with_capacity(kept.len()));
            for (key, walked) in kept {
                // the walk's own info when it read this dictionary, else a lookup
                let info = match (walked, at) {
                    (Some(walked), Some(at)) => walked
                        .iter()
                        .find(|(index, _)| *index == at)
                        .map(|(_, info)| info.clone()),
                    _ => term_dict.get(key)?,
                };
                if let Some(info) = info {
                    infos.push(info);
                    if let Some(keys) = keys.as_mut() {
                        keys.push(key.clone());
                    }
                }
            }
            if let Some(keys) = keys.as_mut() {
                keys.sort_unstable();
                keys.dedup();
            }
            return Ok(SegmentTerms { infos, keys, truncated });
        }
        // No cap: the plain stream (keys only when a sink wants them, in
        // dictionary order, i.e. sorted).
        if wants_keys {
            let mut term_stream = self.automaton_stream_with_keys(term_dict)?;
            let mut infos = Vec::new();
            let mut keys = Vec::new();
            while term_stream.advance() {
                keys.push(term_stream.key().to_vec());
                infos.push(term_stream.value().clone());
            }
            return Ok(SegmentTerms { infos, keys: Some(keys), truncated: false });
        }
        let mut term_stream = self.automaton_stream(term_dict)?;
        let mut infos = Vec::new();
        while term_stream.advance() {
            infos.push(term_stream.value().clone());
        }
        Ok(SegmentTerms { infos, keys: None, truncated: false })
    }

    fn automaton_stream<'a>(
        &'a self,
        term_dict: &'a TermDictionary,
    ) -> io::Result<TermStreamer<'a, &'a A, WithoutKeys>> {
        let automaton: &A = &self.automaton;
        // Matching terms are only used for their `TermInfo`.
        let mut term_stream_builder = term_dict.search(automaton).without_keys();

        if let Some(json_path_bytes) = &self.json_path_bytes {
            term_stream_builder = term_stream_builder.ge(json_path_bytes);
            if let Some(end) = prefix_end(json_path_bytes) {
                term_stream_builder = term_stream_builder.lt(&end);
            }
        }

        term_stream_builder.into_stream()
    }

    /// Each segment's scope (see [`set_term_scope`](Self::set_term_scope)),
    /// None when no scope is set.
    fn scopes_of(&self, segments: &[SegmentReader]) -> crate::Result<Option<Scopes>> {
        let Some(scope) = &self.term_scope else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(segments.len());
        for segment in segments {
            out.push((scope.0)(segment)?);
        }
        Ok(Some(out))
    }

    /// The slots of one full walk of `term_dict`: one walk per key range
    /// (ranges of equal term counts, split at term ordinals) on the current
    /// rayon pool when the dictionary is large, else one walk. The matches
    /// are not spread like the terms (a word's neighbours cluster in a few
    /// ranges), so there are [`WALK_PARTS_PER_THREAD`] ranges per thread:
    /// the threads that finish early take the ranges left.
    fn full_walk_parts(
        &self,
        inverted: &InvertedIndexReader,
        at: u32,
        scope: Option<&[(DocId, DocId)]>,
    ) -> io::Result<Vec<FormSlots>> {
        let term_dict = inverted.terms();
        let threads = rayon::current_num_threads();
        let parts = threads * WALK_PARTS_PER_THREAD;
        let terms = term_dict.num_terms();
        if threads < 2 || terms < PARALLEL_WALK_MIN_TERMS || self.json_path_bytes.is_some() {
            return Ok(vec![self.full_walk_range(inverted, at, None, None, scope)?]);
        }
        let mut bounds: Vec<Vec<u8>> = Vec::with_capacity(parts - 1);
        for part in 1..parts {
            let mut key = Vec::new();
            if term_dict.ord_to_term(
                (terms * part / parts) as crate::termdict::TermOrdinal,
                &mut key,
            )? {
                bounds.push(key);
            }
        }
        bounds.dedup();
        let mut ranges: Vec<(Option<&[u8]>, Option<&[u8]>)> = Vec::with_capacity(bounds.len() + 1);
        let mut lower = None;
        for bound in &bounds {
            ranges.push((lower, Some(bound.as_slice())));
            lower = Some(bound.as_slice());
        }
        ranges.push((lower, None));
        use rayon::prelude::*;
        // one range per job (`with_max_len(1)`): a thread done early steals
        // single ranges, not halves of a long sequential run of ranges
        ranges
            .into_par_iter()
            .with_max_len(1)
            .map(|(ge, lt)| self.full_walk_range(inverted, at, ge, lt, scope))
            .collect()
    }

    /// The matching terms of `term_dict` (dictionary `at`) in `ge..lt`
    /// grouped by form: (best rank, length, group).
    fn full_walk_range(
        &self,
        inverted: &InvertedIndexReader,
        at: u32,
        ge: Option<&[u8]>,
        lt: Option<&[u8]>,
        scope: Option<&[(DocId, DocId)]>,
    ) -> io::Result<FormSlots> {
        let term_dict = inverted.terms();
        let mut by_form: FormSlots = FormSlots::default();
        // each term's form, stripped into one reused buffer
        let mut form = Vec::new();
        let mut stream = match (ge, lt) {
            (None, None) => self.automaton_stream_with_keys(term_dict)?,
            _ => {
                let automaton: &A = &self.automaton;
                let mut builder = term_dict.search(automaton);
                if let Some(ge) = ge {
                    builder = builder.ge(ge);
                }
                if let Some(lt) = lt {
                    builder = builder.lt(lt);
                }
                builder.into_stream()?
            }
        };
        while stream.advance() {
            if let Some(ranges) = scope {
                if !term_in_doc_ranges(inverted, stream.value(), ranges)? {
                    continue;
                }
            }
            let key = stream.key();
            // the rank is read only when the cap overflows (`cap_full_walk`)
            let rank = 0;
            self.zero_width.strip_into(key, &mut form);
            // a form seen before is found by its bytes (no copy per term)
            if let Some(slot) = by_form.get_mut(form.as_slice()) {
                slot.0 = slot.0.min(rank);
                slot.2.add_new_read(key, at, stream.value());
                continue;
            }
            let chars = self.zero_width.term_len(key);
            let mut group = StrippedGroup::new(form.clone());
            group.add_new_read(key, at, stream.value());
            by_form.insert(form.clone(), (rank, chars, group));
        }
        Ok(by_form)
    }

    /// Like [`automaton_stream`](Self::automaton_stream), but keeps the term
    /// bytes so they can be reported through a [`MatchedTermsSink`].
    fn automaton_stream_with_keys<'a>(
        &'a self,
        term_dict: &'a TermDictionary,
    ) -> io::Result<TermStreamer<'a, &'a A>> {
        let automaton: &A = &self.automaton;
        let mut term_stream_builder = term_dict.search(automaton);

        if let Some(json_path_bytes) = &self.json_path_bytes {
            term_stream_builder = term_stream_builder.ge(json_path_bytes);
            if let Some(end) = prefix_end(json_path_bytes) {
                term_stream_builder = term_stream_builder.lt(&end);
            }
        }

        term_stream_builder.into_stream()
    }

    /// Returns the term infos that match the automaton
    ///
    /// Honors the expansion cap; if a [`MatchedTermsSink`] is attached, the
    /// (kept) matched terms are also copied into it.
    pub fn get_match_term_infos(&self, reader: &SegmentReader) -> crate::Result<Vec<TermInfo>> {
        let inverted_index = reader.inverted_index(self.field)?;
        Ok(self.matched_terms(reader, &inverted_index)?)
    }

    /// The field this weight searches.
    pub fn field(&self) -> Field {
        self.field
    }
}

impl<A> Weight for AutomatonWeight<A>
where
    A: Automaton + Send + Sync + 'static,
    A::State: Clone,
{
    fn collect_matched_terms(&self, reader: &SegmentReader) -> crate::Result<()> {
        let inverted_index = reader.inverted_index(self.field)?;
        self.matched_terms(reader, &inverted_index)?;
        Ok(())
    }

    fn scorer(&self, reader: &SegmentReader, boost: Score) -> crate::Result<Box<dyn Scorer>> {
        let inverted_index = reader.inverted_index(self.field)?;
        let infos = self.matched_terms(reader, &inverted_index)?;
        let docs = WindowedTermUnion::open(&inverted_index, &infos, reader.max_doc())?;
        Ok(Box::new(ConstScorer::new(docs, boost)))
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> crate::Result<Explanation> {
        let mut scorer = self.scorer(reader, 1.0)?;
        if scorer.seek(doc) == doc {
            Ok(Explanation::new("AutomatonScorer", 1.0))
        } else {
            Err(TantivyError::InvalidArgument(
                "Document does not exist".to_string(),
            ))
        }
    }
}

/// A full walk's slots by zero-width-stripped form: (best rank, length, group).
/// (Keyed by a fast hash: the slots are sorted by their own keys afterwards,
/// so no result depends on the map's order.)
type FormSlots = rustc_hash::FxHashMap<Vec<u8>, (u32, usize, StrippedGroup)>;

/// A dictionary of fewer terms is walked in one piece (the split's own reads
/// and threads would cost more than the walk saves).
/// (The crate's tests split every dictionary, so the cap tests run on the split walk.)
const PARALLEL_WALK_MIN_TERMS: usize = if cfg!(test) { 2 } else { 200_000 };

/// Key ranges per pool thread in a split full walk (see
/// `AutomatonWeight::full_walk_parts`): with one range per thread, the
/// fuzzy2-common walk's ranges held 1,988 / 2,366 / 3,209 / 10,255 of its
/// 17,818 matches, and the last range alone set the walk's time.
const WALK_PARTS_PER_THREAD: usize = 4;

/// The terms of one shortest-first level that share a zero-width-stripped
/// form: one expansion slot under a cap.
struct StrippedGroup {
    stripped: Vec<u8>,
    /// The summed document counts of the terms (an upper bound of the
    /// group's docs) until [`settle_cut`] makes it exact where the cut needs it.
    doc_freq: u64,
    terms: Vec<Vec<u8>>,
    /// Each term's document count (summed over the segments), in `terms`'
    /// order: the largest is a lower bound of the group's docs.
    term_doc_freqs: Vec<u64>,
    /// Each term's infos as the walk read them, per dictionary (`terms`'
    /// order; None: a term the walk did not read, a pin).
    infos: Vec<Option<Vec<(u32, TermInfo)>>>,
    /// `doc_freq` counts each doc once (read by [`settle_cut`]).
    exact: bool,
}

impl StrippedGroup {
    fn new(stripped: Vec<u8>) -> Self {
        StrippedGroup {
            stripped,
            doc_freq: 0,
            terms: Vec::new(),
            term_doc_freqs: Vec::new(),
            infos: Vec::new(),
            exact: false,
        }
    }

    /// Adds `term`, which the group does not hold yet, as dictionary `at`
    /// holds it (`info`, read by the walk): one walk of one dictionary
    /// visits each term once.
    fn add_new_read(&mut self, term: &[u8], at: u32, info: &TermInfo) {
        self.doc_freq += u64::from(info.doc_freq);
        self.terms.push(term.to_vec());
        self.term_doc_freqs.push(u64::from(info.doc_freq));
        self.infos.push(Some(vec![(at, info.clone())]));
    }

    /// Adds `term` as dictionary `at` holds it (`info`, read by the walk).
    fn add_read(&mut self, term: &[u8], at: u32, info: &TermInfo) {
        let found = self.add(term, u64::from(info.doc_freq));
        if let Some(infos) = &mut self.infos[found] {
            infos.push((at, info.clone()));
        }
    }

    /// Adds every term of `other` (the same form, other dictionaries or
    /// key ranges).
    fn merge(&mut self, other: StrippedGroup) {
        for ((term, doc_freq), infos) in other
            .terms
            .iter()
            .zip(other.term_doc_freqs)
            .zip(other.infos)
        {
            let found = self.add(term, doc_freq);
            match (&mut self.infos[found], infos) {
                (Some(mine), Some(theirs)) => mine.extend(theirs),
                (mine, _) => *mine = None,
            }
        }
    }

    /// Adds `doc_freq` documents of `term` (a term seen again, from another
    /// segment, adds to its own count); returns the term's place. A term
    /// added this way alone has no walked infos (a pin).
    fn add(&mut self, term: &[u8], doc_freq: u64) -> usize {
        self.doc_freq += doc_freq;
        match self.terms.iter().position(|t| t.as_slice() == term) {
            Some(at) => {
                self.term_doc_freqs[at] += doc_freq;
                at
            }
            None => {
                self.terms.push(term.to_vec());
                self.term_doc_freqs.push(doc_freq);
                self.infos.push(Some(Vec::new()));
                self.terms.len() - 1
            }
        }
    }

    /// The fewest docs the group can hold: its largest term's (its count
    /// once exact).
    fn min_docs(&self) -> u64 {
        if self.exact {
            return self.doc_freq;
        }
        self.term_doc_freqs.iter().copied().max().unwrap_or(0)
    }
}

/// Makes the doc counts of `groups` exact (each doc counted once,
/// [`union_doc_freq`]) where the cut of the `room` best groups (most docs,
/// then bytes) depends on them, and leaves the others at their summed count.
/// A group of one term is exact already. A group whose most docs are fewer
/// than the `room`-th largest fewest-docs is out whatever its exact count; one
/// whose fewest docs are more than the `room + 1`-th largest most-docs is in.
/// Any count between the exact one and the sum sorts such a group on the same
/// side of the cut, so only the groups in between are read. `pins`: the cut
/// is also settled for each room down to `room - pins` (each pinned term
/// missing from the kept groups takes the worst kept group's slot).
fn settle_cut(
    indexes: &[&InvertedIndexReader],
    groups: &mut [StrippedGroup],
    room: usize,
    pins: usize,
) -> io::Result<()> {
    for room in room.saturating_sub(pins).max(1)..=room {
        if groups.len() <= room {
            continue;
        }
        let mut lows: Vec<u64> = groups.iter().map(StrippedGroup::min_docs).collect();
        let mut highs: Vec<u64> = groups.iter().map(|g| g.doc_freq).collect();
        let (_, &mut out_below, _) = lows.select_nth_unstable_by(room - 1, |a, b| b.cmp(a));
        let (_, &mut in_above, _) = highs.select_nth_unstable_by(room, |a, b| b.cmp(a));
        for group in groups.iter_mut().filter(|g| g.terms.len() > 1 && !g.exact) {
            if group.doc_freq >= out_below && group.min_docs() <= in_above {
                group.doc_freq = union_doc_freq(indexes, &group.terms, &group.infos)?;
                group.exact = true;
            }
        }
    }
    Ok(())
}

/// The docs holding any of `terms` (one zero-width-stripped form), each
/// counted once, summed over `indexes` (segments hold disjoint docs).
/// `infos`: each term's infos as the walk read them (aligned with `terms`;
/// None: looked up).
fn union_doc_freq(
    indexes: &[&InvertedIndexReader],
    terms: &[Vec<u8>],
    infos: &[Option<Vec<(u32, TermInfo)>>],
) -> io::Result<u64> {
    let mut total = 0u64;
    let (mut docs, mut term_docs, mut merged) = (Vec::new(), Vec::new(), Vec::new());
    for (at, inverted) in indexes.iter().enumerate() {
        docs.clear();
        for (term, walked) in terms.iter().zip(infos) {
            let info = match walked {
                Some(walked) => walked
                    .iter()
                    .find(|(index, _)| *index as usize == at)
                    .map(|(_, info)| info.clone()),
                None => inverted.terms().get(term)?,
            };
            let Some(info) = info else {
                continue;
            };
            let mut postings =
                inverted.read_block_postings_from_terminfo(&info, IndexRecordOption::Basic)?;
            term_docs.clear();
            loop {
                let block = postings.docs();
                if block.is_empty() {
                    break;
                }
                term_docs.extend_from_slice(block);
                postings.advance();
            }
            // each term's docs come sorted: merged in, no sort
            merge_sorted_dedup(&docs, &term_docs, &mut merged);
            std::mem::swap(&mut docs, &mut merged);
        }
        total += docs.len() as u64;
    }
    Ok(total)
}

/// `a` and `b` (each sorted, no repeats) into `out`, sorted, each doc once.
fn merge_sorted_dedup(a: &[crate::DocId], b: &[crate::DocId], out: &mut Vec<crate::DocId>) {
    out.clear();
    out.reserve(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
}

/// Groups a level's terms by their zero-width-stripped form, keeping the
/// level's byte order of first appearance.
fn group_by_stripped(
    level: Vec<(Vec<u8>, TermInfo, u32)>,
    zero_width: crate::termdict::ZeroWidthChars,
) -> Vec<StrippedGroup> {
    let mut index: rustc_hash::FxHashMap<Vec<u8>, usize> = rustc_hash::FxHashMap::default();
    let mut groups: Vec<StrippedGroup> = Vec::new();
    for (key, info, dict) in level {
        let stripped = zero_width.strip(&key).into_owned();
        let at = *index.entry(stripped.clone()).or_insert_with(|| {
            groups.push(StrippedGroup::new(stripped));
            groups.len() - 1
        });
        // The same term from several segments is one term.
        groups[at].add_read(&key, dict, &info);
    }
    groups
}

#[cfg(test)]
mod tests {
    use tantivy_fst::Automaton;

    use super::AutomatonWeight;
    use crate::docset::TERMINATED;
    use crate::query::Weight;
    use crate::schema::{Schema, STRING};
    use crate::{Index, IndexWriter};

    fn create_index() -> crate::Result<Index> {
        let mut schema = Schema::builder();
        let title = schema.add_text_field("title", STRING);
        let index = Index::create_in_ram(schema.build());
        let mut index_writer: IndexWriter = index.writer_for_tests()?;
        index_writer.add_document(doc!(title=>"abc"))?;
        index_writer.add_document(doc!(title=>"bcd"))?;
        index_writer.add_document(doc!(title=>"abcd"))?;
        index_writer.commit()?;
        Ok(index)
    }

    #[derive(Clone, Copy)]
    enum State {
        Start,
        NotMatching,
        AfterA,
    }

    struct PrefixedByA;

    impl Automaton for PrefixedByA {
        type State = State;

        fn start(&self) -> Self::State {
            State::Start
        }

        fn is_match(&self, state: &Self::State) -> bool {
            matches!(*state, State::AfterA)
        }

        fn accept(&self, state: &Self::State, byte: u8) -> Self::State {
            match *state {
                State::Start => {
                    if byte == b'a' {
                        State::AfterA
                    } else {
                        State::NotMatching
                    }
                }
                State::AfterA => State::AfterA,
                State::NotMatching => State::NotMatching,
            }
        }
    }

    #[test]
    fn test_automaton_weight() -> crate::Result<()> {
        let index = create_index()?;
        let field = index.schema().get_field("title").unwrap();
        let automaton_weight = AutomatonWeight::new(field, PrefixedByA);
        let reader = index.reader()?;
        let searcher = reader.searcher();
        let mut scorer = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        assert_eq!(scorer.doc(), 0u32);
        assert_eq!(scorer.score(), 1.0);
        assert_eq!(scorer.advance(), 2u32);
        assert_eq!(scorer.doc(), 2u32);
        assert_eq!(scorer.score(), 1.0);
        assert_eq!(scorer.advance(), TERMINATED);
        Ok(())
    }

    #[test]
    fn test_automaton_weight_matched_terms_sink() -> crate::Result<()> {
        let index = create_index()?;
        let field = index.schema().get_field("title").unwrap();
        let mut automaton_weight = AutomatonWeight::new(field, PrefixedByA);
        let sink = super::MatchedTermsSink::new();
        automaton_weight.set_matched_terms_sink(sink.clone());
        let reader = index.reader()?;
        let searcher = reader.searcher();
        let mut scorer = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        // Same matches as without the sink...
        assert_eq!(scorer.doc(), 0u32);
        assert_eq!(scorer.advance(), 2u32);
        assert_eq!(scorer.advance(), TERMINATED);
        // ...plus the matched words, and only the matched words.
        assert_eq!(
            sink.take_strings(),
            vec!["abc".to_string(), "abcd".to_string()]
        );
        assert!(sink.is_empty(), "take_strings drains the sink");
        Ok(())
    }

    #[test]
    fn test_automaton_weight_max_expansions_keeps_shortest() -> crate::Result<()> {
        // "abc" and "abcd" both match; cap 1 keeps the shorter "abc" only
        let index = create_index()?;
        let field = index.schema().get_field("title").unwrap();
        let mut automaton_weight = AutomatonWeight::new(field, PrefixedByA);
        let sink = super::MatchedTermsSink::new();
        automaton_weight.set_matched_terms_sink(sink.clone());
        automaton_weight.set_max_expansions(1);
        let reader = index.reader()?;
        let searcher = reader.searcher();
        let mut scorer = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        assert_eq!(scorer.doc(), 0u32); // "abc"
        assert_eq!(scorer.advance(), TERMINATED); // "abcd" (doc 2) dropped
        assert_eq!(sink.take_strings(), vec!["abc".to_string()]);
        Ok(())
    }

    #[test]
    fn test_automaton_weight_max_expansions_reports_truncation() -> crate::Result<()> {
        // "abc" and "abcd" match: cap 1 truncates, cap 2 (filled exactly) and
        // cap 3 do not
        let index = create_index()?;
        let field = index.schema().get_field("title").unwrap();
        let reader = index.reader()?;
        let searcher = reader.searcher();
        for (cap, truncated) in [(1, true), (2, false), (3, false)] {
            let mut automaton_weight = AutomatonWeight::new(field, PrefixedByA);
            let sink = super::MatchedTermsSink::new();
            automaton_weight.set_matched_terms_sink(sink.clone());
            automaton_weight.set_max_expansions(cap);
            automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
            assert_eq!(sink.is_truncated(), truncated, "cap {cap}");
        }
        Ok(())
    }

    #[test]
    fn test_automaton_weight_max_expansions_zero_width_chars() -> crate::Result<()> {
        // "abc" (3 chars) and "a\"bc" (4 chars, 3 with a zero-width quote) both
        // match; cap 1 keeps the shorter. With the quote zero-width they are
        // the same form ("abc"), so they share the one slot and both are kept
        let mut schema = Schema::builder();
        let title = schema.add_text_field("title", STRING);
        let index = Index::create_in_ram(schema.build());
        let mut index_writer: IndexWriter = index.writer_for_tests()?;
        index_writer.add_document(doc!(title=>"abc"))?;
        index_writer.add_document(doc!(title=>"a\"bc"))?;
        index_writer.commit()?;
        let reader = index.reader()?;
        let searcher = reader.searcher();

        let mut automaton_weight = AutomatonWeight::new(title, PrefixedByA);
        let sink = super::MatchedTermsSink::new();
        automaton_weight.set_matched_terms_sink(sink.clone());
        automaton_weight.set_max_expansions(1);
        let mut scorer = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        assert_eq!(scorer.doc(), 0u32);
        assert_eq!(scorer.advance(), TERMINATED);
        assert_eq!(sink.take_strings(), vec!["abc".to_string()]);

        automaton_weight.set_zero_width_chars(crate::termdict::ZeroWidthChars::new(b"\""));
        let mut scorer = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        assert_eq!(scorer.doc(), 0u32);
        assert_eq!(scorer.advance(), 1u32);
        assert_eq!(scorer.advance(), TERMINATED);
        assert_eq!(
            sink.take_strings(),
            vec!["a\"bc".to_string(), "abc".to_string()]
        );
        Ok(())
    }

    #[test]
    fn test_automaton_weight_zero_width_variants_share_one_slot() -> crate::Result<()> {
        // Level of 3-char forms: "abc" (+ its variant "a\"bc"), "abd", "abe".
        // With cap 2, the variants count as ONE slot: the cut keeps "abc"
        // (with "a\"bc") and the more frequent of "abd" / "abe", instead of
        // spending a second slot on the quoted duplicate. Their summed doc
        // count ranks the "abc" form first.
        let mut schema = Schema::builder();
        let title = schema.add_text_field("title", STRING);
        let index = Index::create_in_ram(schema.build());
        let mut index_writer: IndexWriter = index.writer_for_tests()?;
        for t in ["abc", "a\"bc", "abd", "abd", "abe"] {
            index_writer.add_document(doc!(title=>t))?;
        }
        index_writer.commit()?;
        let reader = index.reader()?;
        let searcher = reader.searcher();

        let mut automaton_weight = AutomatonWeight::new(title, PrefixedByA);
        let sink = super::MatchedTermsSink::new();
        automaton_weight.set_matched_terms_sink(sink.clone());
        automaton_weight.set_max_expansions(2);
        automaton_weight.set_zero_width_chars(crate::termdict::ZeroWidthChars::new(b"\""));
        let _ = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        let mut kept = sink.take_strings();
        kept.sort();
        assert_eq!(
            kept,
            vec!["a\"bc".to_string(), "abc".to_string(), "abd".to_string()]
        );

        // the full-walk path (a rank is set) groups the same way
        automaton_weight.set_expansion_rank(std::sync::Arc::new(|_key: &[u8]| 0));
        let _ = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        let mut kept = sink.take_strings();
        kept.sort();
        assert_eq!(
            kept,
            vec!["a\"bc".to_string(), "abc".to_string(), "abd".to_string()]
        );
        Ok(())
    }

    #[test]
    fn test_automaton_weight_zero_width_slot_counts_each_doc_once() -> crate::Result<()> {
        // "abc" and "a\"bc" are one slot held by ONE doc (both forms in it);
        // "abb" is one slot held by one doc. With cap 1 the slots tie on one
        // doc each and "abb" sorts first: summing the variants' doc counts
        // (2) would wrongly keep the "abc" slot.
        let mut schema = Schema::builder();
        let title = schema.add_text_field("title", STRING);
        let index = Index::create_in_ram(schema.build());
        let mut index_writer: IndexWriter = index.writer_for_tests()?;
        index_writer.add_document(doc!(title=>"abc", title=>"a\"bc"))?;
        index_writer.add_document(doc!(title=>"abb"))?;
        index_writer.commit()?;
        let reader = index.reader()?;
        let searcher = reader.searcher();

        let mut automaton_weight = AutomatonWeight::new(title, PrefixedByA);
        let sink = super::MatchedTermsSink::new();
        automaton_weight.set_matched_terms_sink(sink.clone());
        automaton_weight.set_max_expansions(1);
        automaton_weight.set_zero_width_chars(crate::termdict::ZeroWidthChars::new(b"\""));
        let _ = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        assert_eq!(sink.take_strings(), vec!["abb".to_string()]);

        // the full-walk path (a rank is set) counts the same way
        automaton_weight.set_expansion_rank(std::sync::Arc::new(|_key: &[u8]| 0));
        let _ = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        assert_eq!(sink.take_strings(), vec!["abb".to_string()]);
        Ok(())
    }

    /// The cut settled from the doc-count bounds keeps the same groups as
    /// the cut over every group's exact count, for every room.
    #[test]
    fn test_settle_cut_keeps_what_exact_counts_keep() -> crate::Result<()> {
        let mut schema = Schema::builder();
        let title = schema.add_text_field("title", STRING);
        let index = Index::create_in_ram(schema.build());
        let mut index_writer: IndexWriter = index.writer_for_tests()?;
        // 40 forms (skewed counts), each with up to 3 zero-width variants; docs hold several
        // variants of one form at times (the sum then counts a doc twice)
        let mut seed = 7u64;
        let mut next = move |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let variants = ["", "\"", "\"\""];
        for _ in 0..600 {
            let mut doc = crate::TantivyDocument::default();
            for _ in 0..1 + next(4) {
                // skewed: low forms common, high forms rare
                let form = next(40) * next(40) / 40;
                let v = variants[next(3) as usize];
                doc.add_text(title, format!("x{v}{form:02}"));
            }
            index_writer.add_document(doc)?;
        }
        index_writer.commit()?;
        let searcher = index.reader()?.searcher();
        let inverted = searcher.segment_reader(0u32).inverted_index(title)?;
        let zero_width = crate::termdict::ZeroWidthChars::new(b"\"");
        let groups = || -> crate::Result<Vec<super::StrippedGroup>> {
            let mut level = Vec::new();
            let mut stream = inverted.terms().stream()?;
            while stream.advance() {
                level.push((stream.key().to_vec(), stream.value().clone(), 0));
            }
            Ok(super::group_by_stripped(level, zero_width))
        };
        let kept = |mut g: Vec<super::StrippedGroup>, room: usize| {
            g.sort_unstable_by(|a, b| {
                b.doc_freq
                    .cmp(&a.doc_freq)
                    .then_with(|| a.stripped.cmp(&b.stripped))
            });
            let mut kept: Vec<Vec<u8>> = g.into_iter().take(room).map(|g| g.stripped).collect();
            kept.sort();
            kept
        };
        let mut exact = groups()?;
        for g in exact.iter_mut() {
            g.doc_freq = super::union_doc_freq(&[&inverted], &g.terms, &g.infos)?;
        }
        let exact_kept = |room: usize| {
            let mut g = groups().unwrap();
            for (g, e) in g.iter_mut().zip(&exact) {
                g.doc_freq = e.doc_freq;
            }
            kept(g, room)
        };
        let mut read_fewer = false;
        for room in 1..40 {
            for pins in [0, 2] {
                let mut settled = groups()?;
                super::settle_cut(&[&inverted], &mut settled, room, pins)?;
                read_fewer |= settled
                    .iter()
                    .zip(&exact)
                    .any(|(s, e)| s.doc_freq != e.doc_freq);
                // every cut a pin may move the kept groups to is settled
                for r in room.saturating_sub(pins).max(1)..=room {
                    let mut g = groups()?;
                    for (g, s) in g.iter_mut().zip(&settled) {
                        g.doc_freq = s.doc_freq;
                    }
                    assert_eq!(kept(g, r), exact_kept(r), "room {room} pins {pins} cut {r}");
                }
            }
        }
        assert!(read_fewer, "the bounds settled no group without reading it");
        Ok(())
    }

    #[test]
    fn test_automaton_weight_multibyte_zero_width_variants_share_one_slot() -> crate::Result<()> {
        // As above with a multi-byte zero-width character (a combining acute
        // accent): "ab\u{301}c" is as short as "abc" and shares its slot.
        static COMBINING: [(char, char); 1] = [('\u{300}', '\u{36F}')];
        let mut schema = Schema::builder();
        let title = schema.add_text_field("title", STRING);
        let index = Index::create_in_ram(schema.build());
        let mut index_writer: IndexWriter = index.writer_for_tests()?;
        for t in ["abc", "ab\u{301}c", "abd", "abd", "abe"] {
            index_writer.add_document(doc!(title=>t))?;
        }
        index_writer.commit()?;
        let reader = index.reader()?;
        let searcher = reader.searcher();

        let mut automaton_weight = AutomatonWeight::new(title, PrefixedByA);
        let sink = super::MatchedTermsSink::new();
        automaton_weight.set_matched_terms_sink(sink.clone());
        automaton_weight.set_max_expansions(2);
        let expected = vec![
            "abc".to_string(),
            "abd".to_string(),
            "ab\u{301}c".to_string(),
        ];
        automaton_weight
            .set_zero_width_chars(crate::termdict::ZeroWidthChars::NONE.with_ranges(&COMBINING));
        let _ = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        let mut kept = sink.take_strings();
        kept.sort();
        assert_eq!(kept, expected);

        // the full-walk path (a rank is set) groups the same way
        automaton_weight.set_expansion_rank(std::sync::Arc::new(|_key: &[u8]| 0));
        let _ = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        let mut kept = sink.take_strings();
        kept.sort();
        assert_eq!(kept, expected);
        Ok(())
    }

    #[test]
    fn test_automaton_weight_max_expansions_rank_first() -> crate::Result<()> {
        // a rank that prefers "abcd" overrides the shortest-first tie rule
        let index = create_index()?;
        let field = index.schema().get_field("title").unwrap();
        let mut automaton_weight = AutomatonWeight::new(field, PrefixedByA);
        let sink = super::MatchedTermsSink::new();
        automaton_weight.set_matched_terms_sink(sink.clone());
        automaton_weight.set_max_expansions(1);
        automaton_weight.set_expansion_rank(std::sync::Arc::new(|key: &[u8]| {
            if key == b"abcd" {
                0
            } else {
                1
            }
        }));
        let reader = index.reader()?;
        let searcher = reader.searcher();
        let mut scorer = automaton_weight.scorer(searcher.segment_reader(0u32), 1.0)?;
        assert_eq!(scorer.doc(), 2u32);
        assert_eq!(scorer.advance(), TERMINATED);
        assert_eq!(sink.take_strings(), vec!["abcd".to_string()]);
        Ok(())
    }

    #[test]
    fn test_automaton_weight_rank_without_overflow_keeps_every_match() -> crate::Result<()> {
        // a cap every match fits: the rank changes nothing, nothing is truncated
        let index = create_index()?;
        let field = index.schema().get_field("title").unwrap();
        let mut ranked = AutomatonWeight::new(field, PrefixedByA);
        let sink = super::MatchedTermsSink::new();
        ranked.set_matched_terms_sink(sink.clone());
        ranked.set_max_expansions(100);
        ranked.set_expansion_rank(std::sync::Arc::new(|key: &[u8]| key.len() as u32));
        let reader = index.reader()?;
        let searcher = reader.searcher();
        let _ = ranked.scorer(searcher.segment_reader(0u32), 1.0)?;
        let mut kept = sink.take_strings();
        kept.sort();
        let mut plain = AutomatonWeight::new(field, PrefixedByA);
        let all = super::MatchedTermsSink::new();
        plain.set_matched_terms_sink(all.clone());
        let _ = plain.scorer(searcher.segment_reader(0u32), 1.0)?;
        let mut expected = all.take_strings();
        expected.sort();
        assert_eq!(kept, expected);
        assert!(!sink.is_truncated());
        Ok(())
    }

    #[test]
    fn test_automaton_weight_boost() -> crate::Result<()> {
        let index = create_index()?;
        let field = index.schema().get_field("title").unwrap();
        let automaton_weight = AutomatonWeight::new(field, PrefixedByA);
        let reader = index.reader()?;
        let searcher = reader.searcher();
        let mut scorer = automaton_weight.scorer(searcher.segment_reader(0u32), 1.32)?;
        assert_eq!(scorer.doc(), 0u32);
        assert_eq!(scorer.score(), 1.32);
        Ok(())
    }

    /// Terms the capped walk keeps on `index`, with one cap over all its
    /// segments, and whether it reports truncation.
    fn kept_across_segments(index: &Index, cap: usize, pins: &[&str]) -> (Vec<String>, bool) {
        let field = index.schema().get_field("title").unwrap();
        let searcher = index.reader().unwrap().searcher();
        let mut weight = AutomatonWeight::new(field, PrefixedByA);
        let sink = super::MatchedTermsSink::new();
        weight.set_matched_terms_sink(sink.clone());
        weight.set_max_expansions(cap);
        weight.set_pinned_terms(pins.iter().map(|p| p.as_bytes().to_vec()).collect());
        weight.set_cap_across_segments(searcher.segment_readers());
        for reader in searcher.segment_readers() {
            weight.scorer(reader, 1.0).unwrap();
        }
        (sink.take_strings(), sink.is_truncated())
    }

    fn index_in_segments(segments: &[&[&str]]) -> crate::Result<Index> {
        let mut schema = Schema::builder();
        let title = schema.add_text_field("title", STRING);
        let index = Index::create_in_ram(schema.build());
        let mut index_writer: IndexWriter = index.writer_for_tests()?;
        index_writer.set_merge_policy(Box::new(crate::indexer::NoMergePolicy));
        for docs in segments {
            for doc in *docs {
                index_writer.add_document(doc!(title=>*doc))?;
            }
            index_writer.commit()?;
        }
        Ok(index)
    }

    #[test]
    fn test_automaton_weight_cap_across_segments_ignores_layout() -> crate::Result<()> {
        // "ab" and "ax" tie on length; "ax" is more frequent once the segments
        // are summed, though "ab" wins in the first segment alone.
        let docs: [&str; 7] = ["ab", "ab", "ax", "abc", "ax", "ax", "abcd"];
        let one = index_in_segments(&[&docs])?;
        let three = index_in_segments(&[&docs[..3], &docs[3..5], &docs[5..]])?;
        assert_eq!(three.searchable_segment_ids()?.len(), 3);
        for cap in [1, 2, 3, 4] {
            let expected = kept_across_segments(&one, cap, &[]);
            assert_eq!(
                kept_across_segments(&three, cap, &[]),
                expected,
                "cap {cap}"
            );
        }
        assert_eq!(
            kept_across_segments(&three, 1, &[]),
            (vec!["ax".to_string()], true)
        );
        assert_eq!(kept_across_segments(&three, 4, &[]).1, false);
        Ok(())
    }

    #[test]
    fn test_automaton_weight_pinned_term_keeps_a_slot() -> crate::Result<()> {
        let docs: [&str; 4] = ["ab", "ax", "abcd", "bcd"];
        let index = index_in_segments(&[&docs[..2], &docs[2..]])?;
        // Cap 2 keeps "ab" and "ax"; the pinned "abcd" takes the worst slot.
        let (kept, truncated) = kept_across_segments(&index, 2, &["abcd"]);
        assert_eq!(kept, vec!["ab".to_string(), "abcd".to_string()]);
        assert!(truncated);
        // A pin the automaton does not match, or the index lacks, is ignored.
        let (kept, _) = kept_across_segments(&index, 2, &["bcd", "azz"]);
        assert_eq!(kept, vec!["ab".to_string(), "ax".to_string()]);
        Ok(())
    }

    #[test]
    fn test_automaton_weight_cap_across_segments_term_once_per_segment() -> crate::Result<()> {
        // "ab" in both segments: each segment reads its postings once.
        let index = index_in_segments(&[&["ab", "abc"], &["ab"]])?;
        let field = index.schema().get_field("title").unwrap();
        let searcher = index.reader()?.searcher();
        let mut weight = AutomatonWeight::new(field, PrefixedByA);
        weight.set_max_expansions(5);
        weight.set_cap_across_segments(searcher.segment_readers());
        let counts: Vec<usize> = searcher
            .segment_readers()
            .iter()
            .map(|r| weight.get_match_term_infos(r).unwrap().len())
            .collect();
        assert_eq!(counts, vec![2, 1]);
        Ok(())
    }
}

/// From this many short lists on, [`read_short_lists`] reads them in parts on
/// the current rayon pool. (The crate's tests split from 2 lists on.)
const PARALLEL_SHORT_LISTS: usize = if cfg!(test) { 2 } else { 2048 };

/// The docs of `infos` (lists shorter than one compression block: one block
/// each, read whole), one list after the other in the order of `infos`, in
/// parts to be read in order. Each part is read with one reused reader; many
/// lists are read in parts on the current rayon pool (a broad expansion holds
/// thousands).
fn read_short_lists(
    inverted: &InvertedIndexReader,
    infos: &[&TermInfo],
) -> io::Result<Vec<Vec<DocId>>> {
    let read = |part: &[&TermInfo]| -> io::Result<Vec<DocId>> {
        let mut docs = Vec::new();
        let mut reader: Option<BlockSegmentPostings> = None;
        for info in part {
            match reader.as_mut() {
                Some(reader) => inverted.reset_block_postings_from_terminfo(info, reader)?,
                None => {
                    reader = Some(
                        inverted.read_block_postings_from_terminfo(info, IndexRecordOption::Basic)?,
                    )
                }
            }
            docs.extend_from_slice(reader.as_ref().expect("opened above").docs());
        }
        Ok(docs)
    };
    let threads = rayon::current_num_threads();
    if threads > 1 && infos.len() >= PARALLEL_SHORT_LISTS {
        use rayon::prelude::*;
        infos
            .par_chunks(infos.len().div_ceil(threads * 4))
            .map(read)
            .collect()
    } else {
        Ok(vec![read(infos)?])
    }
}

/// The docs of [`read_short_lists`]' parts, one bit each over the segment's
/// `max_doc` docs; empty when they hold no doc.
fn short_list_bits(parts: &[Vec<DocId>], max_doc: DocId) -> Vec<u64> {
    if parts.iter().all(Vec::is_empty) {
        return Vec::new();
    }
    let mut bits = vec![0u64; (max_doc as usize).div_ceil(64)];
    for &doc in parts.iter().flatten().filter(|&&doc| doc < max_doc) {
        bits[(doc / 64) as usize] |= 1u64 << (doc % 64);
    }
    bits
}

/// Whether `info`'s posting list is shorter than one compression block (see
/// [`WindowedTermUnion`]).
pub(crate) fn is_short_list(info: &TermInfo) -> bool {
    (info.doc_freq as usize) < COMPRESSION_BLOCK_SIZE
}

/// Docs in one window of an [`AutomatonWeight`] scorer's [`WindowedTermUnion`].
const UNION_WINDOW: u32 = 1 << 16;

/// The union of the matched terms' postings, filled into a bitset one window
/// of `window` docs at a time as the scorer moves on: the first docs
/// come after reading only the postings blocks of the first window, not every
/// posting of every matched term (a broad expansion holds millions). Each
/// posting list is read once, in order, as a whole-segment bitset would.
///
/// A list shorter than one compression block is one block, read whole when
/// it is opened: such lists (most of a broad expansion's terms, e.g. the
/// vocalized spellings of a word) go straight into one bitset over the
/// segment ([`short_list_bits`]), and only the longer lists are kept
/// open and read window by window (a kept open list holds its decode
/// buffers: thousands of them cost more to allocate, walk and drop than
/// their docs cost to read).
pub(crate) struct WindowedTermUnion {
    /// Each longer term's postings and the cursor in its loaded block
    /// (exhausted lists are dropped).
    postings: Vec<(BlockSegmentPostings, usize)>,
    /// The docs of the lists shorter than one block, one bit each over the
    /// whole segment (empty when there are none).
    short: Vec<u64>,
    /// The window's docs, one bit each, relative to `start`.
    words: Vec<u64>,
    start: DocId,
    /// Docs in one window (a power of two, at least 64).
    window: u32,
    /// The word of `words` being read and its bits not yet returned.
    word: usize,
    bits: u64,
    max_doc: DocId,
    doc: DocId,
    size_hint: u32,
}

impl WindowedTermUnion {
    /// The union of the postings of `infos` (terms of `inverted`).
    fn open(
        inverted: &InvertedIndexReader,
        infos: &[TermInfo],
        max_doc: DocId,
    ) -> io::Result<WindowedTermUnion> {
        Ok(Self::open_with_short_docs(inverted, infos, max_doc, UNION_WINDOW)?.0)
    }

    /// [`open`](Self::open) with windows of `window` docs (a power of two, at
    /// least 64); also returns the docs of the short lists
    /// ([`is_short_list`]), one list after the other in the order of `infos`,
    /// in parts to be read in order.
    pub(crate) fn open_with_short_docs(
        inverted: &InvertedIndexReader,
        infos: &[TermInfo],
        max_doc: DocId,
        window: u32,
    ) -> io::Result<(WindowedTermUnion, Vec<Vec<DocId>>)> {
        debug_assert!(window.is_power_of_two() && window >= 64);
        let size_hint = infos
            .iter()
            .fold(0u64, |n, info| n + u64::from(info.doc_freq))
            .min(u64::from(max_doc)) as u32;
        let (short_infos, long_infos): (Vec<&TermInfo>, Vec<&TermInfo>) =
            infos.iter().partition(|info| is_short_list(info));
        let mut postings = Vec::with_capacity(long_infos.len());
        for info in long_infos {
            let list = inverted.read_block_postings_from_terminfo(info, IndexRecordOption::Basic)?;
            if !list.docs().is_empty() {
                postings.push((list, 0));
            }
        }
        let short_docs = read_short_lists(inverted, &short_infos)?;
        let short = short_list_bits(&short_docs, max_doc);
        let mut union = WindowedTermUnion {
            postings,
            short,
            words: vec![0u64; (window / 64) as usize],
            start: 0,
            window,
            word: 0,
            bits: 0,
            max_doc,
            doc: 0,
            size_hint,
        };
        union.doc = union.next_window(0);
        Ok((union, short_docs))
    }

    /// The first doc of the short lists at or after `from`, when one is
    /// before `until` (else TERMINATED; the words past `until` are not read).
    fn next_short(&self, from: DocId, until: DocId) -> DocId {
        let mut word = (from / 64) as usize;
        let Some(&first) = self.short.get(word) else {
            return TERMINATED;
        };
        let mut bits = first & (!0u64 << (from % 64));
        loop {
            if bits != 0 {
                let doc = word as DocId * 64 + bits.trailing_zeros();
                return if doc < until { doc } else { TERMINATED };
            }
            word += 1;
            if word as u64 * 64 >= u64::from(until) {
                return TERMINATED;
            }
            match self.short.get(word) {
                Some(&next) => bits = next,
                None => return TERMINATED,
            }
        }
    }

    /// The smallest doc any list still holds.
    fn next_listed(&self) -> DocId {
        self.postings
            .iter()
            .map(|(p, at)| p.docs()[*at])
            .min()
            .unwrap_or(TERMINATED)
    }

    /// Fills the window holding `from` (or the first non-empty one after it)
    /// and returns its first doc at or after `from`, or TERMINATED.
    fn next_window(&mut self, from: DocId) -> DocId {
        let mut from = from;
        loop {
            let listed = self.next_listed().max(from);
            let first = listed.min(self.next_short(from, listed));
            if first >= self.max_doc || first == TERMINATED {
                self.postings.clear();
                self.short = Vec::new();
                return TERMINATED;
            }
            self.start = first & !(self.window - 1);
            self.fill();
            self.word = ((first - self.start) / 64) as usize;
            self.bits = self.words[self.word] & (!0u64 << ((first - self.start) % 64));
            let doc = self.next_in_window();
            if doc != TERMINATED {
                return doc;
            }
            from = self.start + self.window;
        }
    }

    /// Reads every list up to the window's end into `words`.
    fn fill(&mut self) {
        // the short lists' bits of the window, then the longer lists' docs
        let from = (self.start / 64) as usize;
        let short = self.short.get(from..).unwrap_or_default();
        let copied = short.len().min(self.words.len());
        self.words[..copied].copy_from_slice(&short[..copied]);
        self.words[copied..].iter_mut().for_each(|w| *w = 0);
        let end = self.start.saturating_add(self.window);
        let start = self.start;
        let words = &mut self.words;
        self.postings.retain_mut(|(p, at)| loop {
            let docs = p.docs();
            if docs.is_empty() {
                return false;
            }
            let mut i = *at;
            while i < docs.len() && docs[i] < end {
                if docs[i] >= start {
                    let d = docs[i] - start;
                    words[(d / 64) as usize] |= 1u64 << (d % 64);
                }
                i += 1;
            }
            if i < docs.len() {
                *at = i;
                return true;
            }
            p.advance();
            *at = 0;
        });
    }

    /// The next set bit of the window from (`word`, `bits`) on.
    fn next_in_window(&mut self) -> DocId {
        loop {
            if self.bits != 0 {
                let bit = self.bits.trailing_zeros();
                self.bits &= self.bits - 1;
                let doc = self.start + self.word as u32 * 64 + bit;
                return if doc < self.max_doc { doc } else { TERMINATED };
            }
            self.word += 1;
            if self.word >= self.words.len() {
                return TERMINATED;
            }
            self.bits = self.words[self.word];
        }
    }

    /// Skips every list to its first doc at or after `target` (a window
    /// past the loaded one: nothing in between is read).
    fn skip_lists(&mut self, target: DocId) {
        self.postings.retain_mut(|(p, at)| {
            if p.docs()[*at] >= target {
                return true;
            }
            let mut i = p.seek(target);
            loop {
                let docs = p.docs();
                if docs.is_empty() {
                    return false;
                }
                if i < docs.len() {
                    *at = i;
                    return true;
                }
                p.advance();
                i = 0;
            }
        });
    }
}

impl DocSet for WindowedTermUnion {
    fn advance(&mut self) -> DocId {
        if self.doc == TERMINATED {
            return TERMINATED;
        }
        let doc = self.next_in_window();
        self.doc = if doc != TERMINATED {
            doc
        } else {
            let next = self.start.saturating_add(self.window);
            if next >= self.max_doc {
                self.postings.clear();
                TERMINATED
            } else {
                self.next_window(next)
            }
        };
        self.doc
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.doc == TERMINATED || self.doc >= target {
            return self.doc;
        }
        if target >= self.max_doc {
            self.postings.clear();
            self.doc = TERMINATED;
            return TERMINATED;
        }
        if target < self.start.saturating_add(self.window) {
            let at = target - self.start;
            self.word = (at / 64) as usize;
            self.bits = self.words[self.word] & (!0u64 << (at % 64));
            let doc = self.next_in_window();
            if doc != TERMINATED {
                self.doc = doc;
                return doc;
            }
            return self.advance_past_window();
        }
        self.skip_lists(target);
        self.doc = self.next_window(target);
        self.doc
    }

    fn doc(&self) -> DocId {
        self.doc
    }

    fn size_hint(&self) -> u32 {
        self.size_hint
    }
}

impl WindowedTermUnion {
    fn advance_past_window(&mut self) -> DocId {
        let next = self.start.saturating_add(self.window);
        self.doc = if next >= self.max_doc {
            self.postings.clear();
            TERMINATED
        } else {
            self.next_window(next)
        };
        self.doc
    }
}

#[cfg(test)]
mod windowed_union_tests {
    use super::*;
    use crate::schema::{Schema, STRING};
    use crate::{doc, Index, IndexWriter, Term};

    /// The windowed union returns exactly the docs a whole-segment bitset
    /// holds, with advance and with seeks across and inside windows; lists
    /// of every kind: long (several blocks), short (under one block, read
    /// into the segment bitset) spread over windows, one block exactly, a
    /// single doc at the end.
    #[test]
    fn same_docs_as_a_bitset() -> crate::Result<()> {
        let mut schema = Schema::builder();
        let f = schema.add_text_field("t", STRING);
        let index = Index::create_in_ram(schema.build());
        let n: u32 = 3 * UNION_WINDOW + 777;
        let term = |i: u32| -> &'static str {
            if (2 * UNION_WINDOW..2 * UNION_WINDOW + 2 * 128).contains(&i) && i % 2 == 1 {
                "e"
            } else if i % 7 == 0 {
                "a"
            } else if i % 13 == 0 || (i > UNION_WINDOW && i < UNION_WINDOW + 50) {
                "b"
            } else if i == n - 1 {
                "c"
            } else if i % 2003 == 5 {
                "d"
            } else {
                "z"
            }
        };
        {
            let mut w: IndexWriter = index.writer_for_tests()?;
            for i in 0..n {
                w.add_document(doc!(f => term(i)))?;
            }
            w.commit()?;
        }
        let reader = index.reader()?;
        let searcher = reader.searcher();
        let seg = searcher.segment_reader(0);
        let inv = seg.inverted_index(f)?;
        let infos: Vec<TermInfo> = ["a", "b", "c", "d", "e"]
            .iter()
            .map(|t| {
                inv.get_term_info(&Term::from_field_text(f, t))
                    .unwrap()
                    .unwrap()
            })
            .collect();
        let short = |t: usize| (infos[t].doc_freq as usize) < COMPRESSION_BLOCK_SIZE;
        assert!(!short(0) && !short(1) && short(2) && short(3) && !short(4));
        assert_eq!(infos[4].doc_freq as usize, COMPRESSION_BLOCK_SIZE);
        let open = || WindowedTermUnion::open(&inv, &infos, seg.max_doc()).unwrap();
        let want: Vec<DocId> = (0..n).filter(|&i| term(i) != "z").collect();
        let mut u = open();
        let mut got = Vec::new();
        while u.doc() != TERMINATED {
            got.push(u.doc());
            u.advance();
        }
        assert_eq!(got, want);
        for &target in &[
            0,
            5,
            6,
            100,
            2008,
            UNION_WINDOW - 1,
            UNION_WINDOW + 3,
            2 * UNION_WINDOW + 1,
            2 * UNION_WINDOW + 300,
            n - 2,
            n - 1,
            n,
        ] {
            let mut u = open();
            u.seek(target / 2);
            let first = want
                .iter()
                .copied()
                .find(|&d| d >= target)
                .unwrap_or(TERMINATED);
            assert_eq!(u.seek(target), first, "seek {target}");
            let rest: Vec<DocId> = std::iter::from_fn(|| {
                let d = u.advance();
                (d != TERMINATED).then_some(d)
            })
            .collect();
            let want_rest: Vec<DocId> = want.iter().copied().filter(|&d| d > first).collect();
            assert_eq!(rest, want_rest, "after seek {target}");
        }
        // only short lists (no list kept open)
        let only_short = [infos[2].clone(), infos[3].clone()];
        let mut u = WindowedTermUnion::open(&inv, &only_short, seg.max_doc())?;
        let mut got = Vec::new();
        while u.doc() != TERMINATED {
            got.push(u.doc());
            u.advance();
        }
        let want: Vec<DocId> = (0..n).filter(|&i| matches!(term(i), "c" | "d")).collect();
        assert_eq!(got, want);
        Ok(())
    }
}
