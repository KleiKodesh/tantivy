use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use tantivy_fst::Automaton;

use super::phrase_prefix_query::prefix_end;
use crate::index::{InvertedIndexReader, SegmentReader};
use crate::postings::TermInfo;
use crate::query::union::{DocUnion, TermLists};
use crate::query::{ConstScorer, Explanation, Scorer, SegmentMemo, Weight};
use crate::schema::{Field, IndexRecordOption};
use crate::termdict::{
    ClassOf, ClassedLevel, TermDictionary, TermStreamer, WithoutKeys, ZeroWidthChars,
};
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
    // How often the terms were taken (changed under `matched`'s lock).
    taken: Arc<AtomicU64>,
}

/// See [`MatchedTermsSink::terms_walked`].
static TERMS_WALKED: AtomicU64 = AtomicU64::new(0);

/// See [`MatchedTermsSink::groups_settled`].
static GROUPS_SETTLED: AtomicU64 = AtomicU64::new(0);

/// See [`MatchedTermsSink::settling_postings`].
static SETTLING_POSTINGS: AtomicU64 = AtomicU64::new(0);

/// Terms a walk came to, added to [`TERMS_WALKED`] when it ends.
struct Walked(u64);

impl Drop for Walked {
    fn drop(&mut self) {
        TERMS_WALKED.fetch_add(self.0, Ordering::Relaxed);
    }
}

impl MatchedTermsSink {
    /// The matching terms the walks under a cap came to so far in this process, kept or not, for
    /// tests.
    #[doc(hidden)]
    pub fn terms_walked() -> u64 {
        TERMS_WALKED.load(Ordering::Relaxed)
    }

    /// The beginnings of terms (whole characters) the shortest-first walks came to so far in this
    /// process, for tests and timing.
    #[doc(hidden)]
    pub fn nodes_walked() -> u64 {
        crate::termdict::nodes_walked()
    }

    /// The groups of zero-width variants whose documents were read to settle a cap's cut so far in
    /// this process, for tests and timing.
    #[doc(hidden)]
    pub fn groups_settled() -> u64 {
        GROUPS_SETTLED.load(Ordering::Relaxed)
    }

    /// The postings of these groups so far in this process: what settling them reads at most (in a
    /// scope less), for tests and timing.
    #[doc(hidden)]
    pub fn settling_postings() -> u64 {
        SETTLING_POSTINGS.load(Ordering::Relaxed)
    }

    /// Creates an empty sink.
    pub fn new() -> MatchedTermsSink {
        MatchedTermsSink::default()
    }

    /// Drains the collected terms as raw term-dictionary bytes
    /// (for `str` fields this is the term's UTF-8 text), sorted and
    /// deduplicated.
    pub fn take_bytes(&self) -> Vec<Vec<u8>> {
        self.take().into_iter().collect()
    }

    /// Drains the collected terms as strings. Terms that are not valid UTF-8
    /// are skipped.
    pub fn take_strings(&self) -> Vec<String> {
        self.take()
            .into_iter()
            .filter_map(|bytes| String::from_utf8(bytes).ok())
            .collect()
    }

    fn take(&self) -> BTreeSet<Vec<u8>> {
        let mut guard = self.lock();
        self.taken.fetch_add(1, Ordering::Relaxed);
        std::mem::take(&mut *guard)
    }

    /// Adds `terms` (sorted), unless `reported` says they were added and nothing was taken since.
    fn report(&self, terms: &[Vec<u8>], reported: &AtomicU64) {
        let mut guard = self.lock();
        let now = self.taken.load(Ordering::Relaxed) + 1;
        if reported.swap(now, Ordering::Relaxed) != now {
            // one sorted batch, not one tree insert each
            let mut batch: BTreeSet<Vec<u8>> = terms.iter().cloned().collect();
            guard.append(&mut batch);
        }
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

/// The class of a matched term for expansion capping, told by how it begins: the terms of class 0
/// first, then those of class 1, and so on; and whether every longer term that begins so is of that
/// class too. See [`AutomatonWeight::set_expansion_class`].
pub type ExpansionClass = Arc<ClassOf>;

/// The documents a search is limited to, as far as its terms go: their posting lists are read there
/// alone ([`TermScope::docs_of`]), and a capped expansion counts only terms with a document there
/// ([`AutomatonWeight::set_term_scope`]). For a segment, its doc ranges (inclusive, sorted, not
/// overlapping), or None for the whole segment.
#[derive(Clone)]
pub struct TermScope(
    #[allow(clippy::type_complexity)]
    pub Arc<dyn Fn(&SegmentReader) -> crate::Result<Option<ScopeRanges>> + Send + Sync>,
);

/// A segment's doc ranges (first and last doc), shared by all who ask for them.
pub type ScopeRanges = Arc<[(DocId, DocId)]>;

impl TermScope {
    /// The docs from the first of `scope` in `segment` to its last; every doc without a scope.
    pub fn docs_of(
        scope: Option<&TermScope>,
        segment: &SegmentReader,
    ) -> crate::Result<std::ops::Range<DocId>> {
        let ranges = match scope {
            Some(scope) => (scope.0)(segment)?,
            None => None,
        };
        Ok(match ranges.as_deref() {
            None => 0..segment.max_doc(),
            Some([]) => 0..0,
            Some([(first, _), .., (_, last)] | [(first, last)]) => *first..last.saturating_add(1),
        })
    }
}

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
type Scopes = Vec<Option<ScopeRanges>>;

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
    // Sort key before the length for capping without a rank; `None`: one class.
    expansion_class: Option<ExpansionClass>,
    // Characters that do not count towards a term's length when capping.
    zero_width: ZeroWidthChars,
    // Terms that always keep a slot under the cap (when they match).
    pinned_terms: Vec<Vec<u8>>,
    // When set, the cap is one cap over all these segments.
    cap_segments: Option<Vec<SegmentReader>>,
    // When set, a capped expansion keeps (and counts toward the cap) only
    // the terms with a document in the scope.
    term_scope: Option<TermScope>,
    // See `set_cancel_flag`.
    cancel: Option<Arc<AtomicBool>>,
    // The expansion over `cap_segments`, computed by the first scorer.
    global_terms: OnceLock<crate::Result<GlobalTerms>>,
    // Each segment's matched terms, read by its first scorer: the other
    // scorers of the same segment take them from here instead of walking the
    // dictionary again (issue #55 items 27, 34).
    // Cleared by every setter (a changed weight walks again).
    segment_terms: SegmentMemo<Arc<SegmentTerms>>,
}

/// One segment's walk (see `AutomatonWeight::segment_terms`): its term
/// infos, the keys for the sink (sorted, the infos in their order; None without a sink) and whether
/// the cap left out a matching term.
struct SegmentTerms {
    infos: Vec<TermInfo>,
    keys: Option<Vec<Vec<u8>>>,
    truncated: bool,
    // Whether the sink has the keys (see `MatchedTermsSink::report`).
    reported: AtomicU64,
    // The terms' posting lists, while a scorer holds them: the segment's
    // scorers open at the same time share them (issue #75).
    lists: Mutex<Weak<TermLists>>,
}

impl SegmentTerms {
    fn new(infos: Vec<TermInfo>, keys: Option<Vec<Vec<u8>>>, truncated: bool) -> SegmentTerms {
        SegmentTerms {
            infos,
            keys,
            truncated,
            reported: AtomicU64::new(0),
            lists: Mutex::default(),
        }
    }

    /// The terms' posting lists, for their docs alone.
    fn lists(&self, inverted: &InvertedIndexReader, max_doc: DocId) -> io::Result<Arc<TermLists>> {
        let lock = || self.lists.lock().unwrap_or_else(|e| e.into_inner());
        let held = lock().upgrade();
        if let Some(lists) = held {
            return Ok(lists);
        }
        // opened outside the lock (see `SegmentMemo::get_or_open`)
        let lists = TermLists::open(inverted, &self.infos, IndexRecordOption::Basic, max_doc)?;
        let lists = Arc::new(lists);
        let mut held = lock();
        if let Some(first) = held.upgrade() {
            return Ok(first);
        }
        *held = Arc::downgrade(&lists);
        Ok(lists)
    }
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
    A::State: Clone + Send,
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
            expansion_class: None,
            zero_width: ZeroWidthChars::NONE,
            pinned_terms: Vec::new(),
            cap_segments: None,
            term_scope: None,
            cancel: None,
            global_terms: OnceLock::new(),
            segment_terms: SegmentMemo::default(),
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
            expansion_class: None,
            zero_width: ZeroWidthChars::NONE,
            pinned_terms: Vec::new(),
            cap_segments: None,
            term_scope: None,
            cancel: None,
            global_terms: OnceLock::new(),
            segment_terms: SegmentMemo::default(),
        }
    }

    /// Copies every term the automaton matches into `sink` whenever a scorer
    /// is built (once per segment). See [`MatchedTermsSink`].
    pub fn set_matched_terms_sink(&mut self, sink: MatchedTermsSink) {
        self.segment_terms.clear();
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
    /// ([`MatchedTermsSink::is_truncated`]). Without a rank the walk ends with the length level
    /// that fills the cap. Where that level fills it exactly, one more match is searched depth
    /// first (stopping at the first; when none exists this may visit the rest of the matching
    /// subtree), and in a scope ([`set_term_scope`](Self::set_term_scope)) the walk goes on up to
    /// one there. A walk that holds many beginnings of terms and has met few terms also streams the
    /// dictionary once, up to the cap, to see whether all matches fit it.
    pub fn set_max_expansions(&mut self, cap: usize) {
        self.segment_terms.clear();
        self.max_expansions = Some(cap);
    }

    /// Makes the cap one cap over all of `segments` (normally
    /// [`Searcher::segment_readers`](crate::Searcher::segment_readers)): the
    /// segments are walked together, shortest level first, and a term's
    /// document count is summed over them, so the kept terms do not depend on
    /// how the index is split into segments. Computed once, by the first
    /// scorer. With one segment this is the per-segment cap and costs nothing.
    pub fn set_cap_across_segments(&mut self, segments: &[SegmentReader]) {
        self.segment_terms.clear();
        self.cap_segments = (segments.len() > 1).then(|| segments.to_vec());
    }

    /// Terms that always keep a slot under the cap when the automaton matches
    /// them and the dictionary has them (e.g. the exact word typed), even when
    /// they would not rank among the best `cap`; the worst kept slot makes
    /// room.
    pub fn set_pinned_terms(&mut self, terms: Vec<Vec<u8>>) {
        self.segment_terms.clear();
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
        self.segment_terms.clear();
        self.term_scope = Some(scope);
    }

    /// Once `cancel` is set, the postings that settle which terms a full cap keeps are no longer
    /// read. The terms kept are then not the best: for a search whose result is dropped when it is
    /// cancelled. (The walk itself is ended by the automaton.)
    pub fn set_cancel_flag(&mut self, cancel: Arc<AtomicBool>) {
        self.segment_terms.clear();
        self.cancel = Some(cancel);
    }

    /// The primary key the cap sorts by (e.g. a fuzzy match's edit distance).
    pub fn set_expansion_rank(&mut self, rank: ExpansionRank) {
        self.segment_terms.clear();
        self.expansion_rank = Some(rank);
    }

    /// Without a rank: classes of terms, told by how they begin, that take the cap's slots one
    /// after the other, each its shortest terms first (e.g. a word before a mark, then the longer
    /// words). One walk reads them all: what is left of a class is not visited once the cap has no
    /// room for more of it. (A rank, or a JSON path, leaves the classes out.)
    pub fn set_expansion_class(&mut self, class: ExpansionClass) {
        self.segment_terms.clear();
        self.expansion_class = Some(class);
    }

    /// Characters that do not count towards a term's length when the cap
    /// prefers shorter terms, e.g. an intra-word apostrophe, quote or
    /// combining mark the tokenizer keeps. Under a cap, terms that differ only
    /// in them are one slot. See [`ZeroWidthChars`].
    pub fn set_zero_width_chars(&mut self, zero_width: ZeroWidthChars) {
        self.segment_terms.clear();
        self.zero_width = zero_width;
    }

    fn uses_shortest_first_walk(&self) -> bool {
        self.expansion_rank.is_none() && self.json_path_bytes.is_none()
    }

    /// Every match as slots when there are fewer slots than `cap`, by a plain
    /// depth-first stream of each dictionary (it holds no nodes of its own); None
    /// as soon as the cap is reached (the shortest-first walk then decides
    /// which slots are kept). With fewer than `cap` slots every match is kept
    /// whatever the order, so the result is the shortest-first walk's set
    /// (and a pinned term then never pushes one out). For a pattern whose
    /// matches are few but whose live prefixes cover most of the dictionary
    /// (e.g. a regex asking for 15 letters or more, issue #55 item 6).
    fn all_under_cap(
        &self,
        indexes: &[&InvertedIndexReader],
        dicts: &[&TermDictionary],
        cap: usize,
        scopes: Option<&Scopes>,
    ) -> io::Result<Option<Vec<StrippedGroup>>> {
        let class_of = |key: &[u8]| self.expansion_class.as_ref().map_or(0, |of| of(key).0);
        let mut forms: rustc_hash::FxHashSet<(u32, Vec<u8>)> = rustc_hash::FxHashSet::default();
        let mut all: BTreeMap<u32, Vec<(Vec<u8>, TermInfo, u32)>> = BTreeMap::new();
        let mut walked = Walked(0);
        for (at, dict) in dicts.iter().enumerate() {
            let mut stream = self.automaton_stream_with_keys(dict)?;
            while stream.advance() {
                walked.0 += 1;
                let info = stream.value();
                if !in_scope(scopes, indexes, at as u32, info)? {
                    continue;
                }
                let key = stream.key();
                let class = class_of(key);
                forms.insert((class, self.zero_width.strip(key).into_owned()));
                if forms.len() >= cap {
                    return Ok(None);
                }
                let term = (key.to_vec(), info.clone(), at as u32);
                all.entry(class).or_default().push(term);
            }
        }
        let groups = all
            .into_values()
            .flat_map(|terms| group_by_stripped(terms, self.zero_width));
        Ok(Some(groups.collect()))
    }

    /// Walks the dictionaries in lockstep, one length after the other, and
    /// stops at `cap` slots. A slot is one zero-width-stripped form of one
    /// class; its document count is summed over its terms and dictionaries.
    /// The classes take the slots one after the other, each its shortest
    /// terms first; ties at the cut go to the higher document count, then
    /// byte order. Also returns whether the cap left out a matching term.
    fn cap_shortest_first(
        &self,
        indexes: &[&InvertedIndexReader],
        cap: usize,
        check_more: bool,
        scopes: Option<&Scopes>,
    ) -> io::Result<(Vec<StrippedGroup>, bool)> {
        let dicts: Vec<&TermDictionary> = indexes.iter().map(|i| i.terms()).collect();
        let automaton: &A = &self.automaton;
        let class_of = self.expansion_class.as_deref();
        let mut walks: Vec<_> = dicts
            .iter()
            .map(|dict| dict.search_shortest_first_by_class(automaton, self.zero_width, class_of))
            .collect();
        let mut classes: BTreeMap<u32, ClassSlots> = BTreeMap::new();
        let mut truncated = false;
        let mut may_stream = true;
        let mut walked = Walked(0);
        let is_cancelled = || {
            let cancel = self.cancel.as_ref();
            cancel.is_some_and(|cancel| cancel.load(Ordering::Relaxed))
        };
        'walk: loop {
            // The first class with all the slots the ones before it leave (these may still take
            // more of them): what is left of it, and the classes after it, get none.
            let mut room = cap;
            let mut full = None;
            for (&class, slots) in &classes {
                if slots.forms >= room {
                    truncated |= slots.forms > room || classes.range(class + 1..).next().is_some();
                    full = Some(class);
                    break;
                }
                room -= slots.forms;
            }
            if let Some(class) = full {
                let looks_on = check_more && !truncated;
                // (in a scope a term is one more only with a document there: read on up to it)
                if !looks_on || scopes.is_none() {
                    truncated |= looks_on && walks.iter().any(|walk| walk.has_more_from(class));
                    if class == 0 {
                        break;
                    }
                    walks.iter_mut().for_each(|walk| walk.leave_out(class));
                }
            } else {
                let width = walks.iter().map(|walk| walk.width()).sum::<usize>();
                // (those the cap counts: in a scope most of the terms met may have no document)
                let met = classes.values().map(|slots| slots.forms).sum::<usize>();
                let is_sparse = met.saturating_mul(SPARSE_WALK) < width;
                if may_stream && width > STREAM_FROM && is_sparse {
                    may_stream = false;
                    if let Some(all) = self.all_under_cap(indexes, &dicts, cap, scopes)? {
                        return Ok((all, false));
                    }
                }
            }
            let mut level: BTreeMap<u32, Vec<(Vec<u8>, TermInfo, u32)>> = BTreeMap::new();
            let mut is_over = true;
            for (at, walk) in walks.iter_mut().enumerate() {
                let Some(terms): Option<ClassedLevel> = walk.step()? else {
                    continue;
                };
                is_over = false;
                walked.0 += terms.len() as u64;
                for (n, (key, info, class)) in terms.into_iter().enumerate() {
                    // (in a scope each term's postings are read)
                    if scopes.is_some() && n % 256 == 0 && is_cancelled() {
                        break 'walk;
                    }
                    if in_scope(scopes, indexes, at as u32, &info)? {
                        level.entry(class).or_default().push((key, info, at as u32));
                    }
                }
            }
            if is_over {
                break;
            }
            for (class, terms) in level {
                let groups = group_by_stripped(terms, self.zero_width);
                let slots = classes.entry(class).or_default();
                slots.forms += groups.len();
                slots.levels.push(groups);
            }
        }
        let mut kept: Vec<StrippedGroup> = Vec::new();
        for mut groups in classes.into_values().flat_map(|slots| slots.levels) {
            let room = cap - kept.len();
            if groups.len() > room {
                truncated = true;
                if room == 0 {
                    break;
                }
                // the cut is decided by doc counts: a group of several terms counts each doc once
                let cancel = self.cancel.as_deref();
                settle_cut(indexes, &mut groups, room, self.pinned_terms.len(), cancel)?;
                groups.sort_unstable_by(|a, b| {
                    b.doc_freq
                        .cmp(&a.doc_freq)
                        .then_with(|| a.stripped.cmp(&b.stripped))
                });
                groups.truncate(room);
            }
            kept.extend(groups);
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
            let cancel = self.cancel.as_deref();
            settle_cut(indexes, &mut tied, cap - first, self.pinned_terms.len(), cancel)?;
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
    /// a matching term (`check_more`: also where it is filled exactly).
    fn capped_terms(
        &self,
        indexes: &[&InvertedIndexReader],
        cap: usize,
        check_more: bool,
        scopes: Option<&Scopes>,
    ) -> io::Result<(Vec<KeptTerm>, bool)> {
        let dicts: Vec<&TermDictionary> = indexes.iter().map(|i| i.terms()).collect();
        let dicts = dicts.as_slice();
        let (mut slots, mut truncated) = if self.uses_shortest_first_walk() {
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
            let computed = (|| -> crate::Result<GlobalTerms> {
                let mut indexes = Vec::with_capacity(segments.len());
                for reader in segments {
                    indexes.push(reader.inverted_index(self.field)?);
                }
                let refs: Vec<&InvertedIndexReader> = indexes.iter().map(|i| &**i).collect();
                let scopes = self.scopes_of(segments)?;
                let (terms, truncated) = self.capped_terms(&refs, cap, true, scopes.as_ref())?;
                Ok(GlobalTerms { terms, truncated })
            })();
            let _ = self.global_terms.set(computed);
        }
        self.global_terms
            .get()
            .expect("stored above")
            .as_ref()
            .map_err(|err| err.clone().into_io())
    }

    /// Every term the automaton matches in `reader`'s dictionary
    /// (`inverted`), capped and reported to the sink as configured: walked
    /// by the segment's first scorer, the same for its other scorers.
    fn matched_terms(
        &self,
        reader: &SegmentReader,
        inverted: &InvertedIndexReader,
    ) -> io::Result<Arc<SegmentTerms>> {
        let terms = self.segment_terms.get_or_open(reader.segment_id(), || {
            let wants_keys = self.matched_terms_sink.is_some();
            self.walk_matched_terms(reader, inverted, wants_keys)
                .map(Arc::new)
        })?;
        if let Some(sink) = &self.matched_terms_sink {
            if let Some(keys) = &terms.keys {
                sink.report(keys, &terms.reported);
            }
            if terms.truncated {
                sink.mark_truncated();
            }
        }
        Ok(terms)
    }

    /// [`matched_terms`](Self::matched_terms)'s walk of one segment.
    /// `wants_keys`: the terms too, not their infos alone.
    fn walk_matched_terms(
        &self,
        reader: &SegmentReader,
        inverted: &InvertedIndexReader,
        wants_keys: bool,
    ) -> io::Result<SegmentTerms> {
        let term_dict = inverted.terms();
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
                        .map_err(crate::TantivyError::into_io)?;
                    local = self.capped_terms(&[inverted], cap, wants_keys, scopes.as_ref())?;
                    (&local.0, local.1, Some(0))
                }
            };
            let mut found: Vec<(&[u8], TermInfo)> = Vec::with_capacity(kept.len());
            for (key, walked) in kept {
                // the walk's own info when it read this dictionary, else a lookup
                let info = match (walked, at) {
                    (Some(walked), Some(at)) => walked
                        .iter()
                        .find(|(index, _)| *index == at)
                        .map(|(_, info)| info.clone()),
                    _ => term_dict.get(key)?,
                };
                found.extend(info.map(|info| (key.as_slice(), info)));
            }
            let mut keys = None;
            if wants_keys {
                found.sort_unstable_by_key(|(key, _)| *key);
                keys = Some(found.iter().map(|(key, _)| key.to_vec()).collect());
            }
            let infos = found.into_iter().map(|(_, info)| info).collect();
            return Ok(SegmentTerms::new(infos, keys, truncated));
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
            return Ok(SegmentTerms::new(infos, Some(keys), false));
        }
        let mut term_stream = self.automaton_stream(term_dict)?;
        let mut infos = Vec::new();
        while term_stream.advance() {
            infos.push(term_stream.value().clone());
        }
        Ok(SegmentTerms::new(infos, None, false))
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
        let mut walked = Walked(0);
        while stream.advance() {
            walked.0 += 1;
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
        let terms = self.matched_terms(reader, &inverted_index)?;
        Ok(terms.infos.clone())
    }

    /// The terms the automaton matches in `reader`'s dictionary (under a cap: those kept), in byte
    /// order, each with its info, and whether the cap left out a matching term. A sink gets
    /// nothing.
    #[allow(clippy::type_complexity)]
    pub fn get_match_terms(
        &self,
        reader: &SegmentReader,
    ) -> crate::Result<(Vec<(Vec<u8>, TermInfo)>, bool)> {
        let inverted_index = reader.inverted_index(self.field)?;
        let terms = self.walk_matched_terms(reader, &inverted_index, true)?;
        let keys = terms.keys.unwrap_or_default();
        Ok((keys.into_iter().zip(terms.infos).collect(), terms.truncated))
    }

    /// Reports the terms that match the automaton to the attached
    /// [`MatchedTermsSink`]; false when there are none.
    pub(crate) fn report_match_terms(&self, reader: &SegmentReader) -> crate::Result<bool> {
        let inverted_index = reader.inverted_index(self.field)?;
        let terms = self.matched_terms(reader, &inverted_index)?;
        Ok(!terms.infos.is_empty())
    }

    /// The field this weight searches.
    pub fn field(&self) -> Field {
        self.field
    }
}

impl<A> Weight for AutomatonWeight<A>
where
    A: Automaton + Send + Sync + 'static,
    A::State: Clone + Send,
{
    fn collect_matched_terms(&self, reader: &SegmentReader) -> crate::Result<()> {
        self.report_match_terms(reader)?;
        Ok(())
    }

    fn scorer(&self, reader: &SegmentReader, boost: Score) -> crate::Result<Box<dyn Scorer>> {
        let inverted_index = reader.inverted_index(self.field)?;
        let terms = self.matched_terms(reader, &inverted_index)?;
        let lists = terms.lists(&inverted_index, reader.max_doc())?;
        let docs = DocUnion::scanning(lists);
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

/// A shortest-first walk that holds more beginnings of terms than this, and has met fewer than one
/// slot for [`SPARSE_WALK`] of them, first asks a plain stream whether all terms fit the cap.
const STREAM_FROM: usize = if cfg!(test) { 8 } else { 1 << 14 };
const SPARSE_WALK: usize = 64;

/// The slots of one class in a shortest-first walk.
#[derive(Default)]
struct ClassSlots {
    /// One length after the other.
    levels: Vec<Vec<StrippedGroup>>,
    forms: usize,
}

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
/// missing from the kept groups takes the worst kept group's slot). `cancel`:
/// once set nothing more is read, and the counts are of no use.
fn settle_cut(
    indexes: &[&InvertedIndexReader],
    groups: &mut [StrippedGroup],
    room: usize,
    pins: usize,
    cancel: Option<&AtomicBool>,
) -> io::Result<()> {
    for room in room.saturating_sub(pins).max(1)..=room {
        if groups.len() <= room {
            continue;
        }
        let mut lows: Vec<u64> = groups.iter().map(StrippedGroup::min_docs).collect();
        let mut highs: Vec<u64> = groups.iter().map(|g| g.doc_freq).collect();
        let (_, &mut out_below, _) = lows.select_nth_unstable_by(room - 1, |a, b| b.cmp(a));
        let (_, &mut in_above, _) = highs.select_nth_unstable_by(room, |a, b| b.cmp(a));
        let contested: Vec<&mut StrippedGroup> = groups
            .iter_mut()
            .filter(|g| g.terms.len() > 1 && !g.exact)
            .filter(|g| g.doc_freq >= out_below && g.min_docs() <= in_above)
            .collect();
        let settle = |group: &mut StrippedGroup| -> io::Result<()> {
            let summed = group.term_doc_freqs.iter().sum();
            GROUPS_SETTLED.fetch_add(1, Ordering::Relaxed);
            SETTLING_POSTINGS.fetch_add(summed, Ordering::Relaxed);
            if let Some(docs) = union_doc_freq(indexes, &group.terms, &group.infos, cancel)? {
                group.doc_freq = docs;
                group.exact = true;
            }
            Ok(())
        };
        // (a thread of no pool reads them itself: rayon would start its global pool)
        if contested.len() > 1 && rayon::current_thread_index().is_some() {
            use rayon::prelude::*;
            contested.into_par_iter().try_for_each(settle)?;
        } else {
            contested.into_iter().try_for_each(settle)?;
        }
    }
    Ok(())
}

/// More docs of one form than this (64 KB) are counted in a bit per doc of the
/// segment, so a thread holds that at most, however many postings a form has.
const LISTED_DOCS: usize = if cfg!(test) { 16 } else { 1 << 14 };

/// The docs holding any of `terms` (one zero-width-stripped form), each
/// counted once, summed over `indexes` (segments hold disjoint docs).
/// `infos`: each term's infos as the walk read them (aligned with `terms`;
/// None: looked up). None once `cancel` is set (asked before every block).
fn union_doc_freq(
    indexes: &[&InvertedIndexReader],
    terms: &[Vec<u8>],
    infos: &[Option<Vec<(u32, TermInfo)>>],
    cancel: Option<&AtomicBool>,
) -> io::Result<Option<u64>> {
    let is_cancelled = || cancel.is_some_and(|cancel| cancel.load(Ordering::Relaxed));
    let set = |docs: &mut Vec<DocId>, bits: &mut Vec<u64>| {
        for doc in docs.drain(..) {
            let word = (doc / 64) as usize;
            if word >= bits.len() {
                bits.resize(word + 1, 0);
            }
            bits[word] |= 1 << (doc % 64);
        }
    };
    let mut total = 0u64;
    let (mut docs, mut bits) = (Vec::new(), Vec::new());
    for (at, inverted) in indexes.iter().enumerate() {
        docs.clear();
        bits.clear();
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
            while !postings.docs().is_empty() {
                if is_cancelled() {
                    return Ok(None);
                }
                docs.extend_from_slice(postings.docs());
                if docs.len() > LISTED_DOCS {
                    set(&mut docs, &mut bits);
                }
                postings.advance();
            }
        }
        if bits.is_empty() {
            // (the stable sort takes each term's docs, in order already, as one run: many terms are
            // merged in pairs, not one after the other into a growing list)
            docs.sort();
            docs.dedup();
            total += docs.len() as u64;
        } else {
            set(&mut docs, &mut bits);
            total += bits.iter().map(|word| u64::from(word.count_ones())).sum::<u64>();
        }
    }
    Ok(Some(total))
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
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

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
            let docs = super::union_doc_freq(&[&inverted], &g.terms, &g.infos, None)?;
            g.doc_freq = docs.expect("not cancelled");
        }
        // a cancelled search reads none of them
        let mut cancelled = groups()?;
        let flag = std::sync::atomic::AtomicBool::new(true);
        super::settle_cut(&[&inverted], &mut cancelled, 10, 0, Some(&flag))?;
        for (cancelled, summed) in cancelled.iter().zip(groups()?) {
            assert_eq!(cancelled.doc_freq, summed.doc_freq);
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
                super::settle_cut(&[&inverted], &mut settled, room, pins, None)?;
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

    /// Matches the terms that hold a `b`.
    struct HoldsB;

    impl Automaton for HoldsB {
        type State = bool;

        fn start(&self) -> bool {
            false
        }

        fn is_match(&self, holds: &bool) -> bool {
            *holds
        }

        fn accept(&self, holds: &bool, byte: u8) -> bool {
            *holds || byte == b'b'
        }
    }

    static MARKS: [(char, char); 1] = [('\u{300}', '\u{36F}')];

    fn letters_of(term: &str) -> String {
        let is_letter = |c: &char| c.is_ascii_alphabetic();
        term.chars().filter(is_letter).collect()
    }

    /// "ab" itself, then what goes on with a `b`, then all others.
    fn class_after_ab(term: &[u8]) -> (u32, bool) {
        let letters = letters_of(std::str::from_utf8(term).unwrap());
        match letters.as_bytes() {
            [] | [b'a'] => (2, false),
            [b'a', b'b'] => (0, false),
            [b'a', b'b', b'b', ..] => (1, true),
            _ => (2, true),
        }
    }

    #[test]
    fn test_automaton_weight_cap_keeps_what_a_full_walk_keeps() -> crate::Result<()> {
        let mut seed = 11u64;
        let mut next = move |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        const IN_SCOPE: usize = 6;
        for round in 0..12 {
            // three segments of 25 docs, terms of three letters with quotes and marks between them
            let mut segments: Vec<Vec<Vec<String>>> = Vec::new();
            for _ in 0..3 {
                let mut term = || {
                    let mut term = String::new();
                    for _ in 0..1 + next(5) {
                        term.push(['a', 'b', 'c'][next(3)]);
                        if next(5) == 0 {
                            term.push(['"', '\'', '\u{301}', '\u{302}'][next(4)]);
                        }
                    }
                    term
                };
                segments.push((0..25).map(|_| (0..4).map(|_| term()).collect()).collect());
            }
            let mut schema = Schema::builder();
            let title = schema.add_text_field("title", STRING);
            let index = Index::create_in_ram(schema.build());
            let mut writer: IndexWriter = index.writer_for_tests()?;
            writer.set_merge_policy(Box::new(crate::indexer::NoMergePolicy));
            for docs in &segments {
                for terms in docs {
                    let mut doc = crate::TantivyDocument::default();
                    terms.iter().for_each(|term| doc.add_text(title, term));
                    writer.add_document(doc)?;
                }
                writer.commit()?;
            }
            let searcher = index.reader()?.searcher();
            assert_eq!(searcher.segment_readers().len(), 3);
            for (has_classes, has_scope) in [(false, false), (true, false), (false, true), (true, true)] {
                // each form of each class, the best first: its terms, and the docs that hold one
                type Form = (BTreeSet<String>, BTreeSet<(usize, usize)>);
                let mut forms: BTreeMap<(u32, usize, String), Form> = BTreeMap::new();
                for (ord, docs) in segments.iter().enumerate() {
                    let in_scope = if has_scope { IN_SCOPE } else { docs.len() };
                    let known: BTreeSet<&String> = docs[..in_scope].iter().flatten().collect();
                    for (doc, terms) in docs.iter().enumerate() {
                        for term in terms {
                            if !term.contains('b') || !known.contains(term) {
                                continue;
                            }
                            let letters = letters_of(term);
                            let class = match has_classes {
                                true => class_after_ab(term.as_bytes()).0,
                                false => 0,
                            };
                            let form = forms.entry((class, letters.len(), letters)).or_default();
                            form.0.insert(term.clone());
                            form.1.insert((ord, doc));
                        }
                    }
                }
                let mut forms: Vec<_> = forms.into_iter().collect();
                forms.sort_by_key(|((class, length, letters), (_, docs))| {
                    (*class, *length, std::cmp::Reverse(docs.len()), letters.clone())
                });
                for cap in [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, forms.len(), forms.len() + 1] {
                    let mut expected: Vec<String> = Vec::new();
                    for (_, (terms, _)) in forms.iter().take(cap) {
                        expected.extend(terms.iter().cloned());
                    }
                    expected.sort();
                    let kept = || -> crate::Result<(Vec<String>, bool)> {
                        let mut weight = AutomatonWeight::new(title, HoldsB);
                        let sink = super::MatchedTermsSink::new();
                        weight.set_matched_terms_sink(sink.clone());
                        weight.set_max_expansions(cap);
                        weight.set_zero_width_chars(
                            crate::termdict::ZeroWidthChars::new(b"'\"").with_ranges(&MARKS),
                        );
                        if has_classes {
                            weight.set_expansion_class(Arc::new(class_after_ab));
                        }
                        if has_scope {
                            let first: super::ScopeRanges = Arc::from([(0, IN_SCOPE as u32 - 1)]);
                            weight.set_term_scope(super::TermScope(Arc::new(move |_| {
                                Ok(Some(first.clone()))
                            })));
                        }
                        weight.set_cap_across_segments(searcher.segment_readers());
                        let mut found = BTreeSet::new();
                        for reader in searcher.segment_readers() {
                            weight.report_match_terms(reader)?;
                            // the terms with their infos are the dictionary's
                            let (terms, _) = weight.get_match_terms(reader)?;
                            let inverted = reader.inverted_index(title)?;
                            for (term, info) in terms {
                                assert_eq!(inverted.terms().get(&term)?, Some(info));
                                found.insert(String::from_utf8(term).unwrap());
                            }
                        }
                        let kept = sink.take_strings();
                        assert_eq!(kept, found.into_iter().collect::<Vec<_>>());
                        Ok((kept, sink.is_truncated()))
                    };
                    let expected = (expected, forms.len() > cap);
                    let case = format!("round {round} classes {has_classes} scope {has_scope} cap {cap}");
                    assert_eq!(kept()?, expected, "{case}");
                    assert_eq!(pool.install(kept)?, expected, "{case}, on a pool");
                }
            }
        }
        Ok(())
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
