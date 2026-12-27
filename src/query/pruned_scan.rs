//! The best documents of a query scored by a sum of clauses, without scoring the others.

use std::ops::Range;

use crate::query::Scorer;
use crate::{DocId, Score, TERMINATED};

/// A score of two parts compared one after the other: the higher `tier` first, then the higher
/// `rest`. What clauses add to a document is summed part by part, in the order of the clauses, so
/// a document's score is the same to the bit however it was found.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TieredScore {
    /// Compared first.
    pub tier: Score,
    /// Compared within a tier.
    pub rest: Score,
}

impl TieredScore {
    /// The sum of `scores`, added up in their order. With each score at most another's, the sum is
    /// at most the other's (a rounded sum of floats never goes down when a term goes up).
    pub fn sum(scores: impl Iterator<Item = TieredScore>) -> TieredScore {
        scores.fold(TieredScore::default(), |sum, score| TieredScore {
            tier: sum.tier + score.tier,
            rest: sum.rest + score.rest,
        })
    }
}

/// One clause of a score: the documents it adds something to, and how much.
pub trait ScoreClause: Send {
    /// About how many documents it is read for when they are sought one after the other.
    fn cost(&self) -> u64;

    /// The most it adds to any document, part by part. (A document it does not hold gets 0, so a
    /// part below 0 counts as 0.)
    fn bound(&self) -> TieredScore;

    /// The first document at or after `target` it may add something to, or [`TERMINATED`]. The
    /// targets of this and [`score`](Self::score) together never go down.
    fn seek(&mut self, target: DocId) -> DocId;

    /// What it adds to `doc`: 0 when it does not hold it.
    fn score(&mut self, doc: DocId) -> TieredScore;

    /// True when a score takes much longer than telling whether a document matches the query (it
    /// reads positions): it is asked last.
    fn is_slow(&self) -> bool {
        false
    }

    /// True when it adds its bound to every document it counts for: it is asked for neither
    /// documents nor scores.
    fn holds_all(&self) -> bool {
        false
    }
}

/// The best documents found so far, and with them what a further one needs. Several scans may fill
/// the same places: what is needed may go up at any time, never down.
pub trait FirstPlaces {
    /// Whether a document at or after `doc` that scores at most `bound` may still take a place.
    fn admits(&self, doc: DocId, bound: TieredScore) -> bool;

    /// Whether `doc`, which matches the query, counts at all (deleted documents, filters).
    fn keeps(&mut self, doc: DocId) -> bool;

    /// Takes `doc`, which is kept, if its score still has a place. Returns whether what a further
    /// document needs went up.
    fn offer(&mut self, doc: DocId, score: TieredScore) -> bool;

    /// From here on the scan may pass documents over without offering them. Until it calls this,
    /// every document that is kept is offered, with its score, whether it can take a place or not.
    /// Called for every range of which documents are passed over.
    fn skips(&mut self) {}

    /// No document from `doc` on can take a place: the scan ends there. Every one before it was
    /// offered, unless [`skips`](Self::skips) was called.
    fn ends(&mut self, _doc: DocId) {
        self.skips();
    }

    /// True ends the scan (asked every now and then).
    fn is_stopped(&self) -> bool {
        false
    }

    /// True as long as every kept document has a place, whatever its score: the bounds are not
    /// looked at.
    fn is_open(&self) -> bool {
        false
    }
}

/// Documents passed between two looks at what the places need by now and whether to stop.
const STEPS_PER_LOOK: u32 = 1024;

/// Which documents can still take a place.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Candidates {
    /// Every one the query matches.
    All,
    /// Those of a clause other than this many, the costliest: these alone do not reach a place.
    Without(usize),
    /// The same, where the query holds fewer documents than those clauses: it leads to them.
    Matching,
    None,
}

/// A scan of one segment for the first places of a query whose score is a sum of clauses.
///
/// The clauses do not decide what matches: the query's own scorer does. Once the places are taken,
/// a document must beat the last of them. The costliest clauses whose bounds together do not reach
/// that are left out (as MaxScore does): only the documents of the others are looked at, or the
/// query's where these are fewer. Such a document is given up as soon as the clauses asked so far,
/// and the bounds of the others, do not reach a place. Places that also want the documents that
/// take none are told when the first is given up ([`FirstPlaces::skips`]).
///
/// Unlike [Block-WAND](crate::query::Weight::for_each_pruning), the scores are summed in the order
/// of the clauses, equal scores are left to the places to order, and a clause is anything with a
/// bound. No block maxima are used: they are exact only for the statistics of their own segment.
pub struct PrunedScan {
    query: Box<dyn Scorer>,
    clauses: Vec<Box<dyn ScoreClause>>,
    /// The first clauses, this many, count only for the documents of this scorer.
    gate: Option<(Box<dyn Scorer>, usize)>,
    /// Per clause.
    bounds: Vec<TieredScore>,
    /// The clauses that hold all documents, and what they add.
    constant: Vec<(usize, TieredScore)>,
    /// The others, the costliest first, and each one's place there.
    by_cost: Vec<usize>,
    cost_place: Vec<Option<usize>>,
    /// Per place in `by_cost`: the cost of the clauses from there on.
    cost_from: Vec<u64>,
    /// The query's cost.
    query_cost: u64,
    /// The clauses in the order a document is asked for them: those not slow, then the slow ones,
    /// the highest bound first.
    quick: Vec<usize>,
    slow: Vec<usize>,
    /// Per clause: what it adds to the current document, or its bound until it is asked.
    scores: Vec<TieredScore>,
    /// Documents passed since the last look at the places.
    steps: u32,
}

fn seek(scorer: &mut dyn Scorer, target: DocId) -> DocId {
    if scorer.doc() < target {
        scorer.seek(target)
    } else {
        scorer.doc()
    }
}

/// Tells `places`, once, that documents are passed over.
fn skip(places: &mut dyn FirstPlaces, skips: &mut bool) {
    if !*skips {
        *skips = true;
        places.skips();
    }
}

impl PrunedScan {
    /// Scans for the documents of `query`, each scored by the sum of `clauses`.
    pub fn new(query: Box<dyn Scorer>, clauses: Vec<Box<dyn ScoreClause>>) -> PrunedScan {
        let bounds: Vec<TieredScore> = clauses
            .iter()
            .map(|clause| {
                let bound = clause.bound();
                TieredScore {
                    tier: bound.tier.max(0.0),
                    rest: bound.rest.max(0.0),
                }
            })
            .collect();
        let costs: Vec<u64> = clauses.iter().map(|clause| clause.cost()).collect();
        let (constant, mut asked): (Vec<usize>, Vec<usize>) =
            (0..clauses.len()).partition(|&clause| clauses[clause].holds_all());
        let constant = constant
            .into_iter()
            .map(|clause| (clause, clauses[clause].bound()))
            .collect();
        let mut by_cost = asked.clone();
        by_cost.sort_by_key(|&clause| std::cmp::Reverse(costs[clause]));
        let mut cost_place = vec![None; clauses.len()];
        for (place, &clause) in by_cost.iter().enumerate() {
            cost_place[clause] = Some(place);
        }
        let mut cost_from: Vec<u64> = by_cost.iter().map(|&clause| costs[clause]).collect();
        for place in (1..cost_from.len()).rev() {
            cost_from[place - 1] = cost_from[place - 1].saturating_add(cost_from[place]);
        }
        asked.sort_by(|&left, &right| {
            let (a, b) = (bounds[left], bounds[right]);
            b.tier
                .total_cmp(&a.tier)
                .then(b.rest.total_cmp(&a.rest))
                .then(costs[left].cmp(&costs[right]))
        });
        let (slow, quick) = asked
            .into_iter()
            .partition(|&clause| clauses[clause].is_slow());
        PrunedScan {
            query_cost: query.cost(),
            query,
            gate: None,
            scores: bounds.clone(),
            bounds,
            constant,
            by_cost,
            cost_place,
            cost_from,
            quick,
            slow,
            clauses,
            steps: 0,
        }
    }

    /// The first `clauses` clauses count only for the documents of `gate` (a query with
    /// alternatives, each scored by clauses of its own).
    pub fn with_gate(mut self, gate: Box<dyn Scorer>, clauses: usize) -> PrunedScan {
        debug_assert!(clauses <= self.clauses.len());
        self.gate = Some((gate, clauses));
        self
    }

    /// About how many documents a scan of the segment looks at, by what the places need from `doc`
    /// on: those of the query, or of the clauses that lead to its candidates.
    pub fn cost(&self, doc: DocId, places: &dyn FirstPlaces) -> u64 {
        match self.candidates(doc, places) {
            Candidates::None => 0,
            Candidates::All | Candidates::Matching => self.query_cost,
            Candidates::Without(costliest) => self.cost_from[costliest],
        }
    }

    /// Offers `places` every document of `range` that can take one. A scan runs over several ranges
    /// in ascending order.
    ///
    /// Returns the first document that may still take a place: before the end of `range` only when
    /// the places stopped the scan (it goes on from there), [`TERMINATED`] when there is none.
    pub fn run(&mut self, range: Range<DocId>, places: &mut dyn FirstPlaces) -> DocId {
        let mut doc = range.start;
        let mut skips = false;
        let mut candidates = self.lead(doc, places, &mut skips);
        while doc < range.end {
            self.steps += 1;
            if self.steps >= STEPS_PER_LOOK {
                self.steps = 0;
                if places.is_stopped() {
                    return doc;
                }
                candidates = self.lead(doc, places, &mut skips);
            }
            doc = match candidates {
                Candidates::None => return TERMINATED,
                Candidates::All | Candidates::Matching => seek(self.query.as_mut(), doc),
                Candidates::Without(costliest) => self.by_cost[costliest..]
                    .iter()
                    .map(|&clause| self.clauses[clause].seek(doc))
                    .min()
                    .unwrap_or(TERMINATED),
            };
            if doc >= range.end {
                return doc;
            }
            let gated = self.enter(doc);
            if !self.ask(doc, gated, false, skips, places) {
                skip(places, &mut skips);
                doc += 1;
                continue;
            }
            let matching = seek(self.query.as_mut(), doc);
            if matching != doc {
                doc = matching;
                continue;
            }
            if places.keeps(doc) {
                if !self.ask(doc, gated, true, skips, places) {
                    skip(places, &mut skips);
                } else if places.offer(doc, TieredScore::sum(self.scores.iter().copied())) {
                    candidates = self.lead(doc + 1, places, &mut skips);
                }
            }
            doc += 1;
        }
        doc
    }

    /// [`candidates`](Self::candidates), for a scan that goes by them.
    fn lead(&self, doc: DocId, places: &mut dyn FirstPlaces, skips: &mut bool) -> Candidates {
        let candidates = self.candidates(doc, places);
        match candidates {
            Candidates::None if !*skips => places.ends(doc),
            Candidates::Without(_) => skip(places, skips),
            Candidates::None | Candidates::All | Candidates::Matching => {}
        }
        candidates
    }

    /// Which documents from `doc` on can take a place.
    fn candidates(&self, doc: DocId, places: &dyn FirstPlaces) -> Candidates {
        let reaches = |costliest: usize| {
            let bounds = self.bounds.iter().zip(&self.cost_place);
            let bounds = bounds.filter(|(_, place)| place.is_none_or(|place| place < costliest));
            places.admits(doc, TieredScore::sum(bounds.map(|(bound, _)| *bound)))
        };
        if reaches(0) {
            return Candidates::All;
        }
        // the most clauses that do not reach a place (one more clause never lowers their bound)
        let (mut short, mut end) = (0, self.by_cost.len() + 1);
        while short + 1 < end {
            let middle = short + (end - short) / 2;
            if reaches(middle) {
                end = middle;
            } else {
                short = middle;
            }
        }
        match self.cost_from.get(short) {
            None => Candidates::None,
            Some(&cost) if self.query_cost <= cost => Candidates::Matching,
            Some(_) => Candidates::Without(short),
        }
    }

    /// Sets `scores` to the bounds of the clauses that count for `doc`. Returns how many of the
    /// first clauses do not.
    fn enter(&mut self, doc: DocId) -> usize {
        self.scores.copy_from_slice(&self.bounds);
        for &(clause, score) in &self.constant {
            self.scores[clause] = score;
        }
        let Some((gate, clauses)) = &mut self.gate else {
            return 0;
        };
        if seek(gate.as_mut(), doc) == doc {
            return 0;
        }
        self.scores[..*clauses].fill(TieredScore::default());
        *clauses
    }

    /// Asks the slow clauses, or the others, for their scores of `doc` (the first `gated` do not
    /// count). False as soon as it can't take a place; as long as nothing was passed over
    /// (`skips`), only when that spares a clause.
    fn ask(
        &mut self,
        doc: DocId,
        gated: usize,
        slow: bool,
        skips: bool,
        places: &dyn FirstPlaces,
    ) -> bool {
        let asked = if slow { &self.slow } else { &self.quick };
        let is_last_stage = slow || self.slow.is_empty();
        let open = places.is_open();
        for (at, &clause) in asked.iter().enumerate() {
            if clause >= gated {
                self.scores[clause] = self.clauses[clause].score(doc);
            }
            // (after 1, 2, 4, ... clauses: each look adds up all of them)
            let is_last = at + 1 == asked.len();
            if open || (is_last && is_last_stage && !skips) {
                continue;
            }
            if (at + 1).is_power_of_two() || is_last {
                let bound = TieredScore::sum(self.scores.iter().copied());
                if !places.admits(doc, bound) {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::Arc;

    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;
    use crate::query::{ConstScorer, VecDocSet};

    struct ListClause {
        docs: Vec<(DocId, TieredScore)>,
        at: usize,
        bound: TieredScore,
        slow: bool,
        holds_all: bool,
        /// How many documents it was asked for a score.
        asked: Arc<AtomicUsize>,
    }

    impl ListClause {
        fn new(docs: Vec<(DocId, TieredScore)>) -> ListClause {
            let highest = |part: fn(&TieredScore) -> Score| {
                let parts = docs.iter().map(|(_, score)| part(score));
                parts.fold(Score::NEG_INFINITY, Score::max)
            };
            ListClause {
                bound: score(highest(|score| score.tier), highest(|score| score.rest)),
                docs,
                at: 0,
                slow: false,
                holds_all: false,
                asked: Arc::default(),
            }
        }
    }

    impl ScoreClause for ListClause {
        fn cost(&self) -> u64 {
            self.docs.len() as u64
        }
        fn bound(&self) -> TieredScore {
            self.bound
        }
        fn seek(&mut self, target: DocId) -> DocId {
            while self.docs.get(self.at).is_some_and(|&(doc, _)| doc < target) {
                self.at += 1;
            }
            self.docs.get(self.at).map_or(TERMINATED, |&(doc, _)| doc)
        }
        fn score(&mut self, doc: DocId) -> TieredScore {
            self.asked.fetch_add(1, AtomicOrdering::Relaxed);
            if self.seek(doc) == doc {
                self.docs[self.at].1
            } else {
                TieredScore::default()
            }
        }
        fn is_slow(&self) -> bool {
            self.slow
        }
        fn holds_all(&self) -> bool {
            self.holds_all
        }
    }

    /// The best `size` documents, equal scores in the order of the documents.
    struct Best {
        size: usize,
        places: Vec<(DocId, TieredScore)>,
        dropped: Option<DocId>,
        looked_at: usize,
    }

    fn order(left: &(DocId, TieredScore), right: &(DocId, TieredScore)) -> Ordering {
        let (a, b) = (left.1, right.1);
        b.tier
            .total_cmp(&a.tier)
            .then(b.rest.total_cmp(&a.rest))
            .then(left.0.cmp(&right.0))
    }

    impl Best {
        fn new(size: usize, dropped: Option<DocId>) -> Best {
            Best {
                size,
                places: Vec::new(),
                dropped,
                looked_at: 0,
            }
        }
    }

    impl FirstPlaces for Best {
        fn admits(&self, doc: DocId, bound: TieredScore) -> bool {
            self.places.len() < self.size
                || order(&(doc, bound), self.places.last().unwrap()) == Ordering::Less
        }
        fn keeps(&mut self, doc: DocId) -> bool {
            self.looked_at += 1;
            self.dropped.is_none_or(|every| doc % every != 0)
        }
        fn offer(&mut self, doc: DocId, score: TieredScore) -> bool {
            let place = (doc, score);
            let at = self
                .places
                .partition_point(|other| order(other, &place) == Ordering::Less);
            self.places.insert(at, place);
            self.places.truncate(self.size);
            self.places.len() == self.size
        }
    }

    fn score(tier: Score, rest: Score) -> TieredScore {
        TieredScore { tier, rest }
    }

    fn scorer(docs: Vec<DocId>) -> Box<dyn Scorer> {
        Box::new(ConstScorer::new(VecDocSet::from(docs), 1.0))
    }

    /// The scan ends where the last place scores the most there is, and says so.
    #[test]
    fn tells_where_no_document_can_take_a_place() {
        struct Ending(Best, Option<DocId>, bool);
        impl FirstPlaces for Ending {
            fn admits(&self, doc: DocId, bound: TieredScore) -> bool {
                self.0.admits(doc, bound)
            }
            fn keeps(&mut self, doc: DocId) -> bool {
                self.0.keeps(doc)
            }
            fn offer(&mut self, doc: DocId, score: TieredScore) -> bool {
                self.0.offer(doc, score)
            }
            fn skips(&mut self) {
                self.2 = true;
            }
            fn ends(&mut self, doc: DocId) {
                self.1.get_or_insert(doc);
            }
        }
        let max_doc = 100_000;
        let docs = (0..max_doc).map(|doc| (doc, score(1.0, 0.0))).collect();
        let clause = ListClause {
            holds_all: true,
            ..ListClause::new(docs)
        };
        let mut scan = PrunedScan::new(scorer((0..max_doc).collect()), vec![Box::new(clause)]);
        let mut places = Ending(Best::new(10, None), None, false);
        scan.run(0..max_doc, &mut places);
        let end = places.1.expect("the scan ended");
        assert!(!places.2);
        assert_eq!(places.0.looked_at, end as usize);
        assert!(end < max_doc / 2, "{end}");
    }

    #[test]
    fn finds_the_best_of_all_documents() {
        let mut random = StdRng::seed_from_u64(75);
        let tiers = [0.0, 1.0, 1.0, 30.0, 1000.0, -2.0];
        // (sums that depend on the order they are added up in)
        let rests = [0.0, 0.0, 0.1, 0.7, 3.3, 1e-7, 2.9e6, -0.3];
        for round in 0..400 {
            let max_doc: DocId = random.random_range(1..3000);
            let mut some = |one_in: u32| -> Vec<DocId> {
                (0..max_doc)
                    .filter(|_| random.random_range(0..one_in) == 0)
                    .collect()
            };
            let query = some([1, 2, 10][round % 3]);
            let gate = some(2);
            let lists: Vec<Vec<DocId>> = (0..round % 9)
                .map(|clause| match clause % 4 {
                    3 => (0..max_doc).collect(),
                    _ => some([1, 3, 20, 300][(round + clause) % 4]),
                })
                .collect();
            let clauses: Vec<Vec<(DocId, TieredScore)>> = lists
                .into_iter()
                .enumerate()
                .map(|(at, docs)| {
                    let tier = tiers[random.random_range(0..tiers.len())];
                    let same = at % 4 == 3 || random.random_bool(0.5);
                    let rest = rests[random.random_range(0..rests.len())];
                    let docs = docs.into_iter();
                    docs.map(|doc| match same {
                        true => (doc, score(tier, rest)),
                        false => (doc, score(tier, rests[random.random_range(0..rests.len())])),
                    })
                    .collect()
                })
                .collect();
            let gated = match round % 2 {
                0 => 0,
                _ => random.random_range(0..=clauses.len()),
            };
            let dropped = [None, Some(3)][round / 2 % 2];
            let size = [1, 7, 100, 5000][round / 4 % 4];
            // ranges with documents left out between them
            let cuts = [0, max_doc / 4, max_doc / 3, max_doc];
            let ranges = [cuts[0]..cuts[1], cuts[2]..cuts[3]];

            let mut expected: Vec<(DocId, TieredScore)> = query
                .iter()
                .copied()
                .filter(|doc| ranges.iter().any(|range| range.contains(doc)))
                .filter(|doc| dropped.is_none_or(|every| doc % every != 0))
                .map(|doc| {
                    let in_gate = gate.binary_search(&doc).is_ok();
                    let scores = clauses.iter().enumerate().map(|(at, docs)| {
                        let found = docs.binary_search_by_key(&doc, |&(doc, _)| doc);
                        match found {
                            Ok(place) if at >= gated || in_gate => docs[place].1,
                            _ => TieredScore::default(),
                        }
                    });
                    (doc, TieredScore::sum(scores))
                })
                .collect();
            expected.sort_by(order);
            expected.truncate(size);

            let clauses: Vec<Box<dyn ScoreClause>> = clauses
                .into_iter()
                .enumerate()
                .map(|(at, docs)| {
                    // (every fourth holds all documents, with one score)
                    Box::new(ListClause {
                        slow: at % 3 == 2,
                        holds_all: at % 4 == 3,
                        ..ListClause::new(docs)
                    }) as Box<dyn ScoreClause>
                })
                .collect();
            let mut scan = PrunedScan::new(scorer(query), clauses);
            if gated > 0 {
                scan = scan.with_gate(scorer(gate), gated);
            }
            let mut best = Best::new(size, dropped);
            for range in ranges {
                scan.run(range, &mut best);
            }
            let bits = |places: &[(DocId, TieredScore)]| -> Vec<(DocId, u32, u32)> {
                let bits = |&(doc, score): &(DocId, TieredScore)| {
                    (doc, score.tier.to_bits(), score.rest.to_bits())
                };
                places.iter().map(bits).collect()
            };
            assert_eq!(bits(&best.places), bits(&expected), "round {round}");
        }
    }

    /// Every document offered until the scan passes one over.
    struct Recording {
        best: Best,
        offered: Vec<(DocId, TieredScore)>,
        skips: bool,
    }

    impl FirstPlaces for Recording {
        fn admits(&self, doc: DocId, bound: TieredScore) -> bool {
            self.best.admits(doc, bound)
        }
        fn keeps(&mut self, doc: DocId) -> bool {
            self.best.keeps(doc)
        }
        fn offer(&mut self, doc: DocId, score: TieredScore) -> bool {
            if !self.skips {
                self.offered.push((doc, score));
            }
            self.best.offer(doc, score)
        }
        fn skips(&mut self) {
            self.skips = true;
        }
    }

    #[test]
    fn offers_every_document_until_it_skips() {
        let scan = |score_of: fn(DocId) -> Score, bound: Score, slow: bool| {
            let docs = (0..5000).map(|doc| (doc, score(0.0, score_of(doc))));
            let clause = ListClause {
                bound: score(0.0, bound),
                slow,
                ..ListClause::new(docs.collect())
            };
            let mut places = Recording {
                best: Best::new(5, Some(7)),
                offered: Vec::new(),
                skips: false,
            };
            let mut scan = PrunedScan::new(scorer((0..5000).collect()), vec![Box::new(clause)]);
            for range in [0..2000, 2000..5000] {
                // (told again in every range)
                places.skips = false;
                scan.run(range, &mut places);
            }
            places
        };
        let falling: fn(DocId) -> Score = |doc| 1.0 / (doc + 1) as Score;
        for slow in [false, true] {
            // far below the bound: each may take a place until it is scored
            let places = scan(falling, 10.0, slow);
            assert!(!places.skips);
            let kept = (0..5000).filter(|doc| doc % 7 != 0);
            let kept: Vec<_> = kept.map(|doc| (doc, score(0.0, falling(doc)))).collect();
            assert_eq!(places.offered, kept);
            assert_eq!(places.best.places, kept[..5]);
            // the first five take the places, and no other can
            let places = scan(|_| 1.0, 1.0, slow);
            assert!(places.skips);
            assert_eq!(places.offered.len(), 5);
        }
    }

    /// Places that stop the scan at every look.
    struct Halting(Best);

    impl FirstPlaces for Halting {
        fn admits(&self, doc: DocId, bound: TieredScore) -> bool {
            self.0.admits(doc, bound)
        }
        fn keeps(&mut self, doc: DocId) -> bool {
            self.0.keeps(doc)
        }
        fn offer(&mut self, doc: DocId, score: TieredScore) -> bool {
            self.0.offer(doc, score)
        }
        fn is_stopped(&self) -> bool {
            true
        }
    }

    #[test]
    fn goes_on_where_it_was_stopped() {
        let docs = || (0..10_000).map(|doc| (doc, score((doc * 7919 % 10_007) as Score, 0.0)));
        let scan = || {
            let clause = Box::new(ListClause::new(docs().collect()));
            PrunedScan::new(scorer((0..10_000).collect()), vec![clause])
        };
        let mut whole = Best::new(50, None);
        assert!(scan().run(0..10_000, &mut whole) >= 10_000);
        let (mut halting, mut scan) = (Halting(Best::new(50, None)), scan());
        let (mut doc, mut stops) = (0, 0);
        loop {
            doc = scan.run(doc..10_000, &mut halting);
            if doc >= 10_000 {
                break;
            }
            stops += 1;
        }
        assert!(stops > 1);
        assert_eq!(halting.0.places, whole.places);
    }

    #[test]
    fn looks_only_at_documents_that_can_take_a_place() {
        let all = || scorer((0..100_000).collect());
        let clause = |every: usize, tier: Score| -> Box<dyn ScoreClause> {
            let docs = (0..100_000).step_by(every);
            Box::new(ListClause::new(
                docs.map(|doc| (doc, score(tier, 0.0))).collect(),
            ))
        };
        let looked_at = |clauses| {
            let mut best = Best::new(10, None);
            PrunedScan::new(all(), clauses).run(0..100_000, &mut best);
            assert_eq!(best.places.len(), 10);
            best.looked_at
        };
        // no score, or the same for all: the first documents
        assert_eq!(looked_at(Vec::new()), 10);
        assert_eq!(looked_at(vec![clause(1, 1.0)]), 10);
        // a clause of one document in 1000: its documents alone, until they fill the places
        assert_eq!(looked_at(vec![clause(1, 1.0), clause(1000, 100.0)]), 19);
        // the two clauses that matter meet in one document in 2000
        let clauses = vec![clause(1, 1.0), clause(1000, 100.0), clause(80, 10.0)];
        assert!(looked_at(clauses) < 60);
    }

    #[test]
    fn the_rarer_of_the_query_and_the_clauses_leads() {
        // a clause of `every` document that scores 1, and 2 once at the start, where the query has
        // no document: every other one of its documents seems to reach a place until it is asked
        let asked = |query: usize, every: usize| {
            let docs = (1..100_000).step_by(every);
            let docs = docs.map(|doc| (doc, score(if doc == 1 { 2.0 } else { 1.0 }, 0.0)));
            let clause = ListClause::new(docs.collect());
            let asked = clause.asked.clone();
            let query = (0..100_000).step_by(query).collect();
            let mut scan = PrunedScan::new(scorer(query), vec![Box::new(clause)]);
            let mut best = Best::new(10, None);
            scan.run(0..100_000, &mut best);
            assert_eq!(best.places.len(), 10);
            let cost = scan.cost(0, &best);
            (asked.load(AtomicOrdering::Relaxed), cost)
        };
        // a query of 100 documents, a clause of all: each document of the query
        assert_eq!(asked(1000, 1), (100, 100));
        // a query of all documents, a clause of 100: the first 10 of the query, then the clause's
        let (looked_at, cost) = asked(1, 1000);
        assert_eq!(cost, 100);
        assert!(looked_at <= 10 + 100, "{looked_at}");
    }
}
