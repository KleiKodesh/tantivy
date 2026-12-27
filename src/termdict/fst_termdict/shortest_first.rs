//! Shortest-first automaton walk over the term FST.
//!
//! A normal automaton stream visits matches in byte (alphabetical) order, so
//! capping an expansion means walking all of it first. This walk goes
//! breadth-first by term length in characters: every match of length L is
//! produced before any of length L+1, and the caller stops asking for levels
//! as soon as its cap is reached. The long tail of a broad expansion (e.g.
//! `*כי*`) is then never visited: the walk cost is bounded by the cap, not
//! by the expansion. The nodes of a level are looked for when it is asked,
//! not when the one before it is read. A level of many nodes is split over
//! the current rayon pool; what it gives does not depend on that.
//!
//! Length counts UTF-8 characters. The caller may declare characters as
//! zero-width ([`ZeroWidthChars`]): an intra-word mark the tokenizer keeps
//! (an apostrophe, a quote, a combining accent or vowel point) then does not
//! push a term to a later level.
//!
//! The caller may also class the terms by how they begin ([`ClassOf`]) and
//! leave out what is left of a class once it has enough of it.

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;
use tantivy_fst::raw::{CompiledAddr, Fst};
use tantivy_fst::Automaton;

use crate::directory::OwnedBytes;
use crate::termdict::{ClassOf, TermOrdinal, ZeroWidthChars};

/// From this many nodes on, a level's successors are looked for on the
/// current rayon pool. (The crate's tests split from 2 on.)
const PARALLEL_NODES: usize = if cfg!(test) { 2 } else { 4096 };

/// See [`nodes_walked`].
static NODES_WALKED: AtomicU64 = AtomicU64::new(0);

/// The nodes (each a beginning of a term, whole characters) the shortest-first
/// walks came to so far in this process.
pub(crate) fn nodes_walked() -> u64 {
    NODES_WALKED.load(Ordering::Relaxed)
}

/// The step before a term's first character.
const START: u32 = u32::MAX;

/// A character on the way to a node, and the step before it.
struct Step {
    before: u32,
    bytes: [u8; 4],
    len: u8,
}

/// A node the walk came to.
struct Entry<S> {
    addr: CompiledAddr,
    ord: u64,
    state: S,
    /// The last step to it.
    step: u32,
    /// Its class, and whether every term from here on is of it too.
    class: (u32, bool),
}

/// A matching term.
pub(crate) struct Match {
    pub key: Vec<u8>,
    pub ord: TermOrdinal,
    pub class: u32,
}

/// What one thread found of a level.
struct Part<S> {
    /// The number of the first of `steps`: those before are the walk's.
    first: u32,
    steps: Vec<Step>,
    entries: Vec<Entry<S>>,
    matches: Vec<Match>,
}

impl<S> Part<S> {
    fn new(first: usize) -> Part<S> {
        Part {
            first: first as u32,
            steps: Vec::new(),
            entries: Vec::new(),
            matches: Vec::new(),
        }
    }
}

/// Goes from node to node. (Without the walk's nodes: threads share it, not
/// the automaton's states.)
struct Walker<'w, A> {
    fst: &'w Fst<OwnedBytes>,
    automaton: &'w A,
    zero_width: ZeroWidthChars,
    /// The first bytes of the zero-width characters of several bytes.
    zero_width_leads: [u64; 4],
    class_of: Option<&'w ClassOf>,
    steps: &'w [Step],
}

/// A character read in part: where the walk stands in it.
struct Character<S> {
    addr: CompiledAddr,
    ord: u64,
    state: S,
    bytes: [u8; 4],
    read: usize,
    len: usize,
}

impl<A> Walker<'_, A>
where
    A: Automaton,
    A::State: Clone,
{
    /// Adds to `to` the nodes one character after `entry`: a zero-width one,
    /// or one that counts.
    fn follow(
        &self,
        entry: &Entry<A::State>,
        zero_width: bool,
        part: &mut Part<A::State>,
        to: &mut Vec<Entry<A::State>>,
    ) {
        let node = self.fst.node(entry.addr);
        for t in node.transitions() {
            let lead = t.inp;
            let len = match lead {
                0xC0..=0xDF => 2,
                0xE0..=0xEF => 3,
                0xF0..=0xF7 => 4,
                _ => 1, // a stray continuation byte: a character of its own
            };
            let is_other = if len == 1 {
                self.zero_width.contains_byte(lead) != zero_width
            } else {
                let is_lead = self.zero_width_leads[usize::from(lead >> 6)] >> (lead & 63) & 1 == 1;
                zero_width && !is_lead
            };
            if is_other {
                continue;
            }
            let state = self.automaton.accept(&entry.state, lead);
            if !self.automaton.can_match(&state) {
                continue;
            }
            let character = Character {
                addr: t.addr,
                ord: entry.ord + t.out.value(),
                state,
                bytes: [lead, 0, 0, 0],
                read: 1,
                len,
            };
            self.complete(entry, character, zero_width, part, to);
        }
    }

    /// Reads the bytes left of `character`.
    fn complete(
        &self,
        entry: &Entry<A::State>,
        character: Character<A::State>,
        zero_width: bool,
        part: &mut Part<A::State>,
        to: &mut Vec<Entry<A::State>>,
    ) {
        let Character {
            addr,
            ord,
            state,
            mut bytes,
            read,
            len,
        } = character;
        if read == len {
            let step = part.first + part.steps.len() as u32;
            part.steps.push(Step {
                before: entry.step,
                bytes,
                len: len as u8,
            });
            let class = match self.class_of {
                Some(class_of) if !entry.class.1 => class_of(&self.key(part, step)),
                _ => entry.class,
            };
            to.push(Entry {
                addr,
                ord,
                state,
                step,
                class,
            });
            return;
        }
        let node = self.fst.node(addr);
        for t in node.transitions() {
            if t.inp & 0xC0 != 0x80 {
                continue;
            }
            bytes[read] = t.inp;
            let is_last = read + 1 == len;
            if is_last && self.zero_width.ends_with_zero_width(&bytes[..len], len) != zero_width {
                continue;
            }
            let state = self.automaton.accept(&state, t.inp);
            if !self.automaton.can_match(&state) {
                continue;
            }
            let character = Character {
                addr: t.addr,
                ord: ord + t.out.value(),
                state,
                bytes,
                read: read + 1,
                len,
            };
            self.complete(entry, character, zero_width, part, to);
        }
    }

    /// The bytes up to `step`.
    fn key(&self, part: &Part<A::State>, mut step: u32) -> Vec<u8> {
        let mut steps = Vec::new();
        while step != START {
            let found = match step.checked_sub(part.first) {
                Some(own) => &part.steps[own as usize],
                None => &self.steps[step as usize],
            };
            steps.push(found);
            step = found.before;
        }
        let mut key = Vec::with_capacity(2 * steps.len());
        for step in steps.iter().rev() {
            key.extend_from_slice(&step.bytes[..usize::from(step.len)]);
        }
        key
    }

    /// Takes `entry` and the nodes zero-width characters lead to from it.
    fn visit(&self, entry: Entry<A::State>, part: &mut Part<A::State>) {
        let mut open = vec![entry];
        while let Some(entry) = open.pop() {
            let node = self.fst.node(entry.addr);
            if node.is_final() && self.automaton.is_match(&entry.state) {
                part.matches.push(Match {
                    key: self.key(part, entry.step),
                    ord: entry.ord + node.final_output().value(),
                    class: entry.class.0,
                });
            }
            self.follow(&entry, true, part, &mut open);
            part.entries.push(entry);
        }
    }

    /// The level after the nodes `from`.
    fn after(&self, from: Vec<Entry<A::State>>) -> Part<A::State> {
        let mut part = Part::new(self.steps.len());
        let mut next = Vec::new();
        for entry in from {
            self.follow(&entry, false, &mut part, &mut next);
            for entry in next.drain(..) {
                self.visit(entry, &mut part);
            }
        }
        part
    }

    /// Whether a term matches from the node `addr` on: searches depth first,
    /// up to the first.
    fn finds_a_match(&self, addr: CompiledAddr, state: A::State) -> bool {
        let mut open = vec![(addr, state)];
        while let Some((addr, state)) = open.pop() {
            let node = self.fst.node(addr);
            if node.is_final() && self.automaton.is_match(&state) {
                return true;
            }
            for t in node.transitions() {
                let next = self.automaton.accept(&state, t.inp);
                if self.automaton.can_match(&next) {
                    open.push((t.addr, next));
                }
            }
        }
        false
    }
}

/// Walks the automaton's matches length by length, shortest first.
pub(crate) struct ShortestFirstWalk<'a, A: Automaton> {
    fst: &'a Fst<OwnedBytes>,
    automaton: &'a A,
    zero_width: ZeroWidthChars,
    zero_width_leads: [u64; 4],
    class_of: Option<&'a ClassOf>,
    /// Every character read, those of the nodes left behind too.
    steps: Vec<Step>,
    /// The dictionary's first node, until the walk starts there.
    root: Option<Entry<A::State>>,
    /// The nodes of the last level.
    level: Vec<Entry<A::State>>,
}

impl<'a, A> ShortestFirstWalk<'a, A>
where
    A: Automaton + Sync,
    A::State: Clone + Send,
{
    pub(crate) fn new(
        fst: &'a Fst<OwnedBytes>,
        automaton: &'a A,
        zero_width: ZeroWidthChars,
        class_of: Option<&'a ClassOf>,
    ) -> Self {
        let state = automaton.start();
        let root = automaton.can_match(&state).then(|| Entry {
            addr: fst.root().addr(),
            ord: 0,
            state,
            step: START,
            class: class_of.map_or((0, true), |class_of| class_of(&[])),
        });
        ShortestFirstWalk {
            fst,
            automaton,
            zero_width,
            zero_width_leads: zero_width.multibyte_leads(),
            class_of,
            steps: Vec::new(),
            root,
            level: Vec::new(),
        }
    }

    fn walker(&self) -> Walker<'_, A> {
        Walker {
            fst: self.fst,
            automaton: self.automaton,
            zero_width: self.zero_width,
            zero_width_leads: self.zero_width_leads,
            class_of: self.class_of,
            steps: &self.steps,
        }
    }

    /// The matches one character longer than the last ones (the first time:
    /// without a character), in byte order; None when the walk is over.
    pub(crate) fn step(&mut self) -> Option<Vec<Match>> {
        let from = std::mem::take(&mut self.level);
        let root = self.root.take();
        if from.is_empty() && root.is_none() {
            return None;
        }
        let walker = self.walker();
        let parts = if let Some(root) = root {
            let mut part = Part::new(0);
            walker.visit(root, &mut part);
            vec![part]
        } else if from.len() >= PARALLEL_NODES
            && rayon::current_thread_index().is_some()
            && rayon::current_num_threads() > 1
        {
            chunks(from, rayon::current_num_threads() * 4)
                .into_par_iter()
                .with_max_len(1)
                .map(|from| walker.after(from))
                .collect()
        } else {
            vec![walker.after(from)]
        };
        let mut matches = Vec::new();
        for part in parts {
            // a part numbers its steps from the walk's last on
            let moved = self.steps.len() as u32 - part.first;
            let place = |step: u32| match step == START || step < part.first {
                true => step,
                false => step + moved,
            };
            self.steps.extend(part.steps.into_iter().map(|step| Step {
                before: place(step.before),
                ..step
            }));
            self.level
                .extend(part.entries.into_iter().map(|entry| Entry {
                    step: place(entry.step),
                    ..entry
                }));
            matches.extend(part.matches);
        }
        // (a step's number is 32 bits; 12 bytes each, so 4 billion are 48 GB)
        debug_assert!(self.steps.len() < START as usize);
        NODES_WALKED.fetch_add(self.level.len() as u64, Ordering::Relaxed);
        matches.sort_unstable_by_key(|found| found.ord);
        Some(matches)
    }

    /// How many nodes the next level goes on from.
    pub(crate) fn width(&self) -> usize {
        self.level.len()
    }

    /// Whether a term not yet given matches, of `class` or a later one (0:
    /// any): a depth-first search that stops at the first. The walk is not
    /// moved on.
    pub(crate) fn has_more(&self, class: u32) -> bool {
        let walker = self.walker();
        if let Some(root) = &self.root {
            return walker.finds_a_match(root.addr, root.state.clone());
        }
        let mut part = Part::new(self.steps.len());
        let mut next = Vec::new();
        self.level
            .iter()
            .rev()
            .filter(|entry| is_from(entry, class))
            .any(|entry| {
                part.steps.clear();
                walker.follow(entry, false, &mut part, &mut next);
                next.drain(..)
                    .any(|next| walker.finds_a_match(next.addr, next.state))
            })
    }

    /// Goes on without the terms of `class` and the later ones.
    pub(crate) fn leave_out(&mut self, class: u32) {
        self.level.retain(|entry| !is_from(entry, class));
    }
}

/// Whether every term from `entry` on is of `class` or a later one.
fn is_from<S>(entry: &Entry<S>, class: u32) -> bool {
    class == 0 || (entry.class.1 && entry.class.0 >= class)
}

/// `items` in at most `parts` parts of about the same length.
fn chunks<T>(mut items: Vec<T>, parts: usize) -> Vec<Vec<T>> {
    let size = items.len().div_ceil(parts).max(1);
    let mut chunks = Vec::with_capacity(parts);
    while items.len() > size {
        chunks.push(items.split_off(items.len() - size));
    }
    chunks.push(items);
    chunks
}
