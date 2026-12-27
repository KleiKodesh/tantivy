use std::sync::{Arc, Mutex, Weak};

use crate::index::SegmentId;
use crate::query::TermLists;

/// What a [`Weight`](super::Weight) opened in each segment, for the segment's other scorers (a
/// count or a parallel collection builds one per doc range). Lives as long as the weight, i.e. one
/// search: nothing is kept between searches.
pub(crate) struct SegmentMemo<T>(Mutex<Vec<(SegmentId, T)>>);

impl<T> Default for SegmentMemo<T> {
    fn default() -> SegmentMemo<T> {
        SegmentMemo(Mutex::default())
    }
}

impl<T: Clone> SegmentMemo<T> {
    /// What `open` gave for this segment the first time (`T` is cheap to clone, e.g. an `Arc`).
    ///
    /// `open` runs outside the lock: it may run rayon work, and a thread blocked on the lock could
    /// run a stolen job that asks it. Scorers built at the same moment may each open, with the
    /// same result; the first stored is kept.
    pub(crate) fn get_or_open<E>(
        &self,
        segment: SegmentId,
        open: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        let known = |all: &[(SegmentId, T)]| {
            let found = all.iter().find(|(id, _)| *id == segment);
            found.map(|(_, opened)| opened.clone())
        };
        let lock = || self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(opened) = known(&lock()) {
            return Ok(opened);
        }
        let opened = open()?;
        let mut all = lock();
        if let Some(first) = known(&all) {
            return Ok(first);
        }
        all.push((segment, opened.clone()));
        Ok(opened)
    }

    /// Forgets every segment.
    pub(crate) fn clear(&mut self) {
        self.0.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// The posting lists a [`Weight`](super::Weight) reads in a segment (one [`TermLists`] per word),
/// for the scorers open on it at the same time: a parallel collection has one per doc range. The
/// scorers hold the lists, not the weight: with the last scorer of a segment its lists are freed.
#[derive(Default)]
pub struct SharedTermLists(Mutex<Vec<(SegmentId, Vec<Weak<TermLists>>)>>);

impl SharedTermLists {
    /// The lists an open scorer of the segment holds, else what `open` gives (None: a word has no
    /// term there). `open` runs outside the lock, as in `SegmentMemo::get_or_open`.
    pub fn get_or_open<E>(
        &self,
        segment: SegmentId,
        open: impl FnOnce() -> Result<Option<Vec<TermLists>>, E>,
    ) -> Result<Option<Vec<Arc<TermLists>>>, E> {
        let held = |all: &[(SegmentId, Vec<Weak<TermLists>>)]| -> Option<Vec<Arc<TermLists>>> {
            let (_, lists) = all.iter().find(|(id, _)| *id == segment)?;
            lists.iter().map(Weak::upgrade).collect()
        };
        let lock = || self.0.lock().unwrap_or_else(|e| e.into_inner());
        let known = held(&lock());
        if known.is_some() {
            return Ok(known);
        }
        let Some(opened) = open()? else {
            return Ok(None);
        };
        let opened: Vec<Arc<TermLists>> = opened.into_iter().map(Arc::new).collect();
        let mut all = lock();
        let first = held(&all);
        if first.is_some() {
            return Ok(first);
        }
        all.retain(|(id, _)| *id != segment);
        all.push((segment, opened.iter().map(Arc::downgrade).collect()));
        Ok(Some(opened))
    }
}
