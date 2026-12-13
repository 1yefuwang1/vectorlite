//! Build-only zero-copy full-precision provider.
//!
//! The construction snapshot is already the authoritative checked input. This
//! provider owns it and serves rows by direct slice, so the build never allocates a
//! second population-sized vector store. The neighbour store remains the stock
//! `SimpleNeighborProviderAsync`, read through the public accessor traits; only the
//! vector access path is local.
//!
//! The frozen start point (`id == population`) gets its own side row. The stock
//! scalar insert calls `set_element` before any read, so the local implementation
//! only validates the caller's slice against the owned row and returns a no-op
//! guard; it never aliases or writes into the snapshot.

use diskann::{
    graph::{
        glue::{self, InsertStrategy, PruneStrategy},
        workingset, AdjacencyList,
    },
    provider::{DataProvider, DefaultContext, HasId, NoopGuard},
    utils::VectorRepr,
    ANNError, ANNResult,
};
use diskann_providers::model::graph::provider::async_::SimpleNeighborProviderAsync;
use diskann_vector::{distance::Metric, PreprocessedDistanceFunction};

use super::{mul, same_bits, BuildError, BuildResult};

/// Default full-precision accessor prefetch lookahead, matching the stock
/// `FastMemoryVectorProviderAsync`.
const PREFETCH_LOOKAHEAD: usize = 8;

pub(crate) struct OwnedProvider {
    snapshot: Vec<f32>,
    population: u32,
    dimension: usize,
    metric: Metric,
    root_vector: Vec<f32>,
    neighbors: SimpleNeighborProviderAsync,
}

impl OwnedProvider {
    pub(crate) fn new(
        snapshot: Vec<f32>,
        population: usize,
        dimension: usize,
        metric: Metric,
        max_degree: u32,
    ) -> BuildResult<Self> {
        let (population, end) = super::checked_population(population)?;
        if dimension == 0 || snapshot.len() != mul(population as usize, dimension)? {
            return Err(BuildError::InvalidInput(
                "invalid owned provider snapshot shape".into(),
            ));
        }
        let mut root_vector = super::reserved_vec::<f32>(dimension)?;
        root_vector.resize(dimension, 0.0);
        let provider = Self {
            snapshot,
            population,
            dimension,
            metric,
            root_vector,
            neighbors: SimpleNeighborProviderAsync::new(population as usize, 1, max_degree, 1.0),
        };
        debug_assert_eq!(provider.total_points(), end as usize);
        Ok(provider)
    }

    pub(crate) fn capacity(&self) -> usize {
        self.population as usize
    }

    pub(crate) fn total_points(&self) -> usize {
        self.population as usize + 1
    }

    pub(crate) fn num_start_points(&self) -> usize {
        1
    }

    pub(crate) fn starting_points(&self) -> ANNResult<Vec<u32>> {
        Ok(vec![self.population])
    }

    pub(crate) fn neighbors(&self) -> &SimpleNeighborProviderAsync {
        &self.neighbors
    }

    pub(crate) fn snapshot(&self) -> &[f32] {
        &self.snapshot
    }

    pub(crate) fn row(&self, id: u32) -> ANNResult<&[f32]> {
        self.row_checked(id).map_err(ANNError::message)
    }

    fn row_checked(&self, id: u32) -> Result<&[f32], String> {
        if id < self.population {
            let start = id as usize * self.dimension;
            Ok(&self.snapshot[start..start + self.dimension])
        } else if id == self.population {
            Ok(&self.root_vector)
        } else {
            Err("owned provider vector id is outside the checked population".into())
        }
    }

    /// Install the explicit frozen start point computed by the build. The id is
    /// always `population`; only the value is supplied here.
    pub(crate) fn set_start_point(&mut self, vector: &[f32]) -> BuildResult<()> {
        if vector.len() != self.dimension {
            return Err(BuildError::InvalidTopology(
                "owned provider start point dimension mismatch".into(),
            ));
        }
        self.root_vector.copy_from_slice(vector);
        Ok(())
    }

    /// Recover the owned snapshot and frozen vector after all native access has
    /// ended. The neighbour store is dropped with the rest of the provider.
    pub(crate) fn into_snapshot_and_root(self) -> (Vec<f32>, Vec<f32>) {
        (self.snapshot, self.root_vector)
    }

    fn prefetch_hint(&self, id: u32) {
        if let Ok(vector) = self.row(id) {
            diskann_vector::prefetch_hint_max::<16, _>(vector);
        }
    }
}

impl HasId for OwnedProvider {
    type Id = u32;
}

impl DataProvider for OwnedProvider {
    type Context = DefaultContext;
    type InternalId = u32;
    type ExternalId = u32;
    type Error = ANNError;
    type Guard = NoopGuard<u32>;

    fn to_internal_id(
        &self,
        _context: &Self::Context,
        gid: &Self::ExternalId,
    ) -> Result<Self::InternalId, Self::Error> {
        Ok(*gid)
    }

    fn to_external_id(
        &self,
        _context: &Self::Context,
        id: Self::InternalId,
    ) -> Result<Self::ExternalId, Self::Error> {
        Ok(id)
    }
}

impl diskann::provider::SetElement<&[f32]> for OwnedProvider {
    type SetError = ANNError;

    fn set_element(
        &self,
        _context: &Self::Context,
        id: &Self::ExternalId,
        element: &[f32],
    ) -> impl std::future::Future<Output = Result<Self::Guard, Self::SetError>> + Send {
        let validated = (|| {
            let expected = self.row(*id)?;
            if element.len() != self.dimension || !same_bits(element, expected) {
                return Err(ANNError::message(
                    "owned provider set_element disagrees with the checked snapshot row",
                ));
            }
            Ok(NoopGuard::new(*id))
        })();
        std::future::ready(validated)
    }
}

pub(crate) struct OwnedSearchAccessor<'a> {
    provider: &'a OwnedProvider,
    computer: <f32 as VectorRepr>::QueryDistance,
    id_buffer: AdjacencyList<u32>,
}

impl<'a> OwnedSearchAccessor<'a> {
    fn new(provider: &'a OwnedProvider, query: &'a [f32]) -> Self {
        Self {
            provider,
            computer: <f32 as VectorRepr>::query_distance(query, provider.metric),
            id_buffer: AdjacencyList::new(),
        }
    }
}

impl HasId for OwnedSearchAccessor<'_> {
    type Id = u32;
}

impl glue::SearchAccessor for OwnedSearchAccessor<'_> {
    fn starting_points(&self) -> impl std::future::Future<Output = ANNResult<Vec<u32>>> {
        std::future::ready(self.provider.starting_points())
    }

    fn num_starting_points(&self) -> impl std::future::Future<Output = ANNResult<usize>> {
        std::future::ready(Ok(self.provider.num_start_points()))
    }

    fn start_point_distances<F>(
        &mut self,
        mut f: F,
    ) -> impl std::future::Future<Output = ANNResult<()>> + Send
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        let mut invoke = move || -> ANNResult<()> {
            for id in self.provider.starting_points()? {
                let distance = self.computer.evaluate_similarity(self.provider.row(id)?);
                f(id, distance);
            }
            Ok(())
        };
        std::future::ready(invoke())
    }

    fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        mut pred: P,
        mut on_neighbors: F,
    ) -> impl std::future::Future<Output = ANNResult<()>> + Send
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        // This intentionally mirrors `FullAccessor::expand_beam` operation for
        // operation: neighbour fetch, retain(pred.eval_mut), first eight prefetches,
        // lookahead-8 rolling prefetch, then distance and callback in stored order.
        let invoke = move || -> ANNResult<()> {
            let id_buffer = &mut self.id_buffer;
            for n in ids {
                self.provider
                    .neighbors
                    .get_neighbors_sync(n as usize, id_buffer)?;
                id_buffer.retain(|i| pred.eval_mut(i));
                let len = id_buffer.len();
                for id in id_buffer.iter().take(PREFETCH_LOOKAHEAD) {
                    self.provider.prefetch_hint(*id);
                }
                for (index, id) in id_buffer.iter().enumerate() {
                    if PREFETCH_LOOKAHEAD > 0 && index + PREFETCH_LOOKAHEAD < len {
                        self.provider
                            .prefetch_hint(id_buffer[index + PREFETCH_LOOKAHEAD]);
                    }
                    let vector = self.provider.row(*id)?;
                    let distance = self.computer.evaluate_similarity(vector);
                    on_neighbors(*id, distance);
                }
            }
            Ok(())
        };
        std::future::ready(invoke())
    }
}

pub(crate) struct OwnedPruneAccessor<'a> {
    provider: &'a OwnedProvider,
    distance: <f32 as VectorRepr>::Distance,
}

impl HasId for OwnedPruneAccessor<'_> {
    type Id = u32;
}

impl glue::PruneAccessor for OwnedPruneAccessor<'_> {
    type ElementRef<'a> = &'a [f32];

    type View<'a>
        = &'a Self
    where
        Self: 'a;

    type Distance<'a>
        = &'a <f32 as VectorRepr>::Distance
    where
        Self: 'a;

    type Neighbors<'a>
        = &'a SimpleNeighborProviderAsync
    where
        Self: 'a;

    async fn fill<Itr>(&mut self, _itr: Itr) -> ANNResult<(Self::View<'_>, Self::Distance<'_>)>
    where
        Itr: ExactSizeIterator<Item = Self::Id> + Clone + Send + Sync,
    {
        Ok((self, &self.distance))
    }

    fn neighbors(&mut self) -> Self::Neighbors<'_> {
        &self.provider.neighbors
    }
}

impl workingset::View<u32> for &OwnedPruneAccessor<'_> {
    type ElementRef<'a> = &'a [f32];
    type Element<'a>
        = &'a [f32]
    where
        Self: 'a;

    fn get(&self, id: u32) -> Option<&[f32]> {
        self.provider.row_checked(id).ok()
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OwnedFullPrecision;

impl<'a> InsertStrategy<'a, OwnedProvider, &'a [f32]> for OwnedFullPrecision {
    type SearchAccessor = OwnedSearchAccessor<'a>;
    type SearchAccessorError = ANNError;
    type PruneStrategy = Self;

    fn insert_search_accessor(
        &'a self,
        provider: &'a OwnedProvider,
        _context: &'a DefaultContext,
        vector: &'a [f32],
    ) -> Result<Self::SearchAccessor, Self::SearchAccessorError> {
        Ok(OwnedSearchAccessor::new(provider, vector))
    }

    fn prune_strategy(&self) -> Self::PruneStrategy {
        *self
    }
}

impl PruneStrategy<OwnedProvider> for OwnedFullPrecision {
    type PruneAccessor<'a> = OwnedPruneAccessor<'a>;
    type PruneAccessorError = ANNError;

    fn prune_accessor<'a>(
        &'a self,
        provider: &'a OwnedProvider,
        _context: &'a DefaultContext,
        _capacity: usize,
    ) -> Result<Self::PruneAccessor<'a>, Self::PruneAccessorError> {
        Ok(OwnedPruneAccessor {
            provider,
            distance: <f32 as VectorRepr>::distance(provider.metric, Some(provider.dimension)),
        })
    }
}

// The provider is owned by the single scalar coordinator. These bounds are only
// the public `DataProvider` requirements; the neighbour store and snapshot are
// ordinary `Send + Sync` containers with no interior build aliasing.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<OwnedProvider>();
};
