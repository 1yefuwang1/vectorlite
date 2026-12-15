use super::*;
use diskann_providers::{storage::FileStorageProvider, utils::find_medoid_with_sampling};
use std::{io::Write, sync::atomic::AtomicUsize};

fn config(metric: BuildMetric, dimension: usize) -> BuildConfig {
    BuildConfig {
        dimension,
        metric,
        max_degree: 32,
        construction_l: 100,
        alpha: 1.2,
        seed: 42,
        workers: 1,
        quantization: QuantizationMode::Auto,
    }
}
fn limits() -> BuildLimits {
    BuildLimits {
        memory_budget_bytes: 512 * 1024 * 1024,
        external_reservation_bytes: 4 * 1024 * 1024,
    }
}
fn toy(metric: BuildMetric) -> CheckedSnapshot {
    CheckedSnapshot::new(3, 2, metric, vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).unwrap()
}
fn toy_output() -> OwnedTopology {
    build(
        toy(BuildMetric::L2Squared),
        config(BuildMetric::L2Squared, 2),
        limits(),
        Cancellation::default(),
    )
    .unwrap()
}

#[test]
fn initial_native_toy_api_smoke() {
    let output = toy_output();
    output.validate().unwrap();
    assert_eq!(output.root(), Some(3));
    assert_eq!(output.node_count(), 4);
    assert_eq!(output.stats().inserted_vectors, 3);
    assert_eq!(output.stats().pruned_nodes, 4);
    assert_eq!(output.stats().medoid_full_scan_vectors, 3);
    assert_eq!(output.stats().medoid_readers_closed, 0);
    assert_eq!(output.stats().native_alive_tasks_at_teardown, 0);
    assert!(output.stats().coordinator_joined);
    println!("native toy: {output:?}");
}

#[test]
fn explicit_empty_has_no_native_constructor_medoid_or_runtime() {
    for metric in [BuildMetric::L2Squared, BuildMetric::CosineNormalized] {
        let cfg = config(metric, 2);
        let input = CheckedSnapshot::new(0, 2, metric, Vec::new()).unwrap();
        let output = build_with_strategy(
            input,
            cfg,
            limits(),
            Cancellation::default(),
            FaultStrategy::new(FaultMode::Panic),
        )
        .unwrap();
        output.validate().unwrap();
        assert_eq!(output.population(), 0);
        assert_eq!(output.root(), None);
        assert_eq!(output.medoid_ordinal(), None);
        assert_eq!(output.node_count(), 0);
        assert_eq!(output.offsets(), [0]);
        assert!(output.root_vector().is_empty() && output.adjacency().is_empty());
        assert_eq!(output.stats().inserted_vectors, 0);
        assert_eq!(output.stats().medoid_readers_closed, 0);
        assert!(!output.stats().coordinator_joined);
        assert_eq!(output.admission().provider_vector_bytes, 0);
        assert_eq!(output.admission().provider_graph_bytes, 0);
        assert_eq!(output.admission().native_workspace_bytes, 0);
        assert_eq!(output.admission().runtime_and_allocator_allowance_bytes, 0);
    }
}

#[test]
fn singleton_native_medoid_root_and_signed_zero_bytes() {
    for metric in [BuildMetric::L2Squared, BuildMetric::CosineNormalized] {
        for vector in [vec![0.0, -0.0], vec![1.0, -0.0]] {
            let output = build(
                CheckedSnapshot::new(1, 2, metric, vector.clone()).unwrap(),
                config(metric, 2),
                limits(),
                Cancellation::default(),
            )
            .unwrap();
            output.validate().unwrap();
            assert_eq!(output.root(), Some(1));
            assert_eq!(output.medoid_ordinal(), Some(0));
            assert!(same_bits(output.root_vector(), &vector));
            assert_eq!(output.node_count(), 2);
            assert_eq!(output.stats().inserted_vectors, 1);
            assert_eq!(output.stats().pruned_nodes, 2);
            assert_eq!(output.stats().medoid_full_scan_vectors, 1);
            assert_eq!(output.stats().medoid_readers_closed, 0);
            assert!(output.stats().coordinator_joined);
            println!(
                "singleton {metric:?}: offsets={:?}, edges={:?}",
                output.offsets(),
                output.adjacency()
            );
        }
    }
}

#[test]
fn zero_duplicate_small_populations_repeat_native_shape_and_order() {
    for metric in [BuildMetric::L2Squared, BuildMetric::CosineNormalized] {
        for population in [2, 4, 17] {
            let data = vec![0.0; population * 2];
            let mut previous = None;
            for _ in 0..2 {
                let output = build(
                    CheckedSnapshot::new(population, 2, metric, data.clone()).unwrap(),
                    config(metric, 2),
                    limits(),
                    Cancellation::default(),
                )
                .unwrap();
                output.validate().unwrap();
                assert_eq!(output.root(), Some(population as u32));
                assert_eq!(output.medoid_ordinal(), Some(0));
                assert_eq!(output.stats().inserted_vectors as usize, population);
                assert_eq!(output.stats().extracted_nodes as usize, population + 1);
                if let Some(digest) = previous {
                    assert_eq!(digest, output.topology_digest());
                }
                previous = Some(output.topology_digest());
            }
        }
    }
}

#[test]
fn checked_input_rejects_nonfinite_dimension_population_and_norm_errors() {
    for metric in [BuildMetric::L2Squared, BuildMetric::CosineNormalized] {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            assert!(CheckedSnapshot::new(1, 1, metric, vec![value]).is_err());
        }
        assert!(CheckedSnapshot::new(1, 0, metric, vec![]).is_err());
        assert!(CheckedSnapshot::new(1, 2, metric, vec![1.0]).is_err());
        assert!(CheckedSnapshot::new(0, 2, metric, vec![0.0]).is_err());
        assert!(CheckedSnapshot::new(2, 1, metric, vec![0.0]).is_err());
    }
    assert!(CheckedSnapshot::new(1, 1, BuildMetric::L2Squared, vec![1.0e19]).is_err());
    assert!(CheckedSnapshot::new(1, 1, BuildMetric::CosineNormalized, vec![1.0e19]).is_ok());
    assert!(checked_population(u32::MAX as usize).is_err());
    assert!(checked_population(usize::MAX).is_err());
    assert_eq!(
        checked_population(u32::MAX as usize - 1).unwrap(),
        (u32::MAX - 1, u32::MAX)
    );
    // The public native start-point helper itself rejects the overflowing end;
    // never attempt the huge allocating provider constructor to observe this error.
    assert!(
        diskann_providers::model::graph::provider::async_::common::StartPoints::new(
            u32::MAX,
            NonZeroUsize::new(1).unwrap()
        )
        .is_err()
    );
}

#[test]
fn accepted_extreme_l2_values_use_real_native_medoid_and_graph() {
    let data = vec![8.0e18_f32, -8.0e18_f32, 0.0];
    let output = build(
        CheckedSnapshot::new(3, 1, BuildMetric::L2Squared, data).unwrap(),
        config(BuildMetric::L2Squared, 1),
        limits(),
        Cancellation::default(),
    )
    .unwrap();
    output.validate().unwrap();
    assert_eq!(output.medoid_ordinal(), Some(2));
    assert_eq!(output.stats().inserted_vectors, 3);
}

#[test]
fn descriptor_validation_precedes_native_allocation() {
    let mut cfg = config(BuildMetric::L2Squared, 2);
    for workers in [0, 2, usize::MAX] {
        cfg.workers = workers;
        assert!(matches!(
            admit(3, &cfg, limits()),
            Err(BuildError::InvalidConfig(_))
        ));
    }
    cfg.workers = 1;
    for alpha in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.9] {
        cfg.alpha = alpha;
        assert!(matches!(
            admit(3, &cfg, limits()),
            Err(BuildError::InvalidConfig(_))
        ));
    }
    cfg.alpha = 1.2;
    for degree in [0, 1, 10_001, usize::MAX] {
        cfg.max_degree = degree;
        assert!(admit(3, &cfg, limits()).is_err());
    }
    cfg.max_degree = 32;
    cfg.construction_l = 0;
    assert!(admit(3, &cfg, limits()).is_err());
    cfg.construction_l = u32::MAX as usize + 1;
    assert!(admit(3, &cfg, limits()).is_err());
    cfg.construction_l = 100;
    cfg.dimension = 0;
    assert!(admit(3, &cfg, limits()).is_err());
    cfg.dimension = u32::MAX as usize + 1;
    assert!(admit(3, &cfg, limits()).is_err());
}

#[test]
fn admission_accounts_alignment_native_extra_row_and_phase_members() {
    let cfg = config(BuildMetric::L2Squared, 17);
    let admission = admit(3000, &cfg, limits()).unwrap();
    let row = cfg.dimension * 4;
    assert_eq!(admission.input_bytes, 3000 * 17 * 4);
    // T5's owned provider reuses the snapshot directly; no second vector store.
    assert_eq!(admission.provider_vector_bytes, 0);
    // Native R32 default slack gives physical41, graph rows have 42 u32s,
    // padded192 bytes. DefaultProvider passes N+1 then neighbors adds another1.
    assert_eq!(
        admission.provider_graph_bytes,
        3002 * 192 + 60 + 3002 * size_of::<RwLock<()>>() + 1024
    );
    assert_eq!(admission.medoid_reader_bytes, 0);
    assert_eq!(
        admission.native_workspace_bytes,
        admission
            .insert_workspace_bytes
            .max(admission.extract_workspace_bytes)
            .max(admission.encode_workspace_bytes)
    );
    let metadata = admission.retained_upper_bytes - admission.artifact_upper_bytes;
    let stack = admission.native_coordinator_stack_bytes;
    let runtime = admission.runtime_and_allocator_allowance_bytes;
    let external = admission.external_reservation_bytes;
    let medoid = admission.input_bytes
        + admission.provider_vector_bytes
        + admission.provider_graph_bytes
        + admission.medoid_reader_bytes
        + 3 * row
        + stack
        + runtime
        + external;
    let insert = admission.input_bytes
        + admission.provider_vector_bytes
        + admission.provider_graph_bytes
        + admission.insert_workspace_bytes
        + 3 * row
        + stack
        + runtime
        + external;
    let extract = admission.input_bytes
        + admission.provider_vector_bytes
        + admission.provider_graph_bytes
        + metadata
        + admission.extract_workspace_bytes
        + row
        + stack
        + runtime
        + external;
    let encode = admission.input_bytes
        + admission.retained_upper_bytes
        + admission.encode_workspace_bytes
        + stack
        + runtime
        + external;
    let handoff = admission.retained_upper_bytes + runtime + external;
    assert_eq!(
        admission.peak_estimate_bytes,
        [
            admission.input_bytes,
            medoid,
            insert,
            extract,
            encode,
            handoff
        ]
        .into_iter()
        .max()
        .unwrap()
    );
    assert!(admission.peak_estimate_bytes > admission.retained_upper_bytes);
    let mut low = limits();
    low.memory_budget_bytes = admission.peak_estimate_bytes - 1;
    assert!(matches!(admit(3000, &cfg, low), Err(BuildError::Limit(_))));
    low.memory_budget_bytes = admission.peak_estimate_bytes;
    assert_eq!(admit(3000, &cfg, low).unwrap(), admission);
    low.external_reservation_bytes += 1;
    assert!(admit(3000, &cfg, low).is_err());
    low.memory_budget_bytes = 0;
    assert!(admit(0, &cfg, low).is_err());
    assert!(admit(usize::MAX, &cfg, limits()).is_err());
    println!("memory admission17D/3k: {admission:?}");
}

#[test]
fn visited_workspace_uses_both_pinned_structures_and_evaluates_to_known_constants() {
    let cfg = config(BuildMetric::L2Squared, 2);
    let native = cfg.native_config().unwrap();
    for population in [100, 3000] {
        let nodes = population + 1;
        assert_eq!(
            visited_workspace_bytes(&native, &cfg, nodes)
                .unwrap()
                .total()
                .unwrap(),
            212_992,
            "N={population}"
        );
    }
    let mut high_l = cfg.clone();
    high_l.construction_l = 1000;
    assert_eq!(
        visited_workspace_bytes(&native, &high_l, 101)
            .unwrap()
            .total()
            .unwrap(),
        2_359_296
    );
    assert_eq!(
        visited_workspace_bytes(&native, &cfg, 500_001)
            .unwrap()
            .total()
            .unwrap(),
        18_874_368
    );
    assert_eq!(size_of::<Neighbor<u32>>(), 8);
}

#[test]
fn large_l_admission_retains_the_pooled_search_scratch_in_extract_and_encode() {
    let mut cfg = config(BuildMetric::L2Squared, 2);
    cfg.construction_l = 65_536;
    let population = 100usize;
    let row = cfg.dimension * 4;
    let native = cfg.native_config().unwrap();
    let visited = visited_workspace_bytes(&native, &cfg, population + 1).unwrap();
    // Analytical split: R32/L65536 hints a 3.9M-entry pooled set (8,388,608
    // buckets at 5 bytes) and a 4.2M-entry record, each charged twice for growth.
    assert_eq!(visited.pooled_hash_bytes, 83_886_080);
    assert_eq!(visited.per_insert_record_bytes, 67_108_864);
    let mut budget = limits();
    budget.memory_budget_bytes = 2 * 1024 * 1024 * 1024;
    let admission = admit(population, &cfg, budget).unwrap();
    // The relabel scratch excludes the retained pool, which both phases must add.
    let relabel =
        4 * population + 4 * population + population + population.div_ceil(8) + 8 + 32 * 8;
    assert_eq!(
        admission.extract_workspace_bytes,
        relabel + visited.pooled_hash_bytes
    );
    let plan = resolve_quantizer_plan(
        cfg.quantization,
        cfg.dimension,
        cfg.metric,
        population as u64,
    )
    .unwrap();
    assert_eq!(
        admission.encode_workspace_bytes,
        plan.encode_workspace_bytes().unwrap() + 4 * population + visited.pooled_hash_bytes
    );
    let metadata = admission.retained_upper_bytes - admission.artifact_upper_bytes;
    let stack = admission.native_coordinator_stack_bytes;
    let runtime = admission.runtime_and_allocator_allowance_bytes;
    let external = admission.external_reservation_bytes;
    let medoid = admission.input_bytes
        + admission.provider_vector_bytes
        + admission.provider_graph_bytes
        + admission.medoid_reader_bytes
        + 3 * row
        + stack
        + runtime
        + external;
    let insert = admission.input_bytes
        + admission.provider_vector_bytes
        + admission.provider_graph_bytes
        + admission.insert_workspace_bytes
        + 3 * row
        + stack
        + runtime
        + external;
    let extract = admission.input_bytes
        + admission.provider_vector_bytes
        + admission.provider_graph_bytes
        + metadata
        + admission.extract_workspace_bytes
        + row
        + stack
        + runtime
        + external;
    let encode = admission.input_bytes
        + admission.retained_upper_bytes
        + admission.encode_workspace_bytes
        + stack
        + runtime
        + external;
    let handoff = admission.retained_upper_bytes + runtime + external;
    assert_eq!(
        admission.peak_estimate_bytes,
        [
            admission.input_bytes,
            medoid,
            insert,
            extract,
            encode,
            handoff
        ]
        .into_iter()
        .max()
        .unwrap()
    );
    assert!(admission.peak_estimate_bytes >= extract);
    assert!(admission.peak_estimate_bytes >= encode);
    assert!(extract - visited.pooled_hash_bytes > 0);
}

#[test]
fn wide_row_medoid_phase_covers_root_centroid_and_medoid_copy() {
    let dimension = 4_000_000usize;
    let mut cfg = config(BuildMetric::L2Squared, dimension);
    cfg.quantization = QuantizationMode::None;
    let mut budget = limits();
    budget.memory_budget_bytes = 2 * 1024 * 1024 * 1024;
    let admission = admit(1, &cfg, budget).unwrap();
    let row = dimension * 4;
    // Snapshot + eagerly allocated frozen root + f32 centroid + copied medoid vector.
    assert!(admission.peak_estimate_bytes >= admission.input_bytes + 3 * row);
    // A 56 MiB budget used to admit this shape even though it needs more than 61 MiB.
    let mut low = limits();
    low.memory_budget_bytes = 56 * 1024 * 1024;
    assert!(matches!(admit(1, &cfg, low), Err(BuildError::Limit(_))));
    let mut exact = limits();
    exact.memory_budget_bytes = admission.peak_estimate_bytes;
    assert!(admit(1, &cfg, exact).is_ok());
}

#[test]
fn admission_boundary_shapes_never_estimate_below_their_phase_members() {
    for (population, dimension, construction_l) in [
        (1usize, 1usize, 100usize),
        (100, 2, 100),
        (3000, 17, 100),
        (100, 2, 1000),
        (100_000, 128, 100),
        (500_000, 128, 100),
        (60_000, 784, 100),
    ] {
        let mut cfg = config(BuildMetric::L2Squared, dimension);
        cfg.construction_l = construction_l;
        let mut budget = limits();
        budget.memory_budget_bytes = 2 * 1024 * 1024 * 1024;
        let admission = admit(population, &cfg, budget).unwrap();
        assert!(admission.peak_estimate_bytes >= admission.input_bytes);
        assert!(admission.peak_estimate_bytes >= admission.retained_upper_bytes);
        assert_eq!(admission.medoid_reader_bytes, 0);
        if population <= 100_000 {
            assert!(
                admission.peak_estimate_bytes
                    >= admission.input_bytes
                        + admission.provider_vector_bytes
                        + admission.provider_graph_bytes
                        + admission.medoid_reader_bytes
            );
        }
    }
}

#[test]
fn actual_spare_input_capacity_cannot_bypass_admission() {
    let cfg = config(BuildMetric::L2Squared, 2);
    let mut exact = limits();
    exact.memory_budget_bytes = admit(3, &cfg, exact).unwrap().peak_estimate_bytes;
    let mut data = Vec::with_capacity(1000);
    data.extend_from_slice(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    let input = CheckedSnapshot::new(3, 2, cfg.metric, data).unwrap();
    assert!(matches!(
        build(input, cfg, exact, Cancellation::default()),
        Err(BuildError::Limit(_))
    ));
}

#[test]
fn exact_admitted_budget_builds_and_excess_external_reservation_rejects() {
    let cfg = config(BuildMetric::L2Squared, 2);
    let mut exact = limits();
    exact.memory_budget_bytes = admit(3, &cfg, exact).unwrap().peak_estimate_bytes;
    let output = build(toy(cfg.metric), cfg.clone(), exact, Cancellation::default()).unwrap();
    assert!(output.stats().retained_bytes <= output.admission().retained_upper_bytes);
    exact.external_reservation_bytes += 1;
    assert!(matches!(
        build(toy(cfg.metric), cfg, exact, Cancellation::default()),
        Err(BuildError::Limit(_))
    ));
}

#[test]
fn snapshot_config_mismatch_is_fail_closed() {
    assert!(matches!(
        build(
            toy(BuildMetric::L2Squared),
            config(BuildMetric::CosineNormalized, 2),
            limits(),
            Cancellation::default()
        ),
        Err(BuildError::InvalidInput(_))
    ));
    assert!(matches!(
        build(
            toy(BuildMetric::L2Squared),
            config(BuildMetric::L2Squared, 3),
            limits(),
            Cancellation::default()
        ),
        Err(BuildError::InvalidInput(_))
    ));
}

#[test]
fn cancellation_before_native_constructor_and_between_completed_inserts() {
    let cancel = Cancellation::default();
    cancel.cancel();
    assert!(matches!(
        build(
            toy(BuildMetric::L2Squared),
            config(BuildMetric::L2Squared, 2),
            limits(),
            cancel
        ),
        Err(BuildError::Cancelled)
    ));
    let cancel = Cancellation::default();
    let mut strategy = FaultStrategy::new(FaultMode::CancelAt(0));
    strategy.cancellation = Some(cancel.clone());
    assert!(matches!(
        build_with_strategy(
            toy(BuildMetric::L2Squared),
            config(BuildMetric::L2Squared, 2),
            limits(),
            cancel,
            strategy
        ),
        Err(BuildError::Cancelled)
    ));
}

#[derive(Clone, Copy)]
enum FaultMode {
    InsertAt(usize),
    Prune,
    Panic,
    CancelAt(usize),
}
struct FaultStrategy {
    mode: FaultMode,
    calls: AtomicUsize,
    dropped: Arc<AtomicUsize>,
    cancellation: Option<Cancellation>,
}
impl FaultStrategy {
    fn new(mode: FaultMode) -> Self {
        Self {
            mode,
            calls: AtomicUsize::new(0),
            dropped: Arc::new(AtomicUsize::new(0)),
            cancellation: None,
        }
    }
}
impl Drop for FaultStrategy {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::SeqCst);
    }
}
impl<'a> InsertStrategy<'a, NativeProvider, &'a [f32]> for FaultStrategy {
    type SearchAccessor =
        <OwnedFullPrecision as InsertStrategy<'a, NativeProvider, &'a [f32]>>::SearchAccessor;
    type SearchAccessorError = diskann::ANNError;
    type PruneStrategy = OwnedFullPrecision;
    fn insert_search_accessor(
        &'a self,
        provider: &'a NativeProvider,
        context: &'a DefaultContext,
        vector: &'a [f32],
    ) -> Result<Self::SearchAccessor, Self::SearchAccessorError> {
        let ordinal = self.calls.fetch_add(1, Ordering::SeqCst);
        match self.mode {
            FaultMode::InsertAt(fail) if ordinal == fail => {
                return Err(diskann::ANNError::message(
                    "injected public native insert accessor error",
                ))
            }
            FaultMode::Panic => panic!("injected native accessor panic (unwind test profile only)"),
            FaultMode::CancelAt(cancel) if ordinal == cancel => {
                self.cancellation.as_ref().unwrap().cancel()
            }
            _ => {}
        }
        <OwnedFullPrecision as InsertStrategy<'a, NativeProvider, &'a [f32]>>::insert_search_accessor(
            &OwnedFullPrecision,
            provider,
            context,
            vector,
        )
        .map_err(|error| diskann::ANNError::message(error.to_string()))
    }
    fn prune_strategy(&self) -> Self::PruneStrategy {
        OwnedFullPrecision
    }
}
impl PruneStrategy<NativeProvider> for FaultStrategy {
    type PruneAccessor<'a> =
        <OwnedFullPrecision as PruneStrategy<NativeProvider>>::PruneAccessor<'a>;
    type PruneAccessorError = diskann::ANNError;
    fn prune_accessor<'a>(
        &'a self,
        provider: &'a NativeProvider,
        context: &'a DefaultContext,
        capacity: usize,
    ) -> Result<Self::PruneAccessor<'a>, Self::PruneAccessorError> {
        if matches!(self.mode, FaultMode::Prune) {
            return Err(diskann::ANNError::message(
                "injected public native final prune accessor error",
            ));
        }
        <OwnedFullPrecision as PruneStrategy<NativeProvider>>::prune_accessor(
            &OwnedFullPrecision,
            provider,
            context,
            capacity,
        )
        .map_err(|error| diskann::ANNError::message(error.to_string()))
    }
}

#[test]
fn real_native_scalar_and_final_prune_errors_return_no_candidate_and_join() {
    for mode in [
        FaultMode::InsertAt(0),
        FaultMode::InsertAt(2),
        FaultMode::Prune,
    ] {
        let strategy = FaultStrategy::new(mode);
        let dropped = strategy.dropped.clone();
        let error = build_with_strategy(
            toy(BuildMetric::L2Squared),
            config(BuildMetric::L2Squared, 2),
            limits(),
            Cancellation::default(),
            strategy,
        )
        .unwrap_err();
        let expected = if matches!(mode, FaultMode::Prune) {
            "final-prune"
        } else {
            "scalar-insert"
        };
        assert!(
            matches!(&error, BuildError::Native { stage, message } if *stage == expected && message.contains("injected public native"))
        );
        assert_eq!(
            dropped.load(Ordering::SeqCst),
            1,
            "owned strategy destroyed before caller return"
        );
        toy_output().validate().unwrap();
        println!("propagated native error: {error}");
    }
}

#[test]
fn coordinator_unwind_join_destroys_owned_work_and_returns_no_candidate() {
    let strategy = FaultStrategy::new(FaultMode::Panic);
    let dropped = strategy.dropped.clone();
    assert!(matches!(
        build_with_strategy(
            toy(BuildMetric::L2Squared),
            config(BuildMetric::L2Squared, 2),
            limits(),
            Cancellation::default(),
            strategy
        ),
        Err(BuildError::NativePanic)
    ));
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
    assert!(toy_output().stats().coordinator_joined);
}

#[test]
fn ambient_current_thread_and_multithread_tokio_remain_safe_and_joined() {
    for multithread in [false, true] {
        let rt = if multithread {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .build()
                .unwrap()
        } else {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
        };
        rt.block_on(async {
            assert!(tokio::runtime::Handle::try_current().is_ok());
            let output = toy_output();
            assert!(output.stats().coordinator_joined);
            assert_eq!(output.stats().native_alive_tasks_at_teardown, 0);
            assert!(tokio::runtime::Handle::try_current().is_ok());
        });
        assert_eq!(rt.metrics().num_alive_tasks(), 0);
        drop(rt);
    }
}

fn medoid_fixture(population: usize, dimension: usize) -> Vec<f32> {
    (0..population * dimension)
        .map(|index| {
            let mixed = (index as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((mixed >> 40) as f32) / 4096.0 - 4.0
        })
        .collect()
}

fn write_medoid_binary(
    path: &std::path::Path,
    values: &[f32],
    population: usize,
    dimension: usize,
) {
    let mut bytes = Vec::with_capacity(8 + values.len() * 4);
    bytes.extend_from_slice(&(population as u32).to_le_bytes());
    bytes.extend_from_slice(&(dimension as u32).to_le_bytes());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&bytes).unwrap();
    file.sync_all().unwrap();
}

fn pinned_medoid(
    values: &[f32],
    population: usize,
    dimension: usize,
    seed: u64,
) -> (Vec<f32>, usize) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("vectors.bin");
    write_medoid_binary(&path, values, population, dimension);
    find_medoid_with_sampling::<f32, _>(
        path.to_str().unwrap(),
        &FileStorageProvider,
        MAX_MEDOID_SAMPLE_SIZE,
        &mut create_rnd_from_optional_seed(Some(seed)),
    )
    .unwrap()
}

#[test]
fn direct_sampled_medoid_matches_the_pinned_helper_and_scans_every_row() {
    for (population, dimension) in [(3usize, 2usize), (100, 3), (50_001, 3), (100_001, 2)] {
        let values = medoid_fixture(population, dimension);
        let (root, ordinal, stats) =
            find_medoid_sampled(&values, population, dimension, 42, &Cancellation::default())
                .unwrap();
        let (pinned_root, pinned_ordinal) = pinned_medoid(&values, population, dimension, 42);
        assert_eq!(ordinal, pinned_ordinal, "N={population} D={dimension}");
        assert_eq!(root, pinned_root, "N={population} D={dimension}");
        assert_eq!(stats.full_scan_vectors, population);
        assert_eq!(stats.readers_closed, 0);
        assert!(stats.read_bytes >= (population * dimension * 4) as u64);
        assert!(stats.read_bytes <= 2 * (population * dimension * 4) as u64);
        // Pass 2 really visits every row, not only the sampled rows.
        let mut checks = 0;
        find_medoid_sampled_with(&values, population, dimension, 42, || {
            checks += 1;
            Ok(())
        })
        .unwrap();
        assert!(checks >= population, "N={population} checks={checks}");
    }
}

#[test]
fn f32_centroid_contract_selects_the_same_row_as_the_pinned_helper() {
    let values = [16777216.0_f32, 1.0, 1.0, 1.0, -16777216.0, 0.0];
    let (root, ordinal, _) =
        find_medoid_sampled(&values, 6, 1, 42, &Cancellation::default()).unwrap();
    assert_eq!(ordinal, 5);
    assert_eq!(root, [0.0]);
    let (pinned_root, pinned_ordinal) = pinned_medoid(&values, 6, 1, 42);
    assert_eq!(ordinal, pinned_ordinal);
    assert_eq!(root, pinned_root);
}

#[test]
fn unsampled_true_nearest_row_is_still_selected() {
    const POPULATION: usize = 50_001;
    // Mirror the pinned Bernoulli draw only to identify an unsampled ordinal.
    let sampling_rate = MAX_MEDOID_SAMPLE_SIZE as f64 / POPULATION as f64;
    let distribution = StandardUniform;
    let (seed, sampled, target) = (1..1024)
        .find_map(|seed| {
            let mut rng = create_rnd_from_optional_seed(Some(seed));
            let mut sampled = vec![false; POPULATION];
            for slot in &mut sampled {
                let draw: f64 = distribution.sample(&mut rng);
                *slot = draw < sampling_rate;
            }
            sampled
                .iter()
                .position(|flag| !flag)
                .map(|target| (seed, sampled, target))
        })
        .expect("a deterministic seed must leave at least one row unsampled");
    // Every sampled row is 0 or 4, so the f32 centroid is 2. Every unsampled row
    // sits exactly at 2; a sample-only implementation can only find sampled rows.
    let mut values = vec![2.0_f32; POPULATION];
    let mut sampled_index = 0usize;
    for (ordinal, is_sampled) in sampled.iter().enumerate() {
        if *is_sampled {
            values[ordinal] = if sampled_index.is_multiple_of(2) {
                0.0
            } else {
                4.0
            };
            sampled_index += 1;
        }
    }
    let (root, ordinal, _) =
        find_medoid_sampled(&values, POPULATION, 1, seed, &Cancellation::default()).unwrap();
    assert_eq!(ordinal, target);
    assert_eq!(root, [2.0]);
}

#[test]
fn exact_ties_keep_the_first_ordinal_and_mid_scan_cancellation_is_terminal() {
    let values = [0.0_f32, 0.0, 0.0];
    let (root, ordinal, _) =
        find_medoid_sampled(&values, 3, 1, 42, &Cancellation::default()).unwrap();
    assert_eq!(ordinal, 0);
    assert_eq!(root, [0.0]);
    let cancelled = Cancellation::default();
    cancelled.cancel();
    assert!(matches!(
        find_medoid_sampled(&values, 3, 1, 42, &cancelled),
        Err(BuildError::Cancelled)
    ));
    let mut checks = 0;
    let error = find_medoid_sampled_with(&values, 3, 1, 42, || {
        checks += 1;
        if checks == 2 {
            Err(BuildError::Cancelled)
        } else {
            Ok(())
        }
    })
    .unwrap_err();
    assert!(matches!(error, BuildError::Cancelled));
    assert_eq!(checks, 2);
}

#[test]
fn medoid_rejects_empty_and_malformed_snapshots_before_scanning() {
    assert!(matches!(
        find_medoid_sampled(&[], 0, 1, 42, &Cancellation::default()),
        Err(BuildError::InvalidInput(_))
    ));
    assert!(matches!(
        find_medoid_sampled(&[1.0], 1, 2, 42, &Cancellation::default()),
        Err(BuildError::InvalidInput(_))
    ));
    assert!(matches!(
        find_medoid_sampled(&[1.0], 1, 0, 42, &Cancellation::default()),
        Err(BuildError::InvalidInput(_))
    ));
}

#[test]
fn owned_provider_set_element_validates_without_aliasing_and_insert_prune_complete() {
    let cfg = config(BuildMetric::L2Squared, 2);
    let native_cfg = cfg.native_config().unwrap();
    let mut provider = OwnedProvider::new(
        vec![0.0_f32, 0.0],
        1,
        2,
        Metric::L2,
        native_cfg.max_degree_u32().get(),
    )
    .unwrap();
    provider.set_start_point(&[0.0_f32, 0.0]).unwrap();
    let index = DiskANNIndex::new(native_cfg, provider, NonZeroUsize::new(1));
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    rt.block_on(async {
        let error = index
            .insert(&OwnedFullPrecision, &DefaultContext, &0, &[1.0_f32][..])
            .await
            .unwrap_err();
        assert!(error.to_string().contains("checked snapshot"), "{error}");
        let error = index
            .insert(
                &OwnedFullPrecision,
                &DefaultContext,
                &0,
                &[1.0_f32, 0.0][..],
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("checked snapshot"), "{error}");
        let row = index.provider().row(0).unwrap();
        index
            .insert(&OwnedFullPrecision, &DefaultContext, &0, row)
            .await
            .unwrap();
        index
            .prune_range(&OwnedFullPrecision, &DefaultContext, 0..2)
            .await
            .unwrap();
    });
    assert_eq!(rt.metrics().num_alive_tasks(), 0);
    drop(index);
    drop(rt);
}

#[test]
fn repeated_native_error_then_success_has_no_escaped_tasks_or_state() {
    let digest = toy_output().topology_digest();
    for _ in 0..5 {
        let strategy = FaultStrategy::new(FaultMode::Prune);
        assert!(build_with_strategy(
            toy(BuildMetric::L2Squared),
            config(BuildMetric::L2Squared, 2),
            limits(),
            Cancellation::default(),
            strategy
        )
        .is_err());
        let result = toy_output();
        assert_eq!(result.topology_digest(), digest);
        assert!(result.stats().coordinator_joined);
        assert_eq!(result.stats().native_alive_tasks_at_teardown, 0);
    }
}

#[test]
fn immutable_output_validator_rejects_corrupt_csr_root_and_digests() {
    for fault in 0..11 {
        let mut output = toy_output();
        match fault {
            0 => output.neighbors[0] = 0,
            1 => output.neighbors[0] = 4,
            2 => output.neighbors[1] = output.neighbors[0],
            3 => *output.offsets.last_mut().unwrap() += 1,
            4 => output.root = None,
            5 => output.medoid_ordinal = Some(3),
            6 => output.root_vector[0] = f32::NAN,
            7 => output.topology_digest[0] ^= 1,
            // Structural breakage with a recomputed digest: these must fail on the
            // shape checks, not only on the digest comparison.
            8 => {
                output.source_ordinals[0] = output.source_ordinals[1];
                output.topology_digest = output.calculate_topology_digest();
            }
            9 => {
                output.quantized = None;
                output.topology_digest = output.calculate_topology_digest();
            }
            10 => {
                output.root = Some(0);
                output.topology_digest = output.calculate_topology_digest();
            }
            _ => unreachable!(),
        }
        assert!(output.validate().is_err(), "corruption={fault}");
    }
}

#[test]
fn breadth_first_relabeling_is_a_total_bijection_from_the_medoid() {
    for metric in [BuildMetric::L2Squared, BuildMetric::CosineNormalized] {
        for population in [1usize, 2, 17, 100] {
            let mut values = Vec::with_capacity(population * 3);
            for index in 0..population * 3 {
                values.push((((index * 13 + 7) % 29) as f32) * 0.1 - 1.4);
            }
            let output = build(
                CheckedSnapshot::new(population, 3, metric, values).unwrap(),
                config(metric, 3),
                limits(),
                Cancellation::default(),
            )
            .unwrap();
            output.validate().unwrap();
            let ordinals = output.source_ordinals();
            assert_eq!(ordinals.len(), population, "{metric:?} n={population}");
            let mut sorted = ordinals.to_vec();
            sorted.sort_unstable();
            assert_eq!(
                sorted,
                (0..population as u32).collect::<Vec<u32>>(),
                "{metric:?} n={population}"
            );
            // Breadth-first order starts at the medoid and never relabels the root.
            assert_eq!(
                output.source_ordinal(0),
                output.medoid_ordinal(),
                "{metric:?} n={population}"
            );
            assert_eq!(output.source_ordinal(population as u32), None);
            assert_eq!(output.source_ordinal(population as u32 + 1), None);
            // Every neighbor is a remapped local id (or the frozen root), never an
            // original snapshot ordinal that happens to be out of range.
            for local in 0..=population as u32 {
                for &neighbor in output.neighbors(local).unwrap() {
                    assert!(neighbor <= population as u32);
                    assert_ne!(neighbor, local);
                }
            }
            // Auto maps these dimensions to SQ8, and the artifact must describe this
            // exact generation.
            assert_eq!(output.effective_quantizer(), EffectiveQuantizer::Sq8);
            let artifact = output.quantized().expect("quantized generation");
            assert_eq!(artifact.header().population, population as u32);
            assert_eq!(artifact.header().dim, 3);
            assert_eq!(output.code_row_count(), artifact.code_row_count());
            assert_eq!(output.code_row_count(), 3);
            assert!(output.stats().retained_bytes <= output.admission().retained_upper_bytes);
        }
    }
}

fn test_adjacency_slice<'a>(offsets: &[u64], neighbors: &'a [u32], id: u32) -> &'a [u32] {
    let start = offsets[id as usize] as usize;
    let end = offsets[id as usize + 1] as usize;
    &neighbors[start..end]
}

/// The pre-T3 extraction-then-relabel reference contract, retained only as a test
/// oracle. Production emits the CSR directly in this same order.
fn reference_bfs_relabel(
    population: u32,
    medoid: u32,
    offsets: &[u64],
    neighbors: &[u32],
) -> (Vec<u32>, Vec<u64>, Vec<u32>) {
    let live = population as usize;
    let mut source_ordinals = Vec::new();
    let mut old_to_new = vec![u32::MAX; live];
    let mut seen = vec![false; live];
    let mut queue = Vec::new();
    if live > 0 {
        seen[medoid as usize] = true;
        queue.push(medoid);
        let mut cursor = 0;
        while cursor < queue.len() {
            let node = queue[cursor];
            for &neighbor in test_adjacency_slice(offsets, neighbors, node) {
                let index = neighbor as usize;
                if index < live && !seen[index] {
                    seen[index] = true;
                    queue.push(neighbor);
                }
            }
            cursor += 1;
        }
        for (ordinal, visited) in seen.iter().enumerate() {
            if !*visited {
                queue.push(ordinal as u32);
            }
        }
        for (new, &old) in queue.iter().enumerate() {
            old_to_new[old as usize] = new as u32;
        }
        source_ordinals.extend_from_slice(&queue);
    }
    let nodes = live + 1;
    let mut remapped_offsets = Vec::with_capacity(nodes + 1);
    remapped_offsets.push(0);
    let mut remapped = Vec::with_capacity(neighbors.len());
    let mut remap = |source: u32, local: u32, remapped: &mut Vec<u32>| {
        for &target in test_adjacency_slice(offsets, neighbors, source) {
            let value = if target == population {
                population
            } else {
                old_to_new[target as usize]
            };
            assert_ne!(value, local);
            remapped.push(value);
        }
        remapped_offsets.push(remapped.len() as u64);
    };
    for (local, &source) in source_ordinals.iter().enumerate() {
        remap(source, local as u32, &mut remapped);
    }
    remap(population, population, &mut remapped);
    (source_ordinals, remapped_offsets, remapped)
}

fn bfs_fixture(
    population: u32,
    medoid: u32,
    edges: &[Vec<u32>],
    max_degree: usize,
) -> (Vec<u32>, Vec<u64>, Vec<u32>, BfsEmission) {
    let end = population + 1;
    let mut offsets = vec![0u64];
    let mut flat = Vec::new();
    for list in edges {
        flat.extend_from_slice(list);
        offsets.push(flat.len() as u64);
    }
    let reference = reference_bfs_relabel(population, medoid, &offsets, &flat);
    let emitted = bfs_emit_native_graph(
        population,
        medoid,
        end,
        max_degree,
        &Cancellation::default(),
        |id, list| {
            list.overwrite_trusted(&edges[id as usize]);
            Ok(())
        },
        |_| Ok(()),
    )
    .unwrap();
    (reference.0, reference.1, reference.2, emitted)
}

#[test]
fn bfs_emission_matches_the_reference_order_and_remap_for_odd_graphs() {
    // Disconnected graph with an unreachable live node, a frozen-root edge, and
    // stored-order neighbours. Node 5 is unreachable and must be appended after
    // the reachable component; the root is the final row.
    let edges = vec![
        vec![1, 2, 6],
        vec![0, 6],
        vec![0, 3],
        vec![2, 4],
        vec![3],
        vec![6],
        vec![0],
    ];
    let (source, offsets, remapped, emitted) = bfs_fixture(6, 0, &edges, 3);
    assert_eq!(emitted.source_ordinals, source);
    assert_eq!(emitted.offsets, offsets);
    let mut neighbors = emitted.neighbors.clone();
    remap_edges_in_place(&mut neighbors, &emitted.old_to_new, 6).unwrap();
    assert_eq!(neighbors, remapped);
    assert_eq!(emitted.source_ordinals, [0, 1, 2, 3, 4, 5]);

    // A self-loop-free graph whose BFS order is not numeric order.
    let edges = vec![
        vec![4, 6],
        vec![3],
        vec![6],
        vec![1, 5],
        vec![0],
        vec![3],
        vec![0],
    ];
    let (source, offsets, remapped, emitted) = bfs_fixture(6, 2, &edges, 2);
    assert_eq!(emitted.source_ordinals, source);
    assert_eq!(emitted.offsets, offsets);
    let mut neighbors = emitted.neighbors.clone();
    remap_edges_in_place(&mut neighbors, &emitted.old_to_new, 6).unwrap();
    assert_eq!(neighbors, remapped);
    assert_eq!(emitted.source_ordinals[0], 2);
}

#[test]
fn in_place_permutation_is_byte_identical_to_the_reference_gather() {
    let dimension = 3;
    for (population, permutation) in [
        (0usize, vec![]),
        (1, vec![0]),
        (4, vec![0, 1, 2, 3]),
        (5, vec![4, 3, 2, 1, 0]),
        (6, vec![1, 2, 3, 4, 5, 0]),
        (7, vec![3, 0, 5, 1, 6, 2, 4]),
        (8, vec![7, 0, 1, 2, 3, 4, 5, 6]),
    ] {
        let values: Vec<f32> = (0..population * dimension)
            .map(|index| ((index * 17 + 5) as f32) * 0.25 - 9.0)
            .collect();
        let mut expected = Vec::new();
        for &source in &permutation {
            let start = source as usize * dimension;
            expected.extend_from_slice(&values[start..start + dimension]);
        }
        let mut actual = values.clone();
        permute_rows_in_place(&mut actual, &permutation, dimension).unwrap();
        assert!(same_bits(&actual, &expected), "N={population}");
    }
    let mut values = vec![1.0_f32, 2.0];
    assert!(matches!(
        permute_rows_in_place(&mut values, &[1], 2),
        Err(BuildError::InvalidTopology(_))
    ));
    assert!(matches!(
        permute_rows_in_place(&mut [1.0_f32], &[0], 2),
        Err(BuildError::InvalidInput(_))
    ));
    assert!(matches!(
        permute_rows_in_place(&mut [1.0, 2.0], &[0, 2], 1),
        Err(BuildError::InvalidTopology(_))
    ));
}

#[test]
fn in_place_edge_remap_preserves_the_frozen_root_and_rejects_missing_maps() {
    let mut edges = [0, 5, 4, 2];
    remap_edges_in_place(&mut edges, &[4, 2, 3, 0, 1], 5).unwrap();
    assert_eq!(edges, [4, 5, 1, 3]);
    let mut invalid = [0];
    assert!(matches!(
        remap_edges_in_place(&mut invalid, &[u32::MAX], 1),
        Err(BuildError::InvalidTopology(_))
    ));
    assert!(matches!(
        remap_edges_in_place(&mut invalid, &[], 1),
        Err(BuildError::InvalidTopology(_))
    ));
}

#[test]
fn owned_provider_alignment_rotation_preserves_every_logical_row() {
    let population = 12usize;
    let dimension = 16usize;
    let values: Vec<f32> = (0..population * dimension)
        .map(|index| (index as f32) * 0.5 - 7.0)
        .collect();
    let mut provider =
        OwnedProvider::new(values.clone(), population, dimension, Metric::L2, 4).unwrap();
    provider.set_start_point(&values[..dimension]).unwrap();
    // A safe `Vec` always starts at its own allocation, so a literal sub-slice base
    // cannot be constructed without aliasing it. A sub-slice of a larger allocation
    // would present a nonzero base offset within a cache line, so feed that offset
    // directly; dimension 16 means any such offset must rotate.
    provider.align_rows_from_offset(12).unwrap();
    assert_ne!(
        provider.row_shift(),
        0,
        "a misaligned base with dimension >= 16 and a 12-byte offset must rotate"
    );
    assert_eq!(provider.row_shift(), 3);
    for id in 0..population {
        assert_eq!(
            provider.row(id as u32).unwrap(),
            &values[id * dimension..(id + 1) * dimension],
            "id={id}"
        );
    }
    assert_eq!(
        provider.row(population as u32).unwrap(),
        &values[..dimension]
    );
    let (snapshot, root) = provider.into_snapshot_and_root();
    assert!(same_bits(&snapshot, &values));
    assert!(same_bits(&root, &values[..dimension]));
}
