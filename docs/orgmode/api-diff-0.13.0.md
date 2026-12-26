# Public API diff from 0.12.0

## Public API diff from 0.12.0

This page names every public item whose listing changed between 0.12.0 and 0.13.0. The Rust lines are the cargo-public-api items under default features and under the buildable features graphkey, rgsaddle, python, capi, history-nng, bank-rpc and featomic. Blanket implementations, automatic trait implementations and derived implementations are omitted. The Python lines are the `anneal._core` classes, methods, constants and defaults. A signature or attribute change is the removed line together with the added line of the same item.

## Removed items

``` example
pub const anneal_core::catalog::molecular::BOHR_ANGSTROM: f64
pub const anneal_core::catalog::molecular::HARTREE_EV: f64
pub const anneal_core::catalog::molecular::WATER_RECORD_GRADIENT: f64
pub enum anneal_core::corekey::MotifClass
pub anneal_core::corekey::MotifClass::Dense
pub anneal_core::corekey::MotifClass::Moderate
pub anneal_core::corekey::MotifClass::None
pub anneal_core::corekey::MotifClass::Sparse
impl anneal_core::corekey::MotifClass
pub fn anneal_core::corekey::MotifClass::index(self) -> u8
pub struct anneal_core::corekey::MotifCounts
pub anneal_core::corekey::MotifCounts::contacts: usize
pub anneal_core::corekey::MotifCounts::fcc: usize
pub anneal_core::corekey::MotifCounts::five_fold: usize
pub anneal_core::corekey::MotifCounts::hcp: usize
pub const anneal_core::corekey::DENSE_FIVE_FOLD_PER_ATOM: f64
pub const anneal_core::corekey::SPARSE_FIVE_FOLD_PER_ATOM: f64
pub fn anneal_core::corekey::motif_class(ndarray::aliases::ArrayView1<'_, f64>) -> anneal_core::corekey::MotifClass
pub fn anneal_core::corekey::motif_counts(ndarray::aliases::ArrayView1<'_, f64>) -> anneal_core::corekey::MotifCounts
pub anneal_core::methods::cluster_hopping::ContinuousSymmetry::Measure::reseed_hops: usize
pub enum anneal_core::methods::cluster_hopping::SearchError
pub anneal_core::methods::cluster_hopping::Config::prior_core: bool
pub anneal_core::methods::cluster_hopping::Config::prior_growth: bool
pub anneal_core::methods::cluster_hopping::Config::prior_handover: bool
pub anneal_core::methods::cluster_hopping::Config::prior_motif: bool
pub anneal_core::methods::cluster_hopping::Config::prior_reseed: bool
pub fn anneal_core::methods::cluster_hopping::Ledger::hold_tail(&mut self, usize)
pub fn anneal_core::methods::cluster_hopping::Ledger::release_tail(&mut self)
pub struct anneal_core::potentials::ClusterKernels
pub fn anneal_core::soap::extended_scale(ndarray::aliases::ArrayView1<'_, f64>) -> bool
pub fn anneal_core::soap::fivefold_plateau(ndarray::aliases::ArrayView1<'_, f64>) -> bool
pub fn anneal_core::soap::motif_fractions(ndarray::aliases::ArrayView1<'_, f64>) -> (f64, f64, f64)
pub fn anneal_core::symmetrise::generate_group(&[anneal_core::symmetrise::Candidate], usize) -> alloc::vec::Vec<anneal_core::symmetrise::Rot>
pub fn anneal_core::methods::archive_search::archive_search<'g, R: rand::rng::Rng + ?core::marker::Sized>(&anneal_core::methods::cluster_hopping::Config, ndarray::aliases::ArrayView1<'_, f64>, &mut anneal_core::methods::cluster_hopping::Ledger, anneal_core::methods::cluster_hopping::Relax<'_>, core::option::Option<&mut anneal_core::methods::cluster_hopping::GradFn<'g>>, &mut anneal_core::methods::archive_search::Archive, &mut R) -> anneal_core::methods::archive_search::ArchiveOutcome
pub fn anneal_core::methods::archive_search<'g, R: rand::rng::Rng + ?core::marker::Sized>(&anneal_core::methods::cluster_hopping::Config, ndarray::aliases::ArrayView1<'_, f64>, &mut anneal_core::methods::cluster_hopping::Ledger, anneal_core::methods::cluster_hopping::Relax<'_>, core::option::Option<&mut anneal_core::methods::cluster_hopping::GradFn<'g>>, &mut anneal_core::methods::archive_search::Archive, &mut R) -> anneal_core::methods::archive_search::ArchiveOutcome
pub struct anneal_core::python::PyClusterConfig
impl pyo3::impl_::pyclass::PyClassImpl for anneal_core::python::PyClusterConfig
pub type anneal_core::python::PyClusterConfig::BaseNativeType = pyo3::types::any::PyAny
pub type anneal_core::python::PyClusterConfig::BaseType = pyo3::types::any::PyAny
pub type anneal_core::python::PyClusterConfig::Dict = pyo3::impl_::pyclass::PyClassDummySlot
pub type anneal_core::python::PyClusterConfig::PyClassMutability = <<pyo3::types::any::PyAny as pyo3::impl_::pyclass::PyClassBaseType>::PyClassMutability as pyo3::pycell::impl_::PyClassMutability>::MutableChild
pub type anneal_core::python::PyClusterConfig::ThreadChecker = pyo3::impl_::pyclass::SendablePyClass<anneal_core::python::PyClusterConfig>
pub type anneal_core::python::PyClusterConfig::WeakRef = pyo3::impl_::pyclass::PyClassDummySlot
pub const anneal_core::python::PyClusterConfig::DOC: &'static core::ffi::c_str::CStr
pub const anneal_core::python::PyClusterConfig::IS_BASETYPE: bool
pub const anneal_core::python::PyClusterConfig::IS_IMMUTABLE_TYPE: bool
pub const anneal_core::python::PyClusterConfig::IS_MAPPING: bool
pub const anneal_core::python::PyClusterConfig::IS_SEQUENCE: bool
pub const anneal_core::python::PyClusterConfig::IS_SUBCLASS: bool
pub const anneal_core::python::PyClusterConfig::RAW_DOC: &'static core::ffi::c_str::CStr
pub fn anneal_core::python::PyClusterConfig::items_iter() -> pyo3::impl_::pyclass::PyClassItemsIter
pub fn anneal_core::python::PyClusterConfig::lazy_type_object() -> &'static pyo3::impl_::pyclass::lazy_type_object::LazyTypeObject<Self>
impl pyo3::impl_::pyclass::PyMethods<anneal_core::python::PyClusterConfig> for pyo3::impl_::pyclass::PyClassImplCollector<anneal_core::python::PyClusterConfig>
pub fn pyo3::impl_::pyclass::PyClassImplCollector<anneal_core::python::PyClusterConfig>::py_methods(self) -> &'static pyo3::impl_::pyclass::PyClassItems
impl pyo3::pyclass::PyClass for anneal_core::python::PyClusterConfig
pub type anneal_core::python::PyClusterConfig::Frozen = pyo3::pyclass::boolean_struct::False
impl pyo3::type_object::PyTypeInfo for anneal_core::python::PyClusterConfig
pub const anneal_core::python::PyClusterConfig::MODULE: core::option::Option<&'static str>
pub const anneal_core::python::PyClusterConfig::NAME: &'static str
pub fn anneal_core::python::PyClusterConfig::type_object_raw(pyo3::marker::Python<'_>) -> *mut pyo3_ffi::object::PyTypeObject
impl pyo3::types::DerefToPyAny for anneal_core::python::PyClusterConfig
impl<'a, 'holder, 'py> pyo3::impl_::extract_argument::PyFunctionArgument<'a, 'holder, 'py, false> for &'holder anneal_core::python::PyClusterConfig
pub type &'holder anneal_core::python::PyClusterConfig::Holder = core::option::Option<pyo3::pyclass::guard::PyClassGuard<'a, anneal_core::python::PyClusterConfig>>
pub fn &'holder anneal_core::python::PyClusterConfig::extract(&'a pyo3::instance::Bound<'py, pyo3::types::any::PyAny>, &'holder mut Self::Holder) -> pyo3::err::PyResult<Self>
impl<'a, 'holder, 'py> pyo3::impl_::extract_argument::PyFunctionArgument<'a, 'holder, 'py, false> for &'holder mut anneal_core::python::PyClusterConfig
pub type &'holder mut anneal_core::python::PyClusterConfig::Holder = core::option::Option<pyo3::pyclass::guard::PyClassGuardMut<'a, anneal_core::python::PyClusterConfig>>
pub fn &'holder mut anneal_core::python::PyClusterConfig::extract(&'a pyo3::instance::Bound<'py, pyo3::types::any::PyAny>, &'holder mut Self::Holder) -> pyo3::err::PyResult<Self>
impl<'py> pyo3::conversion::IntoPyObject<'py> for anneal_core::python::PyClusterConfig
pub type anneal_core::python::PyClusterConfig::Error = pyo3::err::PyErr
pub type anneal_core::python::PyClusterConfig::Output = pyo3::instance::Bound<'py, <anneal_core::python::PyClusterConfig as pyo3::conversion::IntoPyObject<'py>>::Target>
pub type anneal_core::python::PyClusterConfig::Target = anneal_core::python::PyClusterConfig
pub fn anneal_core::python::PyClusterConfig::into_pyobject(self, pyo3::marker::Python<'py>) -> core::result::Result<<Self as pyo3::conversion::IntoPyObject<'_>>::Output, <Self as pyo3::conversion::IntoPyObject<'_>>::Error>
function box_ensemble_optimize(obj_fn, low, high, budget, seed = 0, grad_fn = None, x0 = None, replicas = 4, history = "shared", membership = "accepted")
function cluster_search( obj_fn, grad_fn, n, budget, seed = 0, recommended = true, derived = false, communicating = false, *, ras = false, start = None, length_scale = None, species = None, sigmas = None, rigid = false, layout = "block", target = None, water_sites = None, groups = None, local_step = None, ring_moves = None, hold_stereocentres = None, measured_energy_scale = None, )
function dmc_population_optimize(obj_fn, low, high, budget, seed = 0, grad_fn = None, target_n = 16, steps_per_control = 4, x0 = None)
function ensemble_optimize(obj_fn, low, high, budget, seed = 0, grad_fn = None, x0 = None, replicas = 4, history = "shared", membership = "accepted", *, coverage_shared = None, coverage_radius = None, coverage_neighbors = None)
function global_optimize(obj_fn, low, high, budget, seed = 0, grad_fn = None, noise_sigma = None, policy = "auto", x0 = None, *, replicas = 1, coverage_shared = true, coverage_radius = 0.05, coverage_neighbors = 0)
function global_optimize_objective(objective, budget, seed = 0, use_gradient = true, noise_sigma = None, x0 = None)
```

## Added items

``` example
pub fn anneal_core::allocate::DepthAllocator::select_where<R, F>(&self, &mut R, F) -> usize where R: rand::rng::Rng + ?core::marker::Sized, F: core::ops::function::Fn(usize) -> bool
pub fn anneal_core::allocate::FlooredThompson::select_where<R, F>(&mut self, &mut R, F) -> usize where R: rand::rng::Rng + ?core::marker::Sized, F: core::ops::function::Fn(usize) -> bool
pub fn anneal_core::bias::EuclideanMetric::is_euclidean(&self) -> bool
pub fn anneal_core::bias::BasinMetric::is_euclidean(&self) -> bool
pub mod anneal_core::cap_twist
pub fn anneal_core::cap_twist::propose<R: rand::rng::Rng + ?core::marker::Sized>(ndarray::aliases::ArrayView1<'_, f64>, usize, &mut R) -> ndarray::aliases::Array1<f64>
pub fn anneal_core::catalog::molecular::bohr_angstrom() -> f64
pub fn anneal_core::catalog::molecular::hartree_ev() -> f64
pub fn anneal_core::catalog::molecular::water_record_gradient() -> f64
pub fn anneal_core::contextual::ContextualAllocator::select_where<R, F>(&mut self, ndarray::aliases::ArrayView1<'_, f64>, &mut R, F) -> usize where R: rand::rng::Rng + ?core::marker::Sized, F: core::ops::function::Fn(usize) -> bool
pub enum anneal_core::corekey::DescriptorClass
pub anneal_core::corekey::DescriptorClass::Dense
pub anneal_core::corekey::DescriptorClass::Low
pub anneal_core::corekey::DescriptorClass::Moderate
pub anneal_core::corekey::DescriptorClass::Sparse
impl anneal_core::corekey::DescriptorClass
pub fn anneal_core::corekey::DescriptorClass::index(self) -> u8
pub struct anneal_core::corekey::LocalPairCounts
pub anneal_core::corekey::LocalPairCounts::branch_disjoint: usize
pub anneal_core::corekey::LocalPairCounts::branch_shared: usize
pub anneal_core::corekey::LocalPairCounts::contacts: usize
pub anneal_core::corekey::LocalPairCounts::ring_like: usize
pub const anneal_core::corekey::DENSE_DESCRIPTOR_PER_ATOM: f64
pub const anneal_core::corekey::SPARSE_DESCRIPTOR_PER_ATOM: f64
pub fn anneal_core::corekey::descriptor_class(ndarray::aliases::ArrayView1<'_, f64>) -> anneal_core::corekey::DescriptorClass
pub fn anneal_core::corekey::local_pair_counts(ndarray::aliases::ArrayView1<'_, f64>) -> anneal_core::corekey::LocalPairCounts
pub fn anneal_core::csm::propose_for(bool, ndarray::aliases::ArrayView1<'_, f64>, &[u32]) -> core::option::Option<anneal_core::csm::GroupProjection>
pub mod anneal_core::decaf
pub enum anneal_core::decaf::AtomClassesError
pub anneal_core::decaf::AtomClassesError::Cutoff
pub anneal_core::decaf::AtomClassesError::NoFrames
pub anneal_core::decaf::AtomClassesError::NonFinite
pub anneal_core::decaf::AtomClassesError::Radius
pub anneal_core::decaf::AtomClassesError::Ragged(usize, usize)
pub anneal_core::decaf::AtomClassesError::SpeciesLength(usize, usize, usize)
pub struct anneal_core::decaf::AtomClasses
pub anneal_core::decaf::AtomClasses::classes: alloc::vec::Vec<alloc::vec::Vec<usize>>
pub anneal_core::decaf::AtomClasses::descriptor: &'static str
pub anneal_core::decaf::AtomClasses::leaders: usize
pub anneal_core::decaf::AtomClasses::radius: f64
pub fn anneal_core::decaf::atom_classes(&[alloc::vec::Vec<f64>], core::option::Option<&[u32]>, anneal_core::soap::SoapSpec, core::option::Option<f64>) -> core::result::Result<anneal_core::decaf::AtomClasses, anneal_core::decaf::AtomClassesError>
pub fn anneal_core::decaf::descriptor_rows(&[f64], core::option::Option<&[u32]>, anneal_core::soap::SoapSpec) -> ndarray::aliases::Array2<f64>
pub fn anneal_core::decaf::leader_classes(&[ndarray::aliases::Array2<f64>], core::option::Option<f64>) -> anneal_core::decaf::AtomClasses
pub fn anneal_core::lattice::observed_basis_candidate(ndarray::aliases::ArrayView1<'_, f64>, bool) -> core::option::Option<ndarray::aliases::Array1<f64>>
pub anneal_core::methods::activation::Activation::detected_symmetry: bool
pub mod anneal_core::methods::anc_quench
pub const anneal_core::methods::anc_quench::MAX_ATOM_STEP: f64
pub fn anneal_core::methods::anc_quench::anc_minimize<F>(ndarray::aliases::ArrayView1<'_, f64>, &[i32], usize, f64, F) -> (f64, ndarray::aliases::Array1<f64>, usize) where F: core::ops::function::FnMut(ndarray::aliases::ArrayView1<'_, f64>) -> core::option::Option<(f64, ndarray::aliases::Array1<f64>)>
pub fn anneal_core::methods::anc_quench::anc_minimize_watched<F, W>(ndarray::aliases::ArrayView1<'_, f64>, &[i32], usize, f64, F, W) -> (f64, ndarray::aliases::Array1<f64>, usize) where F: core::ops::function::FnMut(ndarray::aliases::ArrayView1<'_, f64>) -> core::option::Option<(f64, ndarray::aliases::Array1<f64>)>, W: core::ops::function::FnMut(usize, f64) -> bool
pub enum anneal_core::methods::cluster_hopping::ChargeName
pub anneal_core::methods::cluster_hopping::ChargeName::Check
pub anneal_core::methods::cluster_hopping::ChargeName::Closure
pub anneal_core::methods::cluster_hopping::ChargeName::Full
pub anneal_core::methods::cluster_hopping::ChargeName::Lattice
pub anneal_core::methods::cluster_hopping::ChargeName::Probe
pub anneal_core::methods::cluster_hopping::ChargeName::Quench
pub anneal_core::methods::cluster_hopping::ChargeName::Reoccupy
pub anneal_core::methods::cluster_hopping::ChargeName::Screen
pub anneal_core::methods::cluster_hopping::ChargeName::Settle
pub anneal_core::methods::cluster_hopping::ChargeName::Unnamed
pub anneal_core::methods::cluster_hopping::ClusterMove::OrbitComplete::detected_symmetry: bool
pub anneal_core::methods::cluster_hopping::ClusterMove::PointSymmetrise::detected_symmetry: bool
#[non_exhaustive] pub enum anneal_core::methods::cluster_hopping::SearchError
pub anneal_core::methods::cluster_hopping::SearchError::UnnamedCharge
pub anneal_core::methods::cluster_hopping::SearchError::UnnamedCharge::count: usize
pub struct anneal_core::methods::cluster_hopping::CallFloor<'a>
pub anneal_core::methods::cluster_hopping::CallFloor::absolute: f64
pub anneal_core::methods::cluster_hopping::CallFloor::elements: core::option::Option<&'a [u32]>
impl<'a> anneal_core::methods::cluster_hopping::CallFloor<'a>
pub fn anneal_core::methods::cluster_hopping::CallFloor<'a>::clears(&self, ndarray::aliases::ArrayView1<'_, f64>) -> bool
pub fn anneal_core::methods::cluster_hopping::CallFloor<'a>::of(&'a anneal_core::methods::cluster_hopping::Config) -> core::option::Option<Self>
pub fn anneal_core::methods::cluster_hopping::CallFloor<'a>::open(&self, &mut ndarray::aliases::Array1<f64>, core::option::Option<&[bool]>) -> bool
pub fn anneal_core::methods::cluster_hopping::CallFloor<'a>::overlap() -> Self
pub fn anneal_core::methods::cluster_hopping::CallFloor<'a>::pair(&self, usize, usize) -> f64
pub struct anneal_core::methods::cluster_hopping::ChargeSplit
pub anneal_core::methods::cluster_hopping::ChargeSplit::check: usize
pub anneal_core::methods::cluster_hopping::ChargeSplit::closure: usize
pub anneal_core::methods::cluster_hopping::ChargeSplit::full: usize
pub anneal_core::methods::cluster_hopping::ChargeSplit::lattice: usize
pub anneal_core::methods::cluster_hopping::ChargeSplit::probe: usize
pub anneal_core::methods::cluster_hopping::ChargeSplit::quench: usize
pub anneal_core::methods::cluster_hopping::ChargeSplit::reoccupy: usize
pub anneal_core::methods::cluster_hopping::ChargeSplit::screen: usize
pub anneal_core::methods::cluster_hopping::ChargeSplit::settle: usize
pub anneal_core::methods::cluster_hopping::ChargeSplit::unnamed: usize
impl anneal_core::methods::cluster_hopping::ChargeSplit
pub fn anneal_core::methods::cluster_hopping::ChargeSplit::absorb_paid(&mut self, Self, usize)
pub fn anneal_core::methods::cluster_hopping::ChargeSplit::internal(self) -> usize
pub fn anneal_core::methods::cluster_hopping::ChargeSplit::named(self) -> usize
pub fn anneal_core::methods::cluster_hopping::ChargeSplit::total(self) -> usize
pub anneal_core::methods::cluster_hopping::Config::align_directed_stall_source: bool
pub anneal_core::methods::cluster_hopping::Config::branch_on_stall: bool
pub anneal_core::methods::cluster_hopping::Config::call_floor: core::option::Option<f64>
pub anneal_core::methods::cluster_hopping::Config::call_floor_elements: core::option::Option<alloc::vec::Vec<u32>>
pub anneal_core::methods::cluster_hopping::Config::cap_twist: bool
pub anneal_core::methods::cluster_hopping::Config::capped_lindh_quench: bool
pub anneal_core::methods::cluster_hopping::Config::detected_symmetry: bool
pub anneal_core::methods::cluster_hopping::Config::plateau_heat: bool
pub anneal_core::methods::cluster_hopping::Config::polish_on_improve: bool
pub anneal_core::methods::cluster_hopping::Config::retry_noop_stall_leave: bool
pub fn anneal_core::methods::cluster_hopping::Config::apply_knockouts(&mut self, anneal_core::methods::cluster_hopping::Knockouts)
pub fn anneal_core::methods::cluster_hopping::Config::check_removed_env() -> core::result::Result<(), anneal_core::methods::cluster_hopping::RemovedConfigKeyError>
pub fn anneal_core::methods::cluster_hopping::Config::check_removed_env_vars<'a, I>(I) -> core::result::Result<(), anneal_core::methods::cluster_hopping::RemovedConfigKeyError> where I: core::iter::traits::collect::IntoIterator<Item = (&'a str, &'a str)>
pub fn anneal_core::methods::cluster_hopping::Config::for_cluster_with_scales(usize, f64, f64) -> Self
pub fn anneal_core::methods::cluster_hopping::Config::liquid_start_radius(&self, usize) -> f64
pub fn anneal_core::methods::cluster_hopping::Config::parse_prior_switches(&str) -> core::result::Result<anneal_core::methods::cluster_hopping::PriorSwitches, anneal_core::methods::cluster_hopping::RemovedConfigKeyError>
pub fn anneal_core::methods::cluster_hopping::Config::recommended_for_pair(usize, anneal_core::potentials::PairKind) -> Self
pub fn anneal_core::methods::cluster_hopping::Config::validate_json_keys(&str) -> core::result::Result<(), anneal_core::methods::cluster_hopping::RemovedConfigKeyError>
pub fn anneal_core::methods::cluster_hopping::Config::validate_toml_keys(&str) -> core::result::Result<(), anneal_core::methods::cluster_hopping::RemovedConfigKeyError>
pub fn anneal_core::methods::cluster_hopping::Config::with_detected_symmetry(self) -> Self
pub struct anneal_core::methods::cluster_hopping::Knockouts
pub anneal_core::methods::cluster_hopping::Knockouts::move_choice: bool
pub anneal_core::methods::cluster_hopping::Knockouts::prior_soap: bool
impl anneal_core::methods::cluster_hopping::Knockouts
pub fn anneal_core::methods::cluster_hopping::Knockouts::parse(&str) -> core::result::Result<Self, anneal_core::methods::cluster_hopping::RemovedConfigKeyError>
pub fn anneal_core::methods::cluster_hopping::Ledger::absorb_charges(&mut self, &anneal_core::methods::cluster_hopping::Ledger) -> bool
pub fn anneal_core::methods::cluster_hopping::Ledger::assert_named_charges(&self) -> core::result::Result<(), anneal_core::methods::cluster_hopping::SearchError>
pub fn anneal_core::methods::cluster_hopping::Ledger::charges(&self) -> anneal_core::methods::cluster_hopping::ChargeSplit
pub fn anneal_core::methods::cluster_hopping::Ledger::hold_tail(&mut self, usize) -> anneal_core::methods::cluster_hopping::TailHold
pub fn anneal_core::methods::cluster_hopping::Ledger::release_tail(&mut self, &mut anneal_core::methods::cluster_hopping::TailHold) -> usize
pub fn anneal_core::methods::cluster_hopping::Ledger::with_charge_name<R>(&mut self, anneal_core::methods::cluster_hopping::ChargeName, impl core::ops::function::FnOnce(&mut Self) -> R) -> R
pub anneal_core::methods::cluster_hopping::Outcome::branch_draws: u64
pub anneal_core::methods::cluster_hopping::Outcome::branch_spent: usize
pub anneal_core::methods::cluster_hopping::Outcome::cap_escapes: usize
pub anneal_core::methods::cluster_hopping::Outcome::rigid_path: core::option::Option<anneal_core::methods::cluster_hopping::RigidPathDiag>
pub struct anneal_core::methods::cluster_hopping::PriorSwitches
pub anneal_core::methods::cluster_hopping::PriorSwitches::all_off: bool
pub anneal_core::methods::cluster_hopping::PriorSwitches::soap: bool
pub struct anneal_core::methods::cluster_hopping::RemovedConfigKeyError
pub anneal_core::methods::cluster_hopping::RemovedConfigKeyError::key: alloc::string::String
pub anneal_core::methods::cluster_hopping::RemovedConfigKeyError::message: alloc::string::String
impl core::error::Error for anneal_core::methods::cluster_hopping::RemovedConfigKeyError
impl core::fmt::Display for anneal_core::methods::cluster_hopping::RemovedConfigKeyError
pub fn anneal_core::methods::cluster_hopping::RemovedConfigKeyError::fmt(&self, &mut core::fmt::Formatter<'_>) -> core::fmt::Result
pub struct anneal_core::methods::cluster_hopping::RigidPathDiag
pub anneal_core::methods::cluster_hopping::RigidPathDiag::archive: u64
pub anneal_core::methods::cluster_hopping::RigidPathDiag::recorded: u64
pub anneal_core::methods::cluster_hopping::RigidPathDiag::shell: u64
pub anneal_core::methods::cluster_hopping::RigidPathDiag::withhold_gradient: u64
pub anneal_core::methods::cluster_hopping::RigidPathDiag::withhold_insane: u64
pub anneal_core::methods::cluster_hopping::RigidPathDiag::withhold_nonfinite: u64
pub anneal_core::methods::cluster_hopping::RigidPathDiag::withhold_overlap: u64
pub struct anneal_core::methods::cluster_hopping::TailHold
impl anneal_core::methods::cluster_hopping::TailHold
pub fn anneal_core::methods::cluster_hopping::TailHold::calls(&self) -> usize
impl core::ops::drop::Drop for anneal_core::methods::cluster_hopping::TailHold
pub fn anneal_core::methods::cluster_hopping::TailHold::drop(&mut self)
pub const anneal_core::methods::cluster_hopping::REMOVED_PRIOR_KEYS: &[&str]
pub const anneal_core::methods::cluster_hopping::TRIPLE_BOND_FRACTION: f64
pub fn anneal_core::methods::cluster_hopping::clears_call_floor(ndarray::aliases::ArrayView1<'_, f64>, f64) -> bool
pub fn anneal_core::methods::cluster_hopping::element_call_floor(u32, u32, f64) -> f64
pub fn anneal_core::methods::cluster_hopping::open_call_floor(&mut ndarray::aliases::Array1<f64>, f64, f64, core::option::Option<&[bool]>) -> bool
pub fn anneal_core::methods::cluster_hopping::search_start<R: rand::rng::Rng + ?core::marker::Sized>(&anneal_core::methods::cluster_hopping::Config, &mut R) -> ndarray::aliases::Array1<f64>
pub fn anneal_core::methods::cluster_hopping::shortest_bond_length(u32, u32) -> f64
pub mod anneal_core::methods::surrogate_level
pub struct anneal_core::methods::surrogate_level::SurrogatePolish
pub anneal_core::methods::surrogate_level::SurrogatePolish::best_energy: f64
pub anneal_core::methods::surrogate_level::SurrogatePolish::best_state: core::option::Option<ndarray::aliases::Array1<f64>>
pub anneal_core::methods::surrogate_level::SurrogatePolish::calls: usize
pub anneal_core::methods::surrogate_level::SurrogatePolish::polished: usize
pub anneal_core::methods::surrogate_level::SurrogatePolish::wall_s: f64
pub fn anneal_core::methods::surrogate_level::polish_tip4p_minima<O>(&O, &mut anneal_core::methods::cluster_hopping::Ledger, ndarray::aliases::ArrayView1<'_, f64>, usize, usize, u64, f64, usize) -> anneal_core::methods::surrogate_level::SurrogatePolish where O: eindir_core::gradient::DifferentiableObjective<f64> + ?core::marker::Sized
#[non_exhaustive] pub struct anneal_core::potentials::ClusterKernels
pub anneal_core::potentials::ClusterKernels::binary_lj: fn(usize, [f64; 3], [f64; 3], f64, &[f64], &mut [f64]) -> f64
impl anneal_core::potentials::ClusterKernels
pub const fn anneal_core::potentials::ClusterKernels::new(fn(&[f64], &mut f64, &mut [f64]), fn(&[f64], f64, &mut f64, &mut [f64]), fn(&[f64], &[u8], usize, &[f64], &[f64], &[f64], &[f64], &[f64], &mut f64, &mut [f64]), fn(usize, [f64; 3], [f64; 3], f64, &[f64], &mut [f64]) -> f64) -> Self
pub fn anneal_core::potentials::kj_per_kcal() -> f64
pub fn anneal_core::rigid_body::RigidBodyGeometry::bonds(&self) -> &[[usize; 2]]
pub fn anneal_core::rigid_body::RigidBodyGeometry::new_bonded(alloc::vec::Vec<[f64; 3]>, alloc::vec::Vec<u32>, alloc::vec::Vec<[usize; 2]>) -> core::result::Result<Self, &'static str>
pub fn anneal_core::spectral::tridiagonal_jacobi(&[f64], &[f64], usize) -> (alloc::vec::Vec<f64>, ndarray::aliases::Array2<f64>)
pub fn anneal_core::spectral::tridiagonal_jacobi_values(&[f64], &[f64], usize) -> alloc::vec::Vec<f64>
pub struct anneal_core::symmetrise::GroupCapExceeded
pub anneal_core::symmetrise::GroupCapExceeded::cap: usize
pub anneal_core::symmetrise::GroupCapExceeded::elements: alloc::vec::Vec<anneal_core::symmetrise::Rot>
impl core::error::Error for anneal_core::symmetrise::GroupCapExceeded
impl core::fmt::Display for anneal_core::symmetrise::GroupCapExceeded
pub fn anneal_core::symmetrise::GroupCapExceeded::fmt(&self, &mut core::fmt::Formatter<'_>) -> core::fmt::Result
pub fn anneal_core::symmetrise::best_order_about(ndarray::aliases::ArrayView1<'_, f64>, usize, [f64; 3], &[usize]) -> core::option::Option<usize>
pub fn anneal_core::symmetrise::detect_orders(ndarray::aliases::ArrayView1<'_, f64>, usize, &[usize], f64) -> alloc::vec::Vec<anneal_core::symmetrise::Candidate>
pub fn anneal_core::symmetrise::generate_group(&[anneal_core::symmetrise::Candidate], usize) -> core::result::Result<alloc::vec::Vec<anneal_core::symmetrise::Rot>, anneal_core::symmetrise::GroupCapExceeded>
pub fn anneal_core::symmetrise::safe6_nearest_index_calls() -> u64
pub mod anneal_core::target_tol
pub const anneal_core::target_tol::DEFAULT_HIT_TOL: f64
pub const anneal_core::target_tol::SEARCH_HIT_TOL: f64
pub fn anneal_core::target_tol::energy_hits(f64, f64, f64) -> bool
pub const anneal_core::DEFAULT_HIT_TOL: f64
pub const anneal_core::SEARCH_HIT_TOL: f64
pub fn anneal_core::energy_hits(f64, f64, f64) -> bool
pub mod anneal_core::decaf::featomic_rows
pub const anneal_core::decaf::featomic_rows::SPLINE_POINTS: usize
pub fn anneal_core::decaf::featomic_rows::expansion(&[f64], core::option::Option<&[u32]>, anneal_core::soap::SoapSpec) -> (alloc::vec::Vec<f64>, usize)
pub fn anneal_core::decaf::featomic_rows::hypers(anneal_core::soap::SoapSpec) -> alloc::string::String
pub fn anneal_core::decaf::featomic_rows::rows(&[f64], core::option::Option<&[u32]>, anneal_core::soap::SoapSpec) -> ndarray::aliases::Array2<f64>
pub anneal_core::methods::archive_search::ArchiveOutcome::branch_draws: u64
pub anneal_core::methods::archive_search::ArchiveOutcome::branch_spent: usize
pub fn anneal_core::methods::archive_search::archive_search<'g, R: rand::rng::Rng + ?core::marker::Sized>(&anneal_core::methods::cluster_hopping::Config, ndarray::aliases::ArrayView1<'_, f64>, &mut anneal_core::methods::cluster_hopping::Ledger, anneal_core::methods::cluster_hopping::Relax<'_>, core::option::Option<&mut anneal_core::methods::cluster_hopping::GradFn<'g>>, &mut anneal_core::methods::archive_search::Archive, &mut R) -> core::result::Result<anneal_core::methods::archive_search::ArchiveOutcome, anneal_core::methods::cluster_hopping::SearchError>
pub anneal_core::methods::ArchiveOutcome::branch_draws: u64
pub anneal_core::methods::ArchiveOutcome::branch_spent: usize
pub fn anneal_core::methods::archive_search<'g, R: rand::rng::Rng + ?core::marker::Sized>(&anneal_core::methods::cluster_hopping::Config, ndarray::aliases::ArrayView1<'_, f64>, &mut anneal_core::methods::cluster_hopping::Ledger, anneal_core::methods::cluster_hopping::Relax<'_>, core::option::Option<&mut anneal_core::methods::cluster_hopping::GradFn<'g>>, &mut anneal_core::methods::archive_search::Archive, &mut R) -> core::result::Result<anneal_core::methods::archive_search::ArchiveOutcome, anneal_core::methods::cluster_hopping::SearchError>
class BasinBias.attr height
class BasinBias.attr merge_radius
class BasinBias.method cap_basins
class BasinBias.method deepest_wells
class BasinBias.method well_depth
class BasinBias.method wells
class BinaryLennardJones
class BinaryLennardJones.attr bounds
class BinaryLennardJones.attr dim
class BinaryLennardJones.attr epsilon_aa
class BinaryLennardJones.attr epsilon_ab
class BinaryLennardJones.attr epsilon_bb
class BinaryLennardJones.attr n_a
class BinaryLennardJones.attr n_b
class BinaryLennardJones.attr n_points
class BinaryLennardJones.attr sigma_aa
class BinaryLennardJones.attr sigma_ab
class BinaryLennardJones.attr sigma_bb
class BinaryLennardJones.init __init__( n_a, n_b, epsilon_aa = 1.0, epsilon_ab = 1.0, epsilon_bb = 1.0, sigma_aa = 1.0, sigma_ab = 1.0, sigma_bb = 1.0, )
class BinaryLennardJones.method __call__
class BinaryLennardJones.method __repr__
class BinaryLennardJones.method eval
class BinaryLennardJones.method grad
class BinaryLennardJones.method to_objective
class BinaryLennardJones.method value_and_gradient
class BinaryLennardJones.staticmethod doye_meyer
class Config.attr active_region
class Config.attr adaptive_height
class Config.attr adaptive_screen
class Config.attr align_directed_stall_source
class Config.attr angular_moves
class Config.attr angular_target
class Config.attr anneal_diversity
class Config.attr answer_gradient
class Config.attr arm_selection
class Config.attr basin_stride
class Config.attr bayes_exploration
class Config.attr bayes_screen
class Config.attr bayes_warmup
class Config.attr bias_by_rung
class Config.attr bias_gamma
class Config.attr bias_height
class Config.attr bond_tolerance
class Config.attr branch_on_stall
class Config.attr calibrate_quantile
class Config.attr calibrate_radius
class Config.attr calibrate_warmup
class Config.attr call_floor
class Config.attr call_floor_elements
class Config.attr cap_twist
class Config.attr capped_lindh_quench
class Config.attr construct_width
class Config.attr container
class Config.attr contextual_floor
class Config.attr contextual_moves
class Config.attr continuous_symmetry
class Config.attr cov_perturb
class Config.attr covalent_cutoff
class Config.attr delayed_acceptance
class Config.attr detected_symmetry
class Config.attr displacement_only
class Config.attr diversity_floor
class Config.attr energy_bias
class Config.attr energy_lattice
class Config.attr energy_scale
class Config.attr energy_trace
class Config.attr escape_amplitude
class Config.attr escape_epsilon
class Config.attr escape_lanczos_steps
class Config.attr escape_max_climb
class Config.attr escape_on_stall
class Config.attr escape_overshoot
class Config.attr escape_stall_factor
class Config.attr escape_stall_patience
class Config.attr exchange_metropolis
class Config.attr flat_histogram
class Config.attr flat_quantile
class Config.attr flat_sweep
class Config.attr frozen
class Config.attr funnel_period
class Config.attr general_collective
class Config.attr group_cutoff
class Config.attr height_revisits
class Config.attr hmc
class Config.attr hold_stereocentres
class Config.attr homotop_descent
class Config.attr homotop_ranked
class Config.attr homotop_reorder
class Config.attr homotop_window
class Config.attr improvement_rewards
class Config.attr incumbent_gap
class Config.attr jump_on_stall
class Config.attr jump_patience
class Config.attr jump_step
class Config.attr jump_steps
class Config.attr keying
class Config.attr keying_sigma
class Config.attr ladder_mode
class Config.attr ladder_pilot
class Config.attr ladder_target_accept
class Config.attr ladder_top
class Config.attr ladder_window
class Config.attr length_scale
class Config.attr local_step
class Config.attr long_ranged
class Config.attr max_hops
class Config.attr md_escape
class Config.attr md_escape_dt
class Config.attr md_escape_kinetic
class Config.attr md_escape_max_steps
class Config.attr md_escape_minima
class Config.attr md_escape_soften
class Config.attr measured_energy_scale
class Config.attr merge_radius
class Config.attr min_separation
class Config.attr minima_hopping
class Config.attr morphology_scale
class Config.attr move_library
class Config.attr neighbour_cutoff
class Config.attr novel_reward
class Config.attr orbit_arm
class Config.attr orbit_core
class Config.attr pair_range
class Config.attr path_images
class Config.attr path_on_stall
class Config.attr plateau_heat
class Config.attr point_symmetrise
class Config.attr point_symmetrise_every_accept
class Config.attr point_symmetrise_on_new
class Config.attr polish_on_improve
class Config.attr polish_records
class Config.attr precondition_bonds
class Config.attr prior_soap
class Config.attr probe_screen
class Config.attr quench_confidence
class Config.attr quench_once
class Config.attr quench_warmup
class Config.attr record_gradient
class Config.attr relax_steps
class Config.attr reoccupy
class Config.attr reoccupy_interval
class Config.attr replicas
class Config.attr restart_on_stall
class Config.attr restart_patience
class Config.attr retry_noop_stall_leave
class Config.attr return_polish
class Config.attr return_polish_after
class Config.attr return_screen
class Config.attr rigid_body_geometry
class Config.attr ring_moves
class Config.attr screen_steps
class Config.attr settle_iters
class Config.attr shape_keyed
class Config.attr shared_deposits
class Config.attr soap_class_residual
class Config.attr soap_mode
class Config.attr soap_repel
class Config.attr soft_modes
class Config.attr soft_perturb
class Config.attr soft_steps
class Config.attr species
class Config.attr species_sigma
class Config.attr staged_quench
class Config.attr stall_patience
class Config.attr statistical_temperature
class Config.attr superbasin_escape
class Config.attr superbasin_features
class Config.attr superbasin_period
class Config.attr superbasin_quotient
class Config.attr superbasin_report
class Config.attr surface_hop_on_best
class Config.attr surfaces
class Config.attr surrogate_tolerance
class Config.attr swap_period
class Config.attr symmetrise_core_fraction
class Config.attr symmetrise_cutoff
class Config.attr symmetrise_on_stall
class Config.attr symmetrise_patience
class Config.attr symmetry_merge_radius
class Config.attr symmetry_tolerance
class Config.attr tabu_capacity
class Config.attr target_energy
class Config.attr temperature
class Config.attr theta
class Config.attr trace_quenched
class Config.attr track_funnels
class Config.attr trail_on_stall
class Config.attr two_phase
class Config.attr witness_tripleton_ceiling
class Config.method copy
class Config.method liquid_start_radius(n=None)
class Config.method monoatomic
class Config.method packing_cna_applies
class Config.method resolved_json
class Config.method resolved_sha256
class Config.method search_start
class Config.method start_radius
class Config.method with_dual_orbit_core
class Config.method with_flexible_molecules
class Config.method with_rigid_bodies(sites, species, bonds = None)
class Config.method with_species(species, sigmas=None)
class Config.staticmethod check_removed_env
class Config.staticmethod for_cluster_dual_core
class Config.staticmethod for_cluster_with_scales(n, length_scale=1.0, energy_scale=1.0)
class Config.staticmethod for_molecular(species, groups, energy_scale=1.0)
class Config.staticmethod for_tip4p
class Config.staticmethod packing_superbasin
class Config.staticmethod parse_prior_switches
class Config.staticmethod recommended_for_pair(n, kind="lj", rho=None)
class Config.staticmethod recommended_molecular(species, groups, energy_scale=1.0)
class Config.staticmethod recommended_with_scales(n, length_scale=1.0, energy_scale=1.0)
class Config.staticmethod validate_json
class Config.staticmethod validate_toml
class Config.staticmethod with_scales(n, length_scale=1.0, energy_scale=1.0)
class GminTip4p
class GminTip4p.attr bounds
class GminTip4p.attr dim
class GminTip4p.attr n_molecules
class GminTip4p.init __init__
class GminTip4p.method __call__
class GminTip4p.method __repr__
class GminTip4p.method eval
class GminTip4p.method grad
class GminTip4p.method to_objective
class GminTip4p.method value_and_gradient
class Gupta
class Gupta.attr bounds
class Gupta.attr dim
class Gupta.attr n_points
class Gupta.method __call__
class Gupta.method __repr__
class Gupta.method eval
class Gupta.method grad
class Gupta.method to_objective
class Gupta.method value_and_gradient
class Gupta.staticmethod copper_gold
class Gupta.staticmethod copper_gold_species
class Gupta.staticmethod elements
class Gupta.staticmethod homonuclear_r0
class Gupta.staticmethod platinum
class Gupta.staticmethod platinum_copper
class Gupta.staticmethod platinum_copper_species
class Gupta.staticmethod zinc
class Ledger.attr answer_polish_calls
class Ledger.attr best_state
class Ledger.attr encounters
class Ledger.attr start_redraws
class Ledger.attr stopped
class Ledger.attr target
class Ledger.attr target_reached
class Ledger.method below_target
class Ledger.method charge
class Ledger.method charge_frac
class Ledger.method charge_many
class Ledger.method record
class Ledger.method stop_below
class PairPotential
class PairPotential.attr bounds
class PairPotential.attr dim
class PairPotential.attr kind
class PairPotential.attr length_scale
class PairPotential.attr n_points
class PairPotential.attr r_min
class PairPotential.attr rho
class PairPotential.attr second_neighbour_energy
class PairPotential.init __init__(n_points, rho = None, extent = None)
class PairPotential.method __call__
class PairPotential.method __repr__
class PairPotential.method eval
class PairPotential.method grad
class PairPotential.method to_objective
class PairPotential.method value_and_gradient
class PairPotential.staticmethod ccd_morse_minimum
class PairPotential.staticmethod lennard_jones
class PairPotential.staticmethod morse
class SuttonChen
class SuttonChen.attr basin_hopping_temperature
class SuttonChen.attr bounds
class SuttonChen.attr c
class SuttonChen.attr dim
class SuttonChen.attr family
class SuttonChen.attr m_exp
class SuttonChen.attr n_exp
class SuttonChen.attr n_points
class SuttonChen.init __init__
class SuttonChen.method __call__
class SuttonChen.method __repr__
class SuttonChen.method eval
class SuttonChen.method grad
class SuttonChen.method to_objective
class SuttonChen.method value_and_gradient
class SuttonChen.staticmethod sc_10_8
class SuttonChen.staticmethod sc_12_6
class SuttonChen.staticmethod sc_9_6
class Tip4pCluster
class Tip4pCluster.attr bounds
class Tip4pCluster.attr dim
class Tip4pCluster.attr n_molecules
class Tip4pCluster.init __init__
class Tip4pCluster.method __call__
class Tip4pCluster.method __repr__
class Tip4pCluster.method eval
class Tip4pCluster.method fold_rotations
class Tip4pCluster.method grad
class Tip4pCluster.method molecule_sites
class Tip4pCluster.method to_objective
class Tip4pCluster.method value_and_gradient
class Tip4pCluster.staticmethod ccd_minimum
const COPPER_Z
const DEFAULT_BETA0
const DEFAULT_HIT_TOL
const DEFAULT_STEPS_PER_CONTROL
const DEFAULT_TARGET_WALKERS
const GOLD_Z
const IDENTITY_TOL
const PLATINUM_Z
const SEARCH_HIT_TOL
function block_from_interleaved_gmin
function box_ensemble_optimize( obj_fn, low, high, budget, seed = 0, grad_fn = None, x0 = None, replicas = 4, history = "shared", membership = "accepted", *, identity_tol = None, shared_deposits = None, shared_visit_policy = None, escape = None, langevin_steps = None, langevin_omega0 = None, langevin_dt = None, langevin_noise = None, langevin_friction = None, coverage_shared = None, coverage_radius = None, coverage_neighbors = None, coverage_height = None, coverage_well_tempering = None, coverage_peer_weight = None, )
function cluster_search( obj_fn, grad_fn, n, budget, seed = 0, recommended = true, derived = false, communicating = false, *, ras = false, branch_on_stall = false, start = None, length_scale = None, energy_scale = None, species = None, sigmas = None, rigid = false, layout = "block", target = None, water_sites = None, bonds = None, groups = None, local_step = None, ring_moves = None, hold_stereocentres = None, measured_energy_scale = None, config = None, polish_on_improve = None, )
function decaf_atom_classes(frames, species = None, *, rcut = 3.5, radius = None, n_max = None, l_max = None)
function dmc_population_optimize( obj_fn, low, high, budget, seed = 0, grad_fn = None, target_n = None, steps_per_control = 2, x0 = None, *, beta0 = 1.0, )
function energy_hits(energy, target, tol = 1e-3)
function energy_ohh
function ensemble_optimize( obj_fn, low, high, budget, seed = 0, grad_fn = None, x0 = None, replicas = 4, history = "shared", membership = "accepted", *, identity_tol = None, shared_deposits = None, shared_visit_policy = None, escape = None, langevin_steps = None, langevin_omega0 = None, langevin_dt = None, langevin_noise = None, langevin_friction = None, coverage_shared = None, coverage_radius = None, coverage_neighbors = None, coverage_height = None, coverage_well_tempering = None, coverage_peer_weight = None, )
function global_optimize( obj_fn, low, high, budget, seed = 0, grad_fn = None, noise_sigma = None, policy = "auto", x0 = None, *, replicas = 1, coverage_shared = true, coverage_radius = 0.05, coverage_neighbors = 0, coverage_height = 0.1, coverage_well_tempering = 5.0, coverage_peer_weight = 1.0, )
function global_optimize_objective( objective, budget, seed = 0, use_gradient = true, noise_sigma = None, x0 = None, *, policy = "auto", )
function gmin_tip4p_sites
function interleaved_gmin_from_block
function recommend_target_n
function rigid_from_ohh
```
