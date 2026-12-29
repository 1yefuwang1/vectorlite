//! Deferred DiskANN modules that form a normal tree.
//!
//! Query search lives here as `query`. The store-owned fragments (`codec`,
//! `import`, `jobs`, `lifecycle`, `nav_cache`, `schema`) stay declared from
//! `diskann_store` because they use that module as `super` for table types,
//! journal helpers, and private storage state.

pub(crate) mod query;
