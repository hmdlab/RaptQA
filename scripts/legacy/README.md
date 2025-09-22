# Legacy CLI Wrappers

The scripts in this directory still depend on the monolithic `selex_rbm.legacy`
modules. They are kept for backwards compatibility with notebooks and ad-hoc
workflows that have not yet been migrated to the modular package APIs.

New development should prefer the refactored CLI and module surfaces under
`selex_rbm.cli`, `selex_rbm.preprocess`, and `selex_rbm.analysis`. These legacy
wrappers are now marked as deprecated and will be removed after the first stable
release that follows Phase 3 (target: version 0.3). Please migrate any custom
automation to the new entry points before that release.
