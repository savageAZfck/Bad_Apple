//! Bad Apple's out-of-tree extern plugin for coyote-apple.
//!
//! The engine repo stays clean: this file plugs the `mind_*` extern layer
//! into coyote-apple at build time via `COYOTE_PLUGIN_SRC`.

#[path = "substrate.rs"]
mod substrate;

#[path = "mind.rs"]
mod mind;

pub fn bind_all(vm: &mut coyote::vm::Vm, _source: Option<&std::path::Path>) {
    mind::bind_all(vm);
}
