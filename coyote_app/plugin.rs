//! Bad Apple's out-of-tree extern plugin for coyote-apple.
//!
//! The engine repo stays clean: this file plugs the `mind_*` extern layer
//! and the `tribrain` command into coyote-apple at build time via
//! `COYOTE_PLUGIN_SRC`.

#[path = "substrate.rs"]
mod substrate;

#[path = "mind.rs"]
mod mind;

#[path = "tribrain.rs"]
mod tribrain;

pub fn bind_all(vm: &mut coyote::vm::Vm, _source: Option<&std::path::Path>) {
    mind::bind_all(vm);
}

pub fn cli(cmd: &str, args: &[String]) -> Option<Result<(), String>> {
    match cmd {
        "tribrain" => Some(tribrain::run(args)),
        _ => None,
    }
}
