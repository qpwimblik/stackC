use std::process::ExitCode;
use stackc_games::ecstatica_host::run_world_cli;
use stackc::ecstatica_world_types::WorldId;

fn main() -> ExitCode {
    run_world_cli(WorldId::GlomeHyperFocal3D)
}
