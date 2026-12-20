use std::io::Write;
use std::process::ExitCode;

use clap::Parser;
use wwpd::cli::{Cli, Commands};
use wwpd::error::AppError;

fn main() -> ExitCode {
    let cli = Cli::parse();
    match dispatch(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(AppError::ChildExit(code)) => ExitCode::from(AppError::ChildExit(code).exit_code()),
        Err(error) => {
            let _ = writeln!(std::io::stderr(), "wwpd: {error}");
            ExitCode::from(error.exit_code())
        }
    }
}

fn dispatch(cli: Cli) -> Result<(), AppError> {
    match cli.command {
        Commands::Suggest(args) => wwpd::suggest::run_suggest(&args),
        Commands::Persona(args) => wwpd::persona::run_persona(&args),
        Commands::Run(args) => wwpd::run::run_run(&args),
        Commands::Watch(args) => wwpd::watch::run_watch(&args),
        Commands::Demo(args) => wwpd::demo::run_demo(&args),
        Commands::Bench(args) => wwpd::bench::run_bench(&args),
        Commands::Feed(args) => wwpd::feed::run_feed(&args),
        Commands::Fleet(args) => wwpd::fleet::run_fleet(&args),
    }
}
