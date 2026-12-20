use std::process::ExitCode;

use clap::Parser;
use wwpd::cli::{Cli, Commands};
use wwpd::error::AppError;

fn main() -> ExitCode {
    let cli = Cli::parse();
    match dispatch(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("wwpd: {error}");
            ExitCode::from(error.exit_code())
        }
    }
}

fn dispatch(cli: Cli) -> Result<(), AppError> {
    match cli.command {
        Commands::Suggest(args) => wwpd::suggest::run_suggest(&args),
        Commands::Persona(args) => wwpd::persona::run_persona(&args),
        Commands::Run(_) => Err(AppError::NotImplemented {
            command: "run",
            stage: "Stage 2",
        }),
        Commands::Watch(_) => Err(AppError::NotImplemented {
            command: "watch",
            stage: "Stage 2",
        }),
        Commands::Demo(_) => Err(AppError::NotImplemented {
            command: "demo",
            stage: "Stage 2",
        }),
        Commands::Bench(_) => Err(AppError::NotImplemented {
            command: "bench",
            stage: "Stage 3",
        }),
    }
}
