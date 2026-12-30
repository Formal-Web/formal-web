use clap::Parser;
use log::error;
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(name = "formal-web-cts")]
#[command(about = "Run the WebGPU Conformance Test Suite against formal-web")]
struct Cli {
    #[command(flatten)]
    args: wpt_runner::CtsArgs,
}

fn main() -> ExitCode {
    env_logger::init();
    let cli = Cli::parse();
    match wpt_runner::run_cts(cli.args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            error!("formal-web-cts: {error}");
            ExitCode::from(1)
        }
    }
}
