//! Native scheduling and worker supervision for Yimao.
mod dispatch;
mod goal;
mod python_worker;
mod service;

use std::{env, ffi::OsString, io, process};

fn run() -> io::Result<i32> {
    let mut args = env::args_os().skip(1);
    let command = args.next();
    let args: Vec<OsString> = args.collect();
    match command.as_deref().and_then(|s| s.to_str()) {
        Some("serve") if args.is_empty() => service::run().map(|()| 0),
        Some("python-worker") => python_worker::run(&args),
        Some("--version") => {
            println!("sn-agent-host {}", env!("CARGO_PKG_VERSION"));
            Ok(0)
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected serve, python-worker or --version",
        )),
    }
}

fn main() {
    match run() {
        Ok(code) => process::exit(code),
        Err(error) => {
            eprintln!("sn-agent-host: {error}");
            process::exit(1);
        }
    }
}
