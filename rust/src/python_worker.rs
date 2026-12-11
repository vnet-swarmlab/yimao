use std::ffi::OsString;
use std::io;

pub fn run(args: &[OsString]) -> io::Result<i32> {
    let [owner, program, program_args @ ..] = args else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "python-worker requires the parent PID and the worker command",
        ));
    };
    let owner_pid: i32 = owner
        .to_str()
        .and_then(|value| value.parse().ok())
        .filter(|pid| *pid > 0)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid parent PID"))?;
    supervise(owner_pid, program, program_args)
}

#[cfg(unix)]
fn supervise(owner_pid: i32, program: &OsString, args: &[OsString]) -> io::Result<i32> {
    use signal_hook::consts::signal::{SIGCHLD, SIGHUP, SIGINT, SIGTERM};
    use signal_hook::iterator::{backend::SignalDelivery, exfiltrator::SignalOnly};
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::process::{Command, Stdio};

    let group_id = std::process::id() as libc::pid_t;
    // Python starts the host in a new session. Isolate direct CLI invocations too,
    // so termination can never signal the calling shell's process group.
    if unsafe { libc::getpgrp() != group_id && libc::setpgid(0, 0) == -1 } {
        return Err(io::Error::last_os_error());
    }
    let (reader, writer) = UnixStream::pair()?;
    let mut signals = SignalDelivery::with_pipe(
        reader,
        writer,
        SignalOnly,
        [SIGCHLD, SIGHUP, SIGINT, SIGTERM],
    )?;
    let mut wait_for_signal = libc::pollfd {
        fd: signals.get_read().as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };

    if unsafe { libc::getppid() } != owner_pid {
        return Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "Python tool owner exited",
        ));
    }
    // Inherit the worker's existing command protocol byte-for-byte. The parent
    // still builds the sandboxed command, working directory and filtered env.
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()?;
    loop {
        let mut stopping = unsafe { libc::getppid() } != owner_pid;
        let mut interrupted = false;
        for signal in signals.pending() {
            match signal {
                SIGHUP | SIGTERM => stopping = true,
                SIGINT => interrupted = true,
                _ => {} // SIGCHLD wakes the poll. The child's status is read below.
            }
        }
        if stopping {
            // This includes the host. Neither worker nor its in-group children
            // should keep executing after the owning session has gone away.
            if unsafe { libc::killpg(group_id, libc::SIGKILL) } == -1 {
                let error = io::Error::last_os_error();
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
            return Ok(128 + libc::SIGKILL);
        }
        if let Some(status) = child.try_wait()? {
            return Ok(propagate_status(status));
        }
        if interrupted {
            // Interrupt the active cell without signalling other children or
            // replacing the Python interpreter and its persistent namespace.
            unsafe { libc::kill(child.id() as libc::pid_t, SIGINT) };
        }
        // Signals wake the wait immediately. The periodic timeout is only for
        // portable parent-death detection, which has no POSIX signal.
        if unsafe { libc::poll(&mut wait_for_signal, 1, 500) } == -1 {
            let error = io::Error::last_os_error();
            if error.kind() != io::ErrorKind::Interrupted {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
        }
    }
}

#[cfg(unix)]
fn propagate_status(status: std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;

    if let Some(signal) = status.signal() {
        // Preserve the signal exit code reported by the operating system. The
        // worker already stopped, so only the supervisor receives this signal.
        let no_core = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        unsafe {
            libc::setrlimit(libc::RLIMIT_CORE, &no_core);
            if signal != libc::SIGKILL {
                libc::signal(signal, libc::SIG_DFL);
            }
            libc::raise(signal);
        }
        return 128 + signal;
    }
    status.code().unwrap_or(1)
}

#[cfg(not(unix))]
fn supervise(_owner_pid: i32, _program: &OsString, _args: &[OsString]) -> io::Result<i32> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Python worker supervision requires POSIX process groups",
    ))
}
